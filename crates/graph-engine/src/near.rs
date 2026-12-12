//! Memory on a NUMA node, which the system is told of, and given out in pieces. It is the system's to give, by calls of
//! the C library's, which only `unsafe` reaches, as it does the memory, and this is the one module of the crate that
//! has any: each block says why it holds.

use std::fs;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;
use std::sync::{Arc, Mutex, PoisonError};

use kernite_cuda::Plain;
use kernite_graph::Error;

/// The size of a large page, and what a map begins at a multiple of.
const LARGE: usize = 2 << 20;

/// The size of a page that the CPU's prefetchers stay in.
const PAGE: usize = 4096;

/// How much later in a page than the piece before it a piece begins: three times the two cache lines that a CPU fetches
/// at once, of which a page has 32, so that 32 pieces, one after another, begin each at an offset of its own.
const LATER: usize = 3 * 128;

/// How many bytes are mapped at once, if a piece does not need more.
const MAP: usize = 256 << 20;

/// The memory of a node that is given out.
pub struct Pool {
    /// The node's number.
    pub node: usize,
    given: Mutex<Given>,
}

/// What of it is.
#[derive(Default)]
struct Given {
    /// The last map, which pieces are given out of, and how many of its bytes are, in whole pages.
    last: Option<(Arc<Map>, usize)>,
    /// How far into a page the next piece begins.
    late: usize,
}

/// Elements on a node, to be had as a `Vec`'s are: as a slice, by `Deref`, and as a graph's memory, by
/// `g.memory(near)`.
///
/// The system is asked for 256 MiB at a time, or for more where one needs more, and those that are taken one after
/// another are of what it gave last, while there is room. It has that back once they are all dropped, and the
/// [`Node`](crate::Node) is, or was given other memory since.
pub struct Near<T> {
    first: NonNull<T>,
    len: usize,
    /// What they are in.
    _map: Arc<Map>,
}

// SAFETY: it has its elements to itself, as a `Vec` has.
unsafe impl<T: Send> Send for Near<T> {}

// SAFETY: as above.
unsafe impl<T: Sync> Sync for Near<T> {}

impl<T> Deref for Near<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: as many elements are there, which are its own, and are while it has the map.
        unsafe { slice::from_raw_parts(self.first.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for Near<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and it is borrowed mutably.
        unsafe { slice::from_raw_parts_mut(self.first.as_ptr(), self.len) }
    }
}

impl<T> kernite_graph::Holds for Near<T> {
    type Memory = [T];

    fn memory(&mut self) -> &mut [T] {
        self
    }
}

impl Pool {
    /// The memory of the node numbered `node`, of which none is given out.
    pub fn new(node: usize) -> Pool {
        Pool { node, given: Mutex::default() }
    }

    /// Gives out `len` elements, all zero.
    pub fn zeros<T: Plain>(&self, len: usize) -> Result<Near<T>, Error> {
        // Their bytes are zero, of which any are a value of `T`.
        self.take(len)
    }

    /// Gives out `len` elements, each `value`.
    pub fn filled<T: Copy>(&self, len: usize, value: T) -> Result<Near<T>, Error> {
        let near = self.take(len)?;
        for i in 0..len {
            // SAFETY: there is room for `len` elements, which nothing else reaches yet.
            unsafe { near.first.add(i).write(value) };
        }
        Ok(near)
    }

    /// Gives out copies of the elements of `from`.
    pub fn copied<T: Copy>(&self, from: &[T]) -> Result<Near<T>, Error> {
        let near = self.take(from.len())?;
        // SAFETY: there is room for as many elements, which nothing else reaches yet.
        unsafe { near.first.copy_from_nonoverlapping(NonNull::from_ref(from).cast(), from.len()) };
        Ok(near)
    }

    /// Gives out room for `len` elements, all bytes of which are zero: they are none of `T` yet, where that is no value
    /// of it.
    fn take<T>(&self, len: usize) -> Result<Near<T>, Error> {
        let mut given = self.given.lock().unwrap_or_else(PoisonError::into_inner);
        // Where the piece is in a map of which `used` bytes are given out, and how many are then, with a page after it.
        let late = given.late;
        let piece = |used: usize| {
            let from = used.checked_add(late)?.checked_next_multiple_of(align_of::<T>())?;
            let to = from.checked_add(len.checked_mul(size_of::<T>())?)?;
            Some((from, to.checked_add(PAGE)?.checked_next_multiple_of(PAGE)?))
        };
        let in_last = given.last.as_ref().and_then(|(map, used)| {
            let (from, used) = piece(*used)?;
            (used <= map.len).then(|| (Arc::clone(map), from, used))
        });
        let (map, from, used) = match in_last {
            Some(in_last) => in_last,
            None => {
                // A map begins at a multiple of `LARGE`, and so at one of what `T` is aligned to, if that is no more.
                let piece = piece(0).filter(|_| align_of::<T>() <= LARGE);
                let len = piece.and_then(|(_, used)| used.max(MAP).checked_next_multiple_of(LARGE));
                let ((from, used), len) = piece.zip(len).ok_or_else(|| Error::of("no memory has so much room"))?;
                (Arc::new(Map::on(self.node, used, len)?), from, used)
            }
        };
        given.last = Some((Arc::clone(&map), used));
        given.late = (late + LATER) % PAGE;
        // SAFETY: the bytes from `from` on are the map's, as many as the piece needs, and no other piece has them.
        Ok(Near { first: unsafe { map.first.add(from) }.cast(), len, _map: map })
    }
}

/// The bytes that the node numbered `node` can still give, if the system says.
pub fn available(node: usize) -> Option<usize> {
    said(&fs::read_to_string(format!("/sys/devices/system/node/node{node}/meminfo")).ok()?)
}

/// The bytes that a node can give of which the system says `info`, in lines as `Node 0 MemFree:  63748392 kB`.
fn said(info: &str) -> Option<usize> {
    let bytes = |of: &str| {
        let (_, line) = info.lines().find_map(|line| line.split_once(of))?;
        line.split_whitespace().next()?.parse::<usize>().ok()?.checked_mul(1024)
    };
    let files = bytes(" Active(file):").unwrap_or(0) + bytes(" Inactive(file):").unwrap_or(0);
    Some(bytes(" MemFree:")? + files)
}

/// Memory on a node.
struct Map {
    /// Its first byte, at a multiple of [`LARGE`].
    first: NonNull<u8>,
    /// How many it has, a multiple of `LARGE`.
    len: usize,
}

// SAFETY: it is memory, which each thread reaches as another does, and what reaches it is a piece.
unsafe impl Send for Map {}

// SAFETY: as above.
unsafe impl Sync for Map {}

impl Map {
    /// `len` bytes on the node numbered `node`, a multiple of [`LARGE`], all zero, of which `bytes` are needed now.
    fn on(node: usize, bytes: usize, len: usize) -> Result<Map, Error> {
        if let Some(left) = available(node).filter(|left| *left < bytes) {
            return Err(Error::of(format!("{bytes} bytes on node {node}, which has {left} left")));
        }
        let no_room = |why| Error::of(format!("{bytes} bytes on node {node}: {why}"));
        Ok(Map { first: sys::map(node, len).map_err(no_room)?, len })
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: `sys::map` gave as many bytes there, and the last piece of them is gone.
        unsafe { sys::unmap(self.first, self.len) };
    }
}

/// The calls, on Linux: the C library's, which every Rust program there links.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod sys {
    use std::ffi::{c_int, c_long, c_void};
    use std::io::{self, ErrorKind};
    use std::ptr::{self, NonNull};

    use super::LARGE;

    unsafe extern "C" {
        fn mmap(at: *mut c_void, len: usize, access: c_int, flags: c_int, file: c_int, from: c_long) -> *mut c_void;
        fn munmap(at: *mut c_void, len: usize) -> c_int;
        fn madvise(at: *mut c_void, len: usize, advice: c_int) -> c_int;
        /// The library's way into the system's calls, for `mbind`, which it has no function for.
        fn syscall(number: c_long, ...) -> c_long;
    }

    /// Memory to be read and written.
    const READ_WRITE: c_int = 1 | 2;

    /// Memory of the process alone, and of no file, which it has none of set aside before it is written.
    const PRIVATE_ANONYMOUS_NORESERVE: c_int = 0x2 | 0x20 | 0x4000;

    /// Memory that is in pages of `LARGE`.
    const HUGEPAGE: c_int = 14;

    /// The number of `mbind` on x86-64.
    const MBIND: c_long = 237;

    /// Memory of some nodes alone.
    const BIND: c_long = 2;

    /// `len` bytes, all zero, from a multiple of [`LARGE`] on, which `len` is one of too. They are on the node numbered
    /// `node`, and in pages of `LARGE`, where the system has nodes, and such pages.
    pub fn map(node: usize, len: usize) -> io::Result<NonNull<u8>> {
        let room = len.checked_add(LARGE).ok_or(ErrorKind::OutOfMemory)?;
        // SAFETY: it maps memory that nothing has, where there is room.
        let all = unsafe { mmap(ptr::null_mut(), room, READ_WRITE, PRIVATE_ANONYMOUS_NORESERVE, -1, 0) };
        if all.addr() == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        let before = all.addr().next_multiple_of(LARGE) - all.addr();
        let first = all.wrapping_byte_add(before);
        // A bit for each node, of which the call is told one more than it reads.
        let mut nodes = [0u64; 16];
        if let Some(word) = nodes.get_mut(node / 64) {
            *word = 1 << (node % 64);
        }
        let bits = size_of_val(&nodes) as c_long * 8;
        // SAFETY: the bytes are the map's: those before `first` and those after the `len` from there on, which go back,
        // and which nothing reaches, and those `len`, which the system is told of. `mbind` reads the bits of `nodes`.
        unsafe {
            munmap(all, before);
            munmap(first.wrapping_byte_add(len), LARGE - before);
            syscall(MBIND, first, len, BIND, nodes.as_ptr(), bits, 0 as c_long);
            madvise(first, len, HUGEPAGE);
        }
        NonNull::new(first.cast()).ok_or_else(|| ErrorKind::OutOfMemory.into())
    }

    /// Gives back the `len` bytes that `map` gave at `first`.
    ///
    /// # Safety
    ///
    /// Nothing reaches them any more.
    pub unsafe fn unmap(first: NonNull<u8>, len: usize) {
        // SAFETY: the caller's.
        unsafe { munmap(first.as_ptr().cast(), len) };
    }
}

/// Where the system is another, its nodes and pages are not known here, and the memory is the allocator's.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod sys {
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::io::{self, ErrorKind};
    use std::ptr::NonNull;

    use super::LARGE;

    /// `len` bytes, all zero, and not none, from a multiple of [`LARGE`] on.
    pub fn map(_: usize, len: usize) -> io::Result<NonNull<u8>> {
        let layout = Layout::from_size_align(len, LARGE).map_err(io::Error::other)?;
        // SAFETY: the layout has bytes.
        NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or_else(|| ErrorKind::OutOfMemory.into())
    }

    /// Gives back the `len` bytes that `map` gave at `first`.
    ///
    /// # Safety
    ///
    /// Nothing reaches them any more.
    pub unsafe fn unmap(first: NonNull<u8>, len: usize) {
        if let Ok(layout) = Layout::from_size_align(len, LARGE) {
            // SAFETY: the caller's.
            unsafe { dealloc(first.as_ptr(), layout) };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;
    use std::ops::Range;
    use std::sync::Arc;

    use super::{LARGE, MAP, Near, PAGE, Pool, available, said, sys};

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    /// The addresses of the bytes of `near`.
    fn addresses<T>(near: &Near<T>) -> Range<usize> {
        let range = near.as_ptr_range();
        range.start.addr()..range.end.addr()
    }

    /// Elements are zero, or each the value, or copies, and are written as any are.
    #[test]
    fn elements_are_zero_or_the_value_or_copies() -> Result {
        fn has<T: PartialEq + Debug>(mut near: Near<T>, want: Vec<T>, other: T) {
            assert_eq!(*near, want[..]);
            near[2] = other;
            assert_eq!((&near[..2], &near[3..]), (&want[..2], &want[3..]));
        }
        let node = Pool::new(0);
        has(node.zeros(1000)?, vec![0u8; 1000], 1);
        has(node.zeros(1000)?, vec![0.0f32; 1000], 1.0);
        has(node.filled(1000, (7u8, 8.5f64))?, vec![(7, 8.5); 1000], (1, 2.0));
        has(node.copied(&[1u16, 2, 3, 4])?, vec![1, 2, 3, 4], 9);
        assert!(node.zeros::<f32>(0)?.is_empty() && node.copied::<f32>(&[])?.is_empty());
        Ok(())
    }

    /// An element that begins at multiples of 8192, and one that does at multiples of 4 MiB.
    #[derive(Clone, Copy, PartialEq, Debug)]
    #[repr(align(8192))]
    struct Aligned(u8);

    #[derive(Clone, Copy)]
    #[repr(align(0x40_0000))]
    struct TooAligned;

    /// Pieces are a page apart or more, whatever they are of, and those of a size begin at offsets that differ, of
    /// which each is of two cache lines. A piece is aligned as its elements are.
    #[test]
    fn pieces_are_a_page_apart_and_begin_at_offsets_that_differ() -> Result {
        let node = Pool::new(0);
        let mut all: Vec<Range<usize>> = vec![];
        for i in 0..50 {
            all.push(addresses(&node.zeros::<u8>(1 + 1000 * i)?));
            all.push(addresses(&node.zeros::<f32>(PAGE / 4)?));
        }
        let offsets: Vec<usize> = all.iter().map(|piece| piece.start % PAGE).collect();
        assert!(offsets.iter().all(|offset| offset.is_multiple_of(128)), "{offsets:?}");
        assert!(
            offsets.windows(8).all(|some| (1..8).all(|i| some[i..].iter().all(|o| *o != some[i - 1]))),
            "{offsets:?}"
        );
        all.sort_by_key(|piece| piece.start);
        // A page is free after each, and the next begins in the first page after that, or late in it.
        let apart: Vec<usize> = all.windows(2).map(|two| two[1].start - two[0].end).collect();
        assert!(apart.iter().all(|bytes| (PAGE..3 * PAGE).contains(bytes)), "{apart:?}");
        for _ in 0..5 {
            let aligned = addresses(&node.filled(1, Aligned(1))?);
            assert!(aligned.start.is_multiple_of(align_of::<Aligned>()), "{aligned:?}");
        }
        Ok(())
    }

    /// Pieces are of one map until it has no room for the next, of which the first is at its beginning but for how late
    /// it begins: a large piece is of a map of its own.
    #[test]
    fn a_piece_that_the_last_map_has_no_room_for_is_of_a_new_one() -> Result {
        let node = Pool::new(0);
        let (a, b) = (node.zeros::<u8>(1000)?, node.zeros::<u8>(MAP - 4 * PAGE)?);
        assert!(Arc::ptr_eq(&a._map, &b._map));
        let (c, d) = (node.zeros::<u8>(PAGE)?, node.zeros::<u8>(MAP + 1)?);
        assert!(!Arc::ptr_eq(&b._map, &c._map) && !Arc::ptr_eq(&c._map, &d._map));
        assert_eq!((c._map.len, d._map.len), (MAP, MAP + LARGE));
        for (piece, at) in [(&c, 2 * super::LATER), (&d, 3 * super::LATER)] {
            assert_eq!(addresses(piece).start - piece._map.first.as_ptr().addr(), at);
            assert!(piece._map.first.as_ptr().addr().is_multiple_of(LARGE));
        }
        // The other node has none of it.
        let other = Pool::new(0);
        assert!(!Arc::ptr_eq(&other.zeros::<u8>(1)?._map, &d._map));
        Ok(())
    }

    /// More than a node has left, more than the system maps, more than there are addresses, and elements that are
    /// aligned to more than a map is, are errors.
    #[test]
    fn what_there_is_no_room_for_is_an_error() -> Result {
        let node = Pool::new(0);
        let why = |len: usize| node.zeros::<u32>(len).err().map(|e| e.to_string()).unwrap_or_default();
        if let Some(left) = available(0) {
            let said = why(left / 2);
            let (start, end) = (" bytes on node 0, which has ", " left");
            assert!(said.contains(start) && said.ends_with(end), "{said}");
        }
        assert!(why(1 << 50).contains(" bytes on node 0"), "{}", why(1 << 50));
        assert!(sys::map(0, 1 << 60).is_err());
        for len in [usize::MAX, 1 << 62, usize::MAX / 4, usize::MAX / 4 - 1024, usize::MAX / 4 - 1025] {
            assert_eq!(why(len), "no memory has so much room", "{len}");
        }
        let said = node.copied::<TooAligned>(&[]).err().map(|e| e.to_string());
        assert_eq!(said.as_deref(), Some("no memory has so much room"));
        // And the node has room as before.
        assert_eq!(*node.filled(3, 5u64)?, [5; 3]);
        Ok(())
    }

    /// A node can give what is free, and what files are in.
    #[test]
    fn a_node_can_give_what_is_free_and_what_files_are_in() {
        let info = "\nNode 0 MemTotal:       65608056 kB\nNode 0 MemFree:        100 kB\nNode 0 Active:          7 kB\n\
                    Node 0 Active(file):    20 kB\nNode 0 Inactive(file):  3 kB\n";
        assert_eq!(said(info), Some(123 << 10));
        assert_eq!(said("Node 0 MemFree: 5 kB"), Some(5 << 10));
        assert_eq!(said("Node 0 Active(file):    20 kB"), None);
        assert_eq!(said(""), None);
    }
}
