//! The memory of a graph: what its calls read and write, the parts of it they say they do, and what a call is given of
//! one.

use std::marker::PhantomData;
use std::ops::{Bound, RangeBounds};
use std::slice;

use crate::cpu::Cpu;
use crate::error::AnyError;
use crate::plan::Use;
use crate::queue::Queue;

use sealed::{Seal, Sealed};

pub(crate) mod sealed {
    /// What no other crate implements a trait of this one's for.
    pub trait Sealed {}

    /// What no other crate names, so that it implements no method which takes one.
    pub struct Seal;
}

/// Memory that the calls of a graph read and write, which [`Graph::memory`](crate::Graph::memory) is given what
/// dereferences to: a slice of the host's, a [`Buffer`](kernite_cuda::Buffer) of a GPU's,
/// [`Unified`](kernite_cuda::Unified) memory of `'static`, which a GPU and the host both reach, and
/// [`Common`](crate::Common) memory, which a GPU reaches where there is one.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is no memory of a graph's",
    note = "a graph has slices, a `Vec`'s or `&mut x[..]` of an array, buffers, unified memory of `'static`, and \
            common memory"
)]
pub trait Memory: Sealed {
    /// Where it is.
    #[doc(hidden)]
    type Base: Copy;

    /// Where it is, and how many elements it has; or why the graph cannot have it.
    #[doc(hidden)]
    fn base(&mut self) -> Result<(Self::Base, usize), AnyError>;
}

/// What holds memory for a graph, as [`Graph::memory`](crate::Graph::memory) takes it: memory itself, a
/// [`Buffer`](kernite_cuda::Buffer), [`Unified`](kernite_cuda::Unified) memory of `'static` or
/// [`Common`](crate::Common) memory, or what lends memory, a `Box` of it, a `Vec`, a `&mut` of it for the graph's
/// lifetime, or a type of another crate's, kernite-graph-engine's `Near` say, that lends it as `DerefMut` does. The
/// graph keeps it, where it moves no more, and asks it once for the memory, which must be there until the graph drops
/// it. An array of its own is none, as it would move with what holds it:
///
/// ```compile_fail,E0277
/// # use kernite_graph::{Error, Graph};
/// let mut g = Graph::new();
/// let x = g.memory([0u32; 4])?;
/// # Ok::<(), Error>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` holds no memory for a graph",
    note = "a graph takes a `Vec`, a buffer, unified memory of `'static`, common memory, a `Box` of one, or \
            `&mut x[..]`"
)]
pub trait Holds {
    /// The memory it holds.
    type Memory: Memory + ?Sized;

    /// The memory it holds, which the graph asks for once, when it takes it.
    fn memory(&mut self) -> &mut Self::Memory;
}

impl<M: Memory + ?Sized> Holds for Box<M> {
    type Memory = M;

    fn memory(&mut self) -> &mut M {
        self
    }
}

impl<M: Memory + ?Sized> Holds for &mut M {
    type Memory = M;

    fn memory(&mut self) -> &mut M {
        self
    }
}

impl<T> Holds for Vec<T> {
    type Memory = [T];

    fn memory(&mut self) -> &mut [T] {
        self
    }
}

/// Memory that the host reaches, as a slice: a slice of its own, and unified and common memory. A call at a [`Cpu`] is
/// given a part of it, where its elements are `Send` and `Sync`, and the host has all of it between two runs, by
/// [`Mem::host`](crate::Mem::host). A buffer is none:
///
/// ```compile_fail,E0277
/// # use kernite_graph::{Cpu, Error, Graph};
/// # fn f(cpu0: Cpu, a: Box<kernite_cuda::Buffer<f32>>) -> Result<(), Error> {
/// let mut g = Graph::new();
/// let (cpu0, a) = (g.cpu(cpu0), g.memory(a)?);
/// cpu0.call(&mut g, a.part(..), |_| ());
/// g.run()
/// # }
/// ```
#[diagnostic::on_unimplemented(
    message = "the host does not reach `{Self}`",
    note = "a call at a CPU is given slices and unified memory: a call at the GPU copies a buffer to unified memory"
)]
pub trait Hosted: Memory {
    /// What it has elements of.
    type Element: 'static;

    /// Where it is, as the host reaches it.
    #[doc(hidden)]
    fn slice(base: Self::Base) -> Slice<Self::Element>;
}

/// Memory that calls at a place `P` reach. A call at a [`Cpu`] reaches what the host does. A call at a
/// [`Gpu`](crate::Gpu) reaches a buffer, unified memory and common memory, and is given a [`Part`](kernite_cuda::Part)
/// of them, which launchers and copies take; and it reaches a slice, as the host does.
#[diagnostic::on_unimplemented(
    message = "a call at `{P}` does not reach `{Self}`",
    note = "a call at a CPU is given memory that the host reaches, of elements that are `Send` and `Sync`"
)]
pub trait Reach<P: ?Sized>: Memory {
    /// Where the memory is, as the place reaches it.
    #[doc(hidden)]
    type Lend: Lend;

    /// Where the memory is, as `place` reaches it.
    ///
    /// # Safety
    ///
    /// The memory is there, and nothing reaches it.
    #[doc(hidden)]
    unsafe fn lend(base: Self::Base, place: &P, _: Seal) -> Self::Lend;
}

/// Where memory is, as a place reaches it, and what a call there is given of a part of it.
#[doc(hidden)]
pub trait Lend: Copy + 'static {
    /// What a call is given of a part that it reads.
    type Read<'a>;

    /// What a call is given of a part that it writes.
    type Write<'a>;

    /// The elements from `from` up to `to`, to read, or why the call is not given them.
    ///
    /// # Safety
    ///
    /// The memory is there, and nothing writes those elements, for `'a`.
    unsafe fn read<'a>(self, from: usize, to: usize) -> Result<Self::Read<'a>, AnyError>;

    /// The elements from `from` up to `to`, to write, or why the call is not given them.
    ///
    /// # Safety
    ///
    /// The memory is there, and nothing else reaches those elements, for `'a`.
    unsafe fn write<'a>(self, from: usize, to: usize) -> Result<Self::Write<'a>, AnyError>;
}

/// Why a call is not given the elements from `from` up to `to` of memory of `len`.
pub(crate) fn past(from: usize, to: usize, len: usize) -> AnyError {
    format!("a part from element {from} up to {to} of memory of {len} elements").into()
}

/// The address of a slice, for calls on several threads to be given parts of it that do not overlap, to write, at once.
#[doc(hidden)]
pub struct Slice<T> {
    first: *mut T,
    len: usize,
}

impl<T> Slice<T> {
    /// The address of `slice`.
    pub(crate) fn of(slice: &mut [T]) -> Slice<T> {
        Slice { first: slice.as_mut_ptr(), len: slice.len() }
    }

    /// The whole slice, to read.
    ///
    /// # Safety
    ///
    /// The slice is there, and nothing writes it, for `'a`.
    pub(crate) unsafe fn all<'a>(self) -> &'a [T] {
        // SAFETY: the slice was at `first`, of `len` elements, and is there: the caller's.
        unsafe { slice::from_raw_parts(self.first, self.len) }
    }

    /// The whole slice, to write.
    ///
    /// # Safety
    ///
    /// The slice is there, and nothing else reaches it, for `'a`.
    pub(crate) unsafe fn all_mut<'a>(self) -> &'a mut [T] {
        // SAFETY: as in `all`, and nothing else reaches it: the caller's.
        unsafe { slice::from_raw_parts_mut(self.first, self.len) }
    }

    /// The slice from element `from` up to `to`, if it has them.
    fn part(self, from: usize, to: usize) -> Result<Slice<T>, AnyError> {
        match from <= to && to <= self.len {
            true => Ok(Slice { first: self.first.wrapping_add(from), len: to - from }),
            false => Err(past(from, to, self.len)),
        }
    }
}

impl<T> Clone for Slice<T> {
    fn clone(&self) -> Slice<T> {
        *self
    }
}

impl<T> Copy for Slice<T> {}

// SAFETY: it is an address, which a thread makes a `&[T]` or a `&mut [T]` of by an `unsafe` call alone, and is sent:
// the first where `T` is `Sync`, and the second where it is `Send`.
unsafe impl<T: Send + Sync> Send for Slice<T> {}

impl<T: 'static> Lend for Slice<T> {
    type Read<'a> = &'a [T];
    type Write<'a> = &'a mut [T];

    unsafe fn read<'a>(self, from: usize, to: usize) -> Result<&'a [T], AnyError> {
        // SAFETY: the part is there, and nothing writes it: the caller's.
        Ok(unsafe { self.part(from, to)?.all() })
    }

    unsafe fn write<'a>(self, from: usize, to: usize) -> Result<&'a mut [T], AnyError> {
        // SAFETY: the part is there, and nothing else reaches it: the caller's.
        Ok(unsafe { self.part(from, to)?.all_mut() })
    }
}

impl<T> Sealed for [T] {}

impl<T> Memory for [T] {
    type Base = Slice<T>;

    fn base(&mut self) -> Result<(Slice<T>, usize), AnyError> {
        Ok((Slice::of(self), self.len()))
    }
}

impl<T: 'static> Hosted for [T] {
    type Element = T;

    fn slice(base: Slice<T>) -> Slice<T> {
        base
    }
}

impl<M: Hosted<Element: Send + Sync> + ?Sized> Reach<Cpu> for M {
    type Lend = Slice<M::Element>;

    unsafe fn lend(base: M::Base, _: &Cpu, _: Seal) -> Slice<M::Element> {
        M::slice(base)
    }
}

// A call at a queue is made on the thread that runs the graph, which had the slice, so its elements need not be `Send`.
impl<T: 'static, Q: Queue> Reach<Q> for [T] {
    type Lend = Slice<T>;

    unsafe fn lend(base: Slice<T>, _: &Q, _: Seal) -> Slice<T> {
        base
    }
}

/// Memory of a graph, which its calls reach by the parts they say: [`part`](Mem::part) is one to read, and
/// [`part_mut`](Mem::part_mut) one to write.
pub struct Mem<M: Memory + ?Sized> {
    /// The number of its graph.
    pub(crate) graph: u64,
    /// Its own number in the graph.
    pub(crate) number: usize,
    pub(crate) base: M::Base,
    pub(crate) len: usize,
}

impl<M: Memory + ?Sized> Mem<M> {
    /// How many elements it has.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it has none.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Its elements in `range`, for a call to read: `x.part(3..10)` is elements 3 to 9, and `x.part(..)` is all of it.
    /// It borrows the memory, as `&x[3..10]` borrows a slice, until the call is written. A part that ends past the end,
    /// or before it starts, is an error of the call's, when it is made.
    pub fn part(&self, range: impl RangeBounds<usize>) -> Read<'_, M> {
        let (from, to) = bounds(range, self.len);
        Read { of: self, from, to }
    }

    /// Its elements in `range`, for a call to read and write. It borrows the memory mutably, as `&mut x[3..10]` borrows
    /// a slice, until the call is written. A part that ends past the end, or before it starts, is an error of the
    /// call's, when it is made. rustc refuses a call that is given one memory twice and writes it, as it refuses a
    /// function that is given a slice so:
    ///
    /// ```compile_fail,E0502
    /// # use kernite_graph::{Cpu, Error, Graph};
    /// # fn f(cpu0: Cpu, x: Vec<f32>) -> Result<(), Error> {
    /// let mut g = Graph::new();
    /// let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
    /// cpu0.call(&mut g, (x.part(..10), x.part_mut(10..)), |(from, to)| to.copy_from_slice(from));
    /// g.run()
    /// # }
    /// ```
    pub fn part_mut(&mut self, range: impl RangeBounds<usize>) -> Write<'_, M> {
        let (from, to) = bounds(range, self.len);
        Write { of: self, from, to, alone: PhantomData }
    }
}

/// Where `range` of `len` elements starts, and where it ends. A bound past the greatest number is the greatest, which
/// is past any end.
fn bounds(range: impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let from = match range.start_bound() {
        Bound::Included(&i) => i,
        Bound::Excluded(&i) => i.saturating_add(1),
        Bound::Unbounded => 0,
    };
    let to = match range.end_bound() {
        Bound::Included(&i) => i.saturating_add(1),
        Bound::Excluded(&i) => i,
        Bound::Unbounded => len,
    };
    (from, to)
}

/// A part of memory for a call to read, which [`Mem::part`] gives.
pub struct Read<'x, M: Memory + ?Sized> {
    of: &'x Mem<M>,
    from: usize,
    to: usize,
}

/// A part of memory for a call to read and write, which [`Mem::part_mut`] gives.
pub struct Write<'x, M: Memory + ?Sized> {
    of: &'x Mem<M>,
    from: usize,
    to: usize,
    /// It borrows the memory mutably, so that no part but those split off it reaches the memory with it.
    alone: PhantomData<&'x mut Mem<M>>,
}

/// The part for a call to read alone, `Read::from(part)`: one of those that a part was split in, say.
impl<'x, M: Memory + ?Sized> From<Write<'x, M>> for Read<'x, M> {
    fn from(part: Write<'x, M>) -> Read<'x, M> {
        Read { of: part.of, from: part.from, to: part.to }
    }
}

impl<M: Memory + ?Sized> Write<'_, M> {
    /// The part's elements before its element `mid`, and those from it on, as `split_at_mut` splits a slice: two parts,
    /// which one call is given both of, to read the one and write the other, say. Of a `mid` past the part's end, the
    /// first is all of the part, and the second is an error of the call's that is given it, when it is made.
    ///
    /// ```
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
    /// let mut x = g.memory(vec![1, 2, 3, 0, 0, 0])?;
    /// cpu0.call(&mut g, x.part_mut(..).split_at(3), |(from, to)| to.copy_from_slice(from));
    /// g.run()?;
    /// assert_eq!(x.host(&g)?, [1, 2, 3, 1, 2, 3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn split_at(self, mid: usize) -> (Self, Self) {
        let mid = self.from.saturating_add(mid);
        // The first ends where the part does at the latest, so that it reaches none of what was split off the part.
        (Write { to: mid.min(self.to), ..self }, Write { from: mid, ..self })
    }
}

/// What a call at a place `P` reads and writes: a part of memory, or a tuple of parts, of 12 at most, or a tuple of
/// tuples of them. The call's closure is given each part as the place reaches it, a tuple of them for a tuple: `&[T]`
/// and `&mut [T]` at a [`Cpu`], and a [`Part`](kernite_cuda::Part) of a buffer at a [`Gpu`](crate::Gpu).
pub trait Access<P: ?Sized>: Sealed {
    /// What the call's closure is given.
    type Given<'a>;

    /// What the graph keeps of it.
    #[doc(hidden)]
    type Kept: 'static;

    /// What the graph numbered `graph` keeps of it for a call at `place`, and, at the end of `uses`, what it reads and
    /// writes; none if it is of another graph's memory.
    #[doc(hidden)]
    fn keep(self, graph: u64, place: &P, uses: &mut Vec<Use>) -> Option<Self::Kept>;

    /// What the call's closure is given, or why it is not.
    ///
    /// # Safety
    ///
    /// The memory is there for `'a`, nothing writes the elements that it reads, and nothing else reaches those that it
    /// writes.
    #[doc(hidden)]
    unsafe fn give<'a>(kept: &Self::Kept) -> Result<Self::Given<'a>, AnyError>;
}

/// A part of memory, as the graph keeps it.
#[doc(hidden)]
pub struct Kept<L> {
    of: L,
    from: usize,
    to: usize,
}

impl<M: Memory + ?Sized> Sealed for Read<'_, M> {}

impl<P: ?Sized, M: Reach<P> + ?Sized> Access<P> for Read<'_, M> {
    type Given<'a> = <M::Lend as Lend>::Read<'a>;
    type Kept = Kept<M::Lend>;

    fn keep(self, graph: u64, place: &P, uses: &mut Vec<Use>) -> Option<Kept<M::Lend>> {
        let Read { of, from, to } = self;
        if of.graph != graph {
            return None;
        }
        uses.push(Use { memory: of.number, from, to, writes: false });
        // SAFETY: the memory is of the graph that the call is being written to, which no run of reaches it meanwhile,
        // and nor has the host a slice of it.
        Some(Kept { of: unsafe { M::lend(of.base, place, Seal) }, from, to })
    }

    unsafe fn give<'a>(kept: &Kept<M::Lend>) -> Result<Self::Given<'a>, AnyError> {
        // SAFETY: the caller's.
        unsafe { kept.of.read(kept.from, kept.to) }
    }
}

impl<M: Memory + ?Sized> Sealed for Write<'_, M> {}

impl<P: ?Sized, M: Reach<P> + ?Sized> Access<P> for Write<'_, M> {
    type Given<'a> = <M::Lend as Lend>::Write<'a>;
    type Kept = Kept<M::Lend>;

    fn keep(self, graph: u64, place: &P, uses: &mut Vec<Use>) -> Option<Kept<M::Lend>> {
        let Write { of, from, to, alone: _ } = self;
        if of.graph != graph {
            return None;
        }
        uses.push(Use { memory: of.number, from, to, writes: true });
        // SAFETY: the memory is of the graph that the call is being written to, which no run of reaches it meanwhile,
        // and nor has the host a slice of it.
        Some(Kept { of: unsafe { M::lend(of.base, place, Seal) }, from, to })
    }

    unsafe fn give<'a>(kept: &Kept<M::Lend>) -> Result<Self::Given<'a>, AnyError> {
        // SAFETY: the caller's.
        unsafe { kept.of.write(kept.from, kept.to) }
    }
}

impl<M: Memory + ?Sized> Sealed for &Mem<M> {}

/// All of the memory for a call to read, as [`Mem::part`] gives it of `..`: `&x`.
impl<P: ?Sized, M: Reach<P> + ?Sized> Access<P> for &Mem<M> {
    type Given<'a> = <M::Lend as Lend>::Read<'a>;
    type Kept = Kept<M::Lend>;

    fn keep(self, graph: u64, place: &P, uses: &mut Vec<Use>) -> Option<Kept<M::Lend>> {
        self.part(..).keep(graph, place, uses)
    }

    unsafe fn give<'a>(kept: &Kept<M::Lend>) -> Result<Self::Given<'a>, AnyError> {
        // SAFETY: the caller's.
        unsafe { <Read<'_, M> as Access<P>>::give(kept) }
    }
}

impl<M: Memory + ?Sized> Sealed for &mut Mem<M> {}

/// All of the memory for a call to read and write, as [`Mem::part_mut`] gives it of `..`: `&mut x`.
impl<P: ?Sized, M: Reach<P> + ?Sized> Access<P> for &mut Mem<M> {
    type Given<'a> = <M::Lend as Lend>::Write<'a>;
    type Kept = Kept<M::Lend>;

    fn keep(self, graph: u64, place: &P, uses: &mut Vec<Use>) -> Option<Kept<M::Lend>> {
        self.part_mut(..).keep(graph, place, uses)
    }

    unsafe fn give<'a>(kept: &Kept<M::Lend>) -> Result<Self::Given<'a>, AnyError> {
        // SAFETY: the caller's.
        unsafe { <Write<'_, M> as Access<P>>::give(kept) }
    }
}

macro_rules! tuples {
    ($(($($a:ident $n:tt),*))*) => { $(
        impl<$($a: Sealed),*> Sealed for ($($a,)*) {}

        impl<P: ?Sized, $($a: Access<P>),*> Access<P> for ($($a,)*) {
            type Given<'a> = ($($a::Given<'a>,)*);
            type Kept = ($($a::Kept,)*);

            fn keep(self, _graph: u64, _place: &P, _uses: &mut Vec<Use>) -> Option<Self::Kept> {
                Some(($(self.$n.keep(_graph, _place, _uses)?,)*))
            }

            unsafe fn give<'a>(_kept: &Self::Kept) -> Result<Self::Given<'a>, AnyError> {
                // SAFETY: the caller's.
                Ok(($(unsafe { $a::give(&_kept.$n) }?,)*))
            }
        }
    )* };
}

tuples! {
    ()
    (A 0)
    (A 0, B 1)
    (A 0, B 1, C 2)
    (A 0, B 1, C 2, D 3)
    (A 0, B 1, C 2, D 3, E 4)
    (A 0, B 1, C 2, D 3, E 4, F 5)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11)
}

/// What a call returns: nothing, or a result whose error the graph's run returns.
#[diagnostic::on_unimplemented(
    message = "a call of a graph returns `()` or a `Result<(), E>`, and not `{Self}`",
    note = "what it works out goes to memory of the graph, as `calls!` writes it for `cpu0: sums[0] = kernel(&x)`"
)]
pub trait Outcome {
    /// The result.
    #[doc(hidden)]
    fn outcome(self) -> Result<(), AnyError>;
}

impl Outcome for () {
    fn outcome(self) -> Result<(), AnyError> {
        Ok(())
    }
}

impl<E: Into<AnyError>> Outcome for Result<(), E> {
    fn outcome(self) -> Result<(), AnyError> {
        self.map_err(Into::into)
    }
}

/// What a call is given of a part, as kernite-macros' `calls!` hands it on: lent, where the call says `&x` or `&mut x`,
/// and its address, where it says `&raw const x` or `&raw mut x`.
#[doc(hidden)]
pub trait Arg {
    /// The part, lent.
    type Lent<'a>
    where
        Self: 'a;

    /// The address of its first element.
    type Address;

    /// The part, lent.
    fn lend(&mut self) -> Self::Lent<'_>;

    /// The address of its first element.
    fn address(&mut self) -> Self::Address;
}

impl<T> Arg for &[T] {
    type Lent<'a>
        = &'a [T]
    where
        Self: 'a;
    type Address = *const T;

    fn lend(&mut self) -> &[T] {
        self
    }

    fn address(&mut self) -> *const T {
        self.as_ptr()
    }
}

impl<T> Arg for &mut [T] {
    type Lent<'a>
        = &'a mut [T]
    where
        Self: 'a;
    type Address = *mut T;

    fn lend(&mut self) -> &mut [T] {
        self
    }

    fn address(&mut self) -> *mut T {
        self.as_mut_ptr()
    }
}

/// What a method of a call is called on, as kernite-macros' `calls!` borrows it when the call is written: a value where
/// it is, and what a reference is to for as long as the reference lasts, as a method's lookup finds `&self` of either.
#[doc(hidden)]
pub trait Receiver {
    /// The receiver, borrowed.
    fn __kernite_borrowed(&self) -> &Self {
        self
    }
}

impl<T: ?Sized> Receiver for T {}
