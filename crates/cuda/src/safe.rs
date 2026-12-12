//! A launch of a kernel that is no `unsafe fn`: the memory it is lent, and what the host checks of the launch before
//! the kernel runs.

use std::ops::{Bound, Deref, RangeBounds};
use std::rc::Rc;
use std::sync::Arc;

use kernite_launch::Requirement;

use super::{Buffer, Cuda, Error, Grid, Module, Plain, Ptr, Unified, same_len, sealed};

/// Memory a kernel that is no `unsafe fn` reads, which its launcher borrows for the call: a [`Buffer`], a [`Part`] of
/// memory, or [`Unified`](super::Unified) memory of `'static`: managed or page-locked memory, or a slice the host lends
/// or registers for good. [`Cuda::copy`] takes it too, but for a slice that [`Cuda::lend`](super::Cuda::lend) lent,
/// which it refuses. The kernel and the copy are trusted with it until they are done, and the host's calls that reach
/// the memory wait for them first, as `read`, `write`, `host` and dropping the memory do; `atomics`, `host_now` and
/// `host_now_mut` wait for none, and the last two are `unsafe` for it. A slice lent or registered for less is not, as a
/// `mem::forget` of what [`Cuda::lend`](super::Cuda::lend) or [`Cuda::register`](super::Cuda::register) gave would give
/// it back to the host with no wait.
pub trait Memory<T: Plain>: sealed::Sealed {
    /// The address of its first element, for a kernel that is an `unsafe fn` to be given.
    fn ptr(&self) -> Ptr<T>;

    /// Whether it is memory of the GPU of `cuda`.
    fn is_on(&self, cuda: &Cuda) -> bool;

    /// Its address and how many elements it has, as a kernel of `module` is lent them. It is an error if it is memory
    /// of another GPU than the module's.
    fn lend(&self, module: &Module) -> Result<(Ptr<T>, usize), Error>;

    /// Its address, how many elements it has, and how many of them are before the split of a buffer that
    /// [`Buffer::move_split`] moved, all of them where none is, as a copy on the GPU of `cuda` reaches them. It is an
    /// error if it is memory of another GPU than `cuda`'s, or a slice that [`Cuda::lend`](super::Cuda::lend) lent.
    fn reach(&self, cuda: &Cuda) -> Result<(Ptr<T>, usize, usize), Error>;
}

/// Memory a kernel that is no `unsafe fn` writes: its launcher borrows it mutably, so that the host holds no slice of
/// it while the call lasts, and no other launcher is lent it. So the compiler refuses a slice the host holds across a
/// launch that writes the memory, and one memory lent twice, to be read and to be written:
///
/// ```compile_fail,E0499
/// # let cuda = kernite_cuda::Cuda::new()?;
/// fn launch(_: &mut impl kernite_cuda::MemoryMut<f32>) {}
/// let mut ys = cuda.managed::<f32>(4)?;
/// let slice = ys.host_mut()?;
/// launch(&mut ys);
/// slice[0] = 1.0;
/// # Ok::<(), kernite_cuda::Error>(())
/// ```
///
/// ```compile_fail,E0502
/// # let cuda = kernite_cuda::Cuda::new()?;
/// fn launch(_: &impl kernite_cuda::Memory<f32>, _: &mut impl kernite_cuda::MemoryMut<f32>) {}
/// let mut ys = cuda.alloc::<f32>(4)?;
/// launch(&ys, &mut ys);
/// # Ok::<(), kernite_cuda::Error>(())
/// ```
pub trait MemoryMut<T: Plain>: Memory<T> {}

impl<T: Plain> sealed::Sealed for Buffer<T> {}

impl<T: Plain> Memory<T> for Buffer<T> {
    fn ptr(&self) -> Ptr<T> {
        Buffer::ptr(self)
    }

    fn is_on(&self, cuda: &Cuda) -> bool {
        self.driver.is(&cuda.driver)
    }

    fn lend(&self, module: &Module) -> Result<(Ptr<T>, usize), Error> {
        module.reaches(&self.driver)?;
        Ok((self.ptr(), self.len))
    }

    fn reach(&self, cuda: &Cuda) -> Result<(Ptr<T>, usize, usize), Error> {
        cuda.reaches(&self.driver)?;
        Ok((self.ptr(), self.len, self.split().min(self.len)))
    }
}

impl<T: Plain> MemoryMut<T> for Buffer<T> {}

/// Memory that others may hold as well, an `Rc` or an `Arc` of it: a kernel and a copy read it as they read the memory,
/// and none writes it, as neither lends it mutably while another holds it. So a [`Cuda::copy_beside`] from one holds
/// it until the copy is done while the others read it, and a `mem::forget` of the copy leaves it to it for good. It is
/// no [`MemoryMut`]:
///
/// ```compile_fail,E0277
/// # let cuda = kernite_cuda::Cuda::new()?;
/// fn launch(_: &mut impl kernite_cuda::MemoryMut<f32>) {}
/// launch(&mut std::rc::Rc::new(cuda.alloc::<f32>(4)?));
/// # Ok::<(), kernite_cuda::Error>(())
/// ```
macro_rules! shared {
    ($rc:ident) => {
        impl<M: sealed::Sealed> sealed::Sealed for $rc<M> {}

        impl<T: Plain, M: Memory<T>> Memory<T> for $rc<M> {
            fn ptr(&self) -> Ptr<T> {
                (**self).ptr()
            }

            fn is_on(&self, cuda: &Cuda) -> bool {
                (**self).is_on(cuda)
            }

            fn lend(&self, module: &Module) -> Result<(Ptr<T>, usize), Error> {
                (**self).lend(module)
            }

            fn reach(&self, cuda: &Cuda) -> Result<(Ptr<T>, usize, usize), Error> {
                (**self).reach(cuda)
            }
        }
    };
}

shared!(Rc);
shared!(Arc);

/// A part of memory, from an element for a count, borrowed as `R` says: `&Buffer<T>` or `&Unified<'static, T>` to read
/// it, and `&mut` of either to write it, as `&xs[i..j]` and `&mut xs[i..j]` borrow a slice. [`Buffer::part`],
/// [`Buffer::part_mut`], [`Unified::part`](super::Unified::part) and
/// [`Unified::part_mut`](super::Unified::part_mut) give it. It is [`Memory`], and [`MemoryMut`] where it borrows
/// mutably, for a kernel that is no `unsafe fn` and for a copy to be lent that part alone, and none of the rest of the
/// memory it is a part of. A launch or a copy of it keeps the checks of that memory, which GPU it is on and whether it
/// is a slice that [`Cuda::lend`](super::Cuda::lend) lent.
///
/// ```no_run
/// # let cuda = kernite_cuda::Cuda::new()?;
/// let from = cuda.pinned::<f32>(16)?;
/// let mut to = cuda.alloc::<f32>(16)?;
/// // Elements 2 to 4 of `from` over elements 5 to 7 of `to`, queued as any copy is.
/// cuda.copy(&mut to.part_mut(5..8)?, &from.part(2..5)?)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// A part to write borrows the memory mutably, so rustc keeps the host from touching the memory while the part lasts,
/// and from taking another part of it, one that overlaps it or not, as `&mut xs[..8]` and `&mut xs[8..]` are refused:
///
/// ```compile_fail,E0502
/// # let cuda = kernite_cuda::Cuda::new()?;
/// let mut xs = cuda.alloc::<f32>(16)?;
/// let mut part = xs.part_mut(3..10)?;
/// let all = xs.read()?;
/// part.write(&[0.0; 7])?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ```compile_fail,E0499
/// # let cuda = kernite_cuda::Cuda::new()?;
/// let mut xs = cuda.alloc::<f32>(16)?;
/// let mut first = xs.part_mut(..8)?;
/// let mut second = xs.part_mut(8..)?;
/// first.write(&[0.0; 8])?;
/// second.write(&[0.0; 8])?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// A part to read is no memory to write, so a kernel that writes its memory, and a copy to it, are refused it:
///
/// ```compile_fail,E0277
/// # let cuda = kernite_cuda::Cuda::new()?;
/// fn launch(_: &mut impl kernite_cuda::MemoryMut<f32>) {}
/// let xs = cuda.alloc::<f32>(16)?;
/// launch(&mut xs.part(3..10)?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// A part gives parts of itself, of its range, as its memory does; one to write gives them borrowing it, so that two of
/// them are not written at once either:
///
/// ```compile_fail,E0499
/// # let cuda = kernite_cuda::Cuda::new()?;
/// let mut xs = cuda.alloc::<f32>(16)?;
/// let mut part = xs.part_mut(2..12)?;
/// let mut first = part.part_mut(..4)?;
/// let mut second = part.part_mut(4..)?;
/// first.write(&[0.0; 4])?;
/// second.write(&[0.0; 6])?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// A part of a buffer is read and written by the host as the buffer is: [`read`](Part::read),
/// [`read_into`](Part::read_into) and [`write`](Part::write) wait for the kernels launched before.
pub struct Part<R> {
    of: R,
    /// The address of the first element, and how many there are.
    addr: u64,
    len: usize,
}

impl<R> Part<R> {
    /// How many elements it has.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it has none.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// How many of its elements are before the split of a buffer, where `cut` elements of the memory at `at` that it
    /// is a part of are.
    fn cut<T>(&self, at: Ptr<T>, cut: usize) -> usize {
        cut.saturating_sub((self.addr - at.addr()) as usize / size_of::<T>()).min(self.len)
    }
}

/// Elements `range` of memory `of`, whose `len` elements of `T` are at `addr`, as `call` gives them: an error of `call`
/// that says which and how many there are, `part: elements 3..10 of 8`, where `range` ends past the end or before it
/// starts.
pub(super) fn part<O, T>(
    of: O,
    addr: u64,
    len: usize,
    range: impl RangeBounds<usize>,
    call: &'static str,
) -> Result<Part<O>, Error> {
    let from = match range.start_bound() {
        Bound::Included(&i) => Some(i),
        Bound::Excluded(&i) => i.checked_add(1),
        Bound::Unbounded => Some(0),
    };
    let to = match range.end_bound() {
        Bound::Included(&i) => i.checked_add(1),
        Bound::Excluded(&i) => Some(i),
        Bound::Unbounded => Some(len),
    };
    match (from, to) {
        (Some(from), Some(to)) if from <= to && to <= len => {
            Ok(Part { of, addr: addr + (from * size_of::<T>()) as u64, len: to - from })
        }
        _ => {
            let shown = |i: Option<usize>| i.map_or_else(|| "2^64".to_string(), |i| i.to_string());
            Err(Error::new(call, format!("elements {}..{} of {len}", shown(from), shown(to))))
        }
    }
}

impl<R> sealed::Sealed for Part<R> {}

impl<T: Plain, M: Memory<T>, R: Deref<Target = M>> Memory<T> for Part<R> {
    fn ptr(&self) -> Ptr<T> {
        Ptr::new(self.addr)
    }

    fn is_on(&self, cuda: &Cuda) -> bool {
        self.of.is_on(cuda)
    }

    fn lend(&self, module: &Module) -> Result<(Ptr<T>, usize), Error> {
        self.of.lend(module)?;
        Ok((Ptr::new(self.addr), self.len))
    }

    fn reach(&self, cuda: &Cuda) -> Result<(Ptr<T>, usize, usize), Error> {
        let (at, _, cut) = self.of.reach(cuda)?;
        Ok((Ptr::new(self.addr), self.len, self.cut(at, cut)))
    }
}

impl<T: Plain, M: MemoryMut<T>> MemoryMut<T> for Part<&mut M> {}

impl<T: Plain, R: Deref<Target = Buffer<T>>> Part<R> {
    /// What it holds, after the kernels launched before have run.
    pub fn read(&self) -> Result<Vec<T>, Error> {
        let mut out = vec![T::default(); self.len];
        self.read_into(&mut out)?;
        Ok(out)
    }

    /// Copies what it holds to `out`, after the kernels launched before have run. It is an error if `out` has not as
    /// many elements: `cuMemcpyDtoH: a part of a buffer of 4 elements read into 2`.
    pub fn read_into(&self, out: &mut [T]) -> Result<(), Error> {
        same_len("cuMemcpyDtoH", "a part of a buffer", self.len, "read into", out.len())?;
        self.of.driver.read_into(self.addr, out, self.cut(self.of.ptr(), self.of.split()))
    }
}

impl<T: Plain> Part<&mut Buffer<T>> {
    /// Copies `data` to it as [`Buffer::write`] copies to a buffer: after the kernels launched before have run, but
    /// those of a stream apart, and the words may not be on the GPU when it returns. It is an error if `data` has not
    /// as many elements: `cuMemcpyHtoD: a part of a buffer of 4 elements written with 2`.
    pub fn write(&mut self, data: &[T]) -> Result<(), Error> {
        same_len("cuMemcpyHtoD", "a part of a buffer", self.len, "written with", data.len())?;
        self.of.driver.write(self.addr, data, self.cut(self.of.ptr(), self.of.split()))
    }
}

/// Parts of a part: of one to read, to read; of one to write, to read or to write, borrowing it as it borrows its
/// memory, so that two of them are not written at once, as two of a buffer are not.
macro_rules! parts {
    ($memory:ty) => {
        impl<'a, T: Plain> Part<&'a $memory> {
            /// Its elements in `range`, as the memory's [`part`](Buffer::part) gives them of it: `xs.part(3..10)` is
            /// its elements 3 to 9. An error if `range` ends past its end or before it starts.
            pub fn part(&self, range: impl RangeBounds<usize>) -> Result<Part<&'a $memory>, Error> {
                part::<_, T>(self.of, self.addr, self.len, range, "part")
            }
        }

        impl<T: Plain> Part<&mut $memory> {
            /// Its elements in `range`, to read, borrowing it: an error if `range` ends past its end or before it
            /// starts.
            pub fn part(&self, range: impl RangeBounds<usize>) -> Result<Part<&$memory>, Error> {
                part::<_, T>(&*self.of, self.addr, self.len, range, "part")
            }

            /// Its elements in `range`, to write, borrowing it mutably, as [`part_mut`](Buffer::part_mut) borrows the
            /// memory: an error if `range` ends past its end or before it starts.
            pub fn part_mut(&mut self, range: impl RangeBounds<usize>) -> Result<Part<&mut $memory>, Error> {
                part::<_, T>(&mut *self.of, self.addr, self.len, range, "part_mut")
            }
        }
    };
}

parts!(Buffer<T>);
parts!(Unified<'static, T>);

/// Checks a launch of `kernel`, which is no `unsafe fn`, over `grid`, before the kernel runs, as
/// [`kernite_launch::check`] does, given `params`, `values`, `addresses` and `requires` as it takes them: an error is a
/// `cuLaunchKernel`'s, and no kernel runs.
pub fn holds(
    grid: &Grid,
    kernel: &str,
    params: &[&str],
    values: &[i128],
    addresses: &[u64],
    requires: &'static [Requirement],
) -> Result<(), Error> {
    let (blocks, threads) = (grid.blocks.map(u64::from), grid.threads.map(u64::from));
    kernite_launch::check(blocks, threads, grid.shared.into(), kernel, params, values, addresses, requires)
        .map_err(|message| Error::new("cuLaunchKernel", message))
}

#[cfg(test)]
mod tests {
    use kernite_launch::{Quantity, Why};

    use super::*;

    /// Where a part of `range` of `len` elements starts and how many it takes, or none if it is an error.
    fn bounds(range: impl RangeBounds<usize>, len: usize) -> Option<(usize, usize)> {
        part::<_, u32>((), 0, len, range, "part").ok().map(|p| (p.addr as usize / 4, p.len))
    }

    /// A range of the elements of 16 is where it starts and how many it takes, whichever way it is written, as a
    /// slice's is: `3..=2` is empty, at 3. One that ends past the end or before it starts is an error, of the call
    /// named, that says which elements of how many, and so is a bound that is past what a number holds.
    #[test]
    #[expect(clippy::reversed_empty_ranges, reason = "a range back to front is what the test refuses")]
    fn a_range_is_where_it_starts_and_how_many_it_takes_and_none_ends_past_the_end_or_before_the_start() {
        assert_eq!(bounds(3..10, 16), Some((3, 7)));
        assert_eq!(bounds(3.., 16), Some((3, 13)));
        assert_eq!(bounds(..5, 16), Some((0, 5)));
        assert_eq!(bounds(.., 16), Some((0, 16)));
        assert_eq!(bounds(3..=9, 16), Some((3, 7)));
        assert_eq!(bounds(3..=2, 16), Some((3, 0)));
        assert_eq!(bounds(..=15, 16), Some((0, 16)));
        assert_eq!(
            (bounds(2..2, 16), bounds(16.., 16), bounds(16..16, 16)),
            (Some((2, 0)), Some((16, 0)), Some((16, 0)))
        );
        assert_eq!(bounds((Bound::Excluded(2), Bound::Excluded(5)), 16), Some((3, 2)));
        for (what, got) in [
            ("5..3", bounds(5..3, 16)),
            ("0..17", bounds(0..17, 16)),
            ("17..", bounds(17.., 16)),
            ("..=16", bounds(..=16, 16)),
            ("5..=3", bounds(5..=3, 16)),
            ("usize::MAX..", bounds(usize::MAX.., 16)),
            ("..=usize::MAX", bounds(..=usize::MAX, 16)),
        ] {
            assert_eq!(got, None, "{what}");
        }
        assert_eq!(bounds((Bound::Excluded(usize::MAX), Bound::Unbounded), 16), None);
        assert_eq!(bounds(0..0, 0), Some((0, 0)));
        assert_eq!(bounds(1..1, 0), None);
        let said = |e: Result<Part<()>, Error>| e.err().map(|e| e.to_string());
        assert_eq!(said(part::<_, u32>((), 0, 16, 5..17, "part")).as_deref(), Some("part: elements 5..17 of 16"));
        assert_eq!(said(part::<_, u32>((), 0, 16, 5..3, "part_mut")).as_deref(), Some("part_mut: elements 5..3 of 16"));
        assert_eq!(
            said(part::<_, u32>((), 0, 16, ..=usize::MAX, "part")).as_deref(),
            Some("part: elements 0..2^64 of 16")
        );
    }

    #[test]
    fn a_launch_that_does_not_hold_what_the_kernel_needs_is_a_cu_launch_kernel_error() {
        const N: Requirement =
            Requirement { sums: &[&[(1, &[Quantity::Len(0)]), (-1, &[Quantity::Param(1)])]], why: Why::Inside(0) };
        assert_eq!(holds(&Grid::new(4, 256), "saxpy", &["x", "n"], &[1000, 1000], &[0; 2], &[N]), Ok(()));
        let e = holds(&Grid::new(4, 256), "saxpy", &["x", "n"], &[999, 1000], &[0; 2], &[N]).err();
        assert_eq!(
            e.map(|e| e.to_string()).as_deref(),
            Some(
                "cuLaunchKernel: `saxpy` is safe on this launch only if `x.len() >= n`, so that each element it \
                 reaches of `x` is inside it, and that does not hold: `x.len()` is 999, `n` is 1000"
            )
        );
    }
}
