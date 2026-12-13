//! A copy from one memory to another, which does not wait: on the current stream. And the copies and zeros at
//! addresses that a program works out, which nothing checks.

use std::ops::Range;

use super::stream::Run;
use super::{Cuda, Driver, Error, Event, Memory, MemoryMut, Plain, Ptr, Stream, Unified, bytes, pieces, same_len};

impl Cuda {
    /// Copies what `from` holds to `to`, on the current stream of this GPU: after the work that stream was given
    /// before, and before the work it is given after. The call returns once the copy is queued, and does not wait for
    /// it.
    ///
    /// Each is memory of this GPU: a [`Buffer`], or [`Unified`] memory of `'static` that is managed, page-locked or
    /// registered for good, or a [`Part`] of either, one that `part_mut` gives for `to`. Either may be of either kind:
    /// the copy tells the direction by the addresses, so one call copies from page-locked memory to a buffer, back, and
    /// from a buffer to a buffer, and a copy from `from.part(0..3)` to `to.part_mut(2..5)` copies a part into a part. A
    /// copy in a [`Stream::run`] of a stream of its own runs beside a kernel of another stream. A copy over the split
    /// of a buffer that [`Buffer::move_split`] moved is made a side of it at a time, as the driver ends the process on
    /// one over both sides from or to memory the host reaches.
    ///
    /// The host's calls that reach the memory wait for the copy, as they wait for a kernel: `read`, `write`, `host`,
    /// `host_mut` and dropping it.
    ///
    /// A copy on the null stream is as safe as a launch there, as the work of each stream and the null stream's wait
    /// for each other. In a [`Stream::run`], the `# Safety` of `run` holds for a copy as it does for a launch.
    ///
    /// ```no_run
    /// # use kernite_cuda::Cuda;
    /// let cuda = Cuda::new()?;
    /// let mut staged = cuda.pinned::<f32>(1 << 20)?;
    /// let mut weights = cuda.alloc::<f32>(1 << 20)?;
    /// staged.host_mut()?.fill(1.0);
    /// // The host goes on once the copy is queued, and a kernel launched now runs after it.
    /// cuda.copy(&mut weights, &staged)?;
    /// # Ok::<(), kernite_cuda::Error>(())
    /// ```
    ///
    /// `to` is borrowed mutably, so rustc refuses a copy of memory onto itself:
    ///
    /// ```compile_fail,E0502
    /// # let cuda = kernite_cuda::Cuda::new()?;
    /// let mut buffer = cuda.alloc::<f32>(4)?;
    /// cuda.copy(&mut buffer, &buffer)?;
    /// # Ok::<(), kernite_cuda::Error>(())
    /// ```
    ///
    /// A slice registered for less than for good is neither copied from nor to, as a `mem::forget` of what
    /// [`Cuda::register`] gave would give it back to the host with the copy still to be done. Only `Unified` memory of
    /// `'static` is [`Memory`], and `to` is [`MemoryMut`], which needs [`Memory`], so rustc refuses it in both places:
    ///
    /// ```compile_fail,E0597
    /// # let cuda = kernite_cuda::Cuda::new()?;
    /// let mut buffer = cuda.alloc::<f32>(4)?;
    /// let mut xs = vec![1.0f32; 4];
    /// cuda.copy(&mut buffer, &cuda.register(&mut xs)?)?;
    /// # Ok::<(), kernite_cuda::Error>(())
    /// ```
    ///
    /// An error says what is refused, and nothing is copied. Memory of another number of elements: `cuMemcpyAsync:
    /// memory of 4 elements copied from memory of 2`. Memory of another GPU: `cuMemcpyAsync: the memory is on another
    /// GPU than the copy is made on`: [`Buffer::copy_from`] copies a buffer to one of another GPU. A slice that
    /// [`Cuda::lend`] lent: the driver reads such a slice when the call is made, before the work the stream was given
    /// earlier has run, and writes it only after the call has waited for the stream. So its copy would not be queued in
    /// order, and it is refused. The error names [`Cuda::register`], which page-locks the slice where it is, and whose
    /// copies are queued in order.
    ///
    /// [`Buffer`]: super::Buffer
    /// [`Unified`]: super::Unified
    /// [`Part`]: super::Part
    /// [`Memory`]: super::Memory
    /// [`MemoryMut`]: super::MemoryMut
    /// [`Cuda::lend`]: super::Cuda::lend
    /// [`Cuda::register`]: super::Cuda::register
    /// [`Stream::run`]: super::Stream::run
    /// [`Buffer::copy_from`]: super::Buffer::copy_from
    /// [`Buffer::move_split`]: super::Buffer::move_split
    pub fn copy<T: Plain>(&self, to: &mut impl MemoryMut<T>, from: &impl Memory<T>) -> Result<(), Error> {
        let ((to, len, to_cut), (from, from_len, from_cut)) = (to.reach(self)?, from.reach(self)?);
        same_len("cuMemcpyAsync", "memory", len, "copied from memory of", from_len)?;
        let api = self.driver.current()?;
        pieces(len, [to_cut, from_cut], |first, n| {
            let at = (first * size_of::<T>()) as u64;
            // SAFETY: each address is of `n` elements of memory of this GPU, which the borrows keep for the call and
            // which lasts until the copy is done, as the host's calls that free or reach it wait for the copy. The
            // stream is the null stream, or one that a `run` of this thread holds.
            let copied =
                unsafe { (api.copy_async)(to.addr() + at, from.addr() + at, n * size_of::<T>(), self.driver.stream()) };
            api.check("cuMemcpyAsync", copied)
        })
    }

    /// Copies pieces of `from` to `to`, each `(at, range)` the elements `range` of `from` over those of `to` from `at`
    /// on, as [`copy`](Cuda::copy) does, on a stream apart of the copy's own: after the work that the null stream was
    /// given before, and beside the work that any stream is given after, which does not wait for it, so that a copy
    /// over the bus runs while kernels do. The stream is one that a copy beside before had, where one has given it
    /// back by its drop, and the copy queues behind what that one queued there. The copy holds the two until it is done: [`Beside::wait`] gives them back
    /// then, [`Settled`]; [`Beside::join`] gives them back at once, to the work that the current stream is given after,
    /// which waits for it; and dropping it waits for it. So no work and no call of the host reaches them while it runs,
    /// but what waits for it. Each is memory that a `mem::forget` of the copy leaves to it for good, of `'static`: a
    /// [`Buffer`], or [`Unified`] memory but a slice lent, which [`copy`](Cuda::copy) refuses as well; `from` may be an
    /// `Rc` or an `Arc` of either, which others hold to read it as well.
    ///
    /// ```no_run
    /// # use kernite_cuda::Cuda;
    /// let cuda = Cuda::new()?;
    /// let (mut staged, landing) = (cuda.pinned::<u32>(1 << 20)?, cuda.alloc::<u32>(1 << 20)?);
    /// staged.host_mut()?[..4].fill(7);
    /// let copy = cuda.copy_beside(landing, staged, &[(0, 0..4)])?;
    /// // Kernels launched now run while the copy does.
    /// let (landing, mut staged) = copy.wait()?;
    /// // No work of the GPU reaches what the copy held: the host writes it with no wait for the kernels.
    /// staged.host_mut()?[..4].fill(8);
    /// // Elements 0 to 3 over 8 to 11, and 0 and 1 over 16 and 17.
    /// let copy = cuda.copy_beside(landing.into_inner(), staged.into_inner(), &[(8, 0..4), (16, 0..2)])?;
    /// # Ok::<(), kernite_cuda::Error>(())
    /// ```
    ///
    /// The work it comes after is the null stream's, and with it that of each blocking stream, as the null stream's
    /// work waits for theirs: a stream apart's work does not reach the two, as the `# Safety` of [`Stream::run`] says.
    /// A piece past the end of either is refused, and nothing is copied: `cuMemcpyAsync: elements 2..9 of memory of 4
    /// elements`, as is memory of another GPU and a slice lent, as `copy` refuses them.
    ///
    /// [`Buffer`]: super::Buffer
    /// [`Unified`]: super::Unified
    pub fn copy_beside<T, To, From>(
        &self,
        to: To,
        from: From,
        pieces: &[(usize, Range<usize>)],
    ) -> Result<Beside<To, From>, Error>
    where
        T: Plain,
        To: MemoryMut<T> + 'static,
        From: Memory<T> + 'static,
    {
        let ((to_at, to_len, to_cut), (from_at, from_len, from_cut)) = (to.reach(self)?, from.reach(self)?);
        // An end past the addresses saturates, past the memory too.
        let within = |start: usize, end: usize, len: usize| match start <= end && end <= len {
            true => Ok(()),
            false => Err(Error::new("cuMemcpyAsync", format!("elements {start}..{end} of memory of {len} elements"))),
        };
        for (at, range) in pieces {
            within(range.start, range.end, from_len)?;
            within(*at, at.saturating_add(range.len()), to_len)?;
        }
        let (stream, before, done) = (self.stream_kept()?, self.event()?, self.event()?);
        let queued = Run::of(&stream, None).during(|| {
            before.record_null()?;
            before.wait()?;
            let api = self.driver.current()?;
            for (at, range) in pieces {
                let (at, start, len) = (*at, range.start, range.len());
                let cuts = [to_cut.saturating_sub(at).min(len), from_cut.saturating_sub(start).min(len)];
                super::pieces(len, cuts, |first, n| {
                    let (to_byte, from_byte) = ((at + first) * size_of::<T>(), (start + first) * size_of::<T>());
                    let (to, from) = (to_at.addr() + to_byte as u64, from_at.addr() + from_byte as u64);
                    // SAFETY: each address is of `n` elements of memory of this GPU that the copy holds until it is
                    // done, as `Beside` waits for it before it gives them back or drops them, or has the stream that
                    // it gives them to wait for it, and that no work given before reaches then: the null stream's,
                    // which the stream waits for, and each blocking stream's, which the null stream's waits for, are
                    // done; a stream apart's keeps from them, as its `run`'s contract says. The pieces are within both,
                    // as they were checked above.
                    let copied = unsafe { (api.copy_async)(to, from, n * size_of::<T>(), self.driver.stream()) };
                    api.check("cuMemcpyAsync", copied)
                })?;
            }
            done.record()
        });
        if let Err(error) = queued {
            // Some of the copy may be queued: the memory is dropped once it is done.
            let _ = stream.sync();
            return Err(error);
        }
        Ok(Beside { held: Some((to, from)), done, _stream: stream })
    }

    /// Copies the `len` elements at `from` to `to`, as [`copy`](Cuda::copy) does: on the current stream, and the call
    /// does not wait for it. Each address is one the GPU reaches, of its memory or of the host's that is page-locked,
    /// and the copy tells the direction by them. A `len` of more bytes than there are addresses is refused, and nothing
    /// is copied: `cuMemcpyAsync: 18446744073709551615 elements of 4 bytes are more bytes than there are addresses`.
    ///
    /// # Safety
    ///
    /// Each address is of `len` elements of memory of this GPU or of the host that the GPU reaches, which the two do
    /// not share, and which lasts until the copy is done: no work and no call of the host reaches the elements at `to`,
    /// nor writes those at `from`, until then. Where the elements at one address are on both sides of the split of a
    /// buffer that [`Buffer::move_split`] moved, those at the other are of the GPU's own memory or managed memory: the
    /// driver ends the process on such a copy from or to memory the host reaches, page-locked memory, say, or a
    /// buffer's granules in the host's memory. In a [`Stream::run`], the `# Safety` of `run` holds too.
    ///
    /// [`Stream::run`]: super::Stream::run
    /// [`Buffer::move_split`]: super::Buffer::move_split
    pub unsafe fn copy_at<T: Plain>(&self, to: Ptr<T>, from: Ptr<T>, len: usize) -> Result<(), Error> {
        let bytes = bytes::<T>("cuMemcpyAsync", len)?;
        let api = self.driver.current()?;
        // SAFETY: the caller's. The stream is the null stream, or one that a `run` of this thread holds.
        api.check("cuMemcpyAsync", unsafe { (api.copy_async)(to.addr(), from.addr(), bytes, self.driver.stream()) })
    }

    /// Sets the `len` elements at `at` to zero, as [`Buffer::zero`] does: on the current stream, and the call does not
    /// wait for it.
    ///
    /// # Safety
    ///
    /// `at` is the address of `len` elements of memory of this GPU, which last until the zeros are written, and no work
    /// and no call of the host reaches them until then. They are in one buffer, or the GPU's own memory of one buffer
    /// that [`Cuda::reserve`] made, or one granule of its host's: the driver refuses a zeroing over more. In a
    /// [`Stream::run`], the `# Safety` of `run` holds too.
    ///
    /// [`Buffer::zero`]: super::Buffer::zero
    /// [`Stream::run`]: super::Stream::run
    pub unsafe fn zero_at<T: Plain>(&self, at: Ptr<T>, len: usize) -> Result<(), Error> {
        self.driver.zero(at.addr(), bytes::<T>("cuMemsetD8Async", len)?)
    }

    /// Copies `data` to the GPU at `to`, as [`Buffer::write`] does: after the kernels launched before have run, but
    /// those of a stream apart.
    ///
    /// # Safety
    ///
    /// `to` is the address of `data.len()` elements of memory of this GPU, and no work reaches them until the copy is
    /// done: the driver may still copy from its own memory to the GPU's when the call returns, before the work that a
    /// stream apart is given. The elements are on one side of the split of a buffer that [`Buffer::move_split`] moved:
    /// the driver ends the process on a copy from the host's memory over both.
    ///
    /// [`Buffer::write`]: super::Buffer::write
    /// [`Buffer::move_split`]: super::Buffer::move_split
    pub unsafe fn write_at<T: Plain>(&self, to: Ptr<T>, data: &[T]) -> Result<(), Error> {
        self.driver.write(to.addr(), data, data.len())
    }

    /// Copies the `out.len()` elements at `from` to `out`, as [`Buffer::read_into`] does: after the kernels launched
    /// before have run, but those of a stream apart.
    ///
    /// # Safety
    ///
    /// `from` is the address of `out.len()` elements of memory of this GPU, which no work writes while the copy runs.
    /// The elements are on one side of the split of a buffer that [`Buffer::move_split`] moved: the driver ends the
    /// process on a copy to the host's memory over both.
    ///
    /// [`Buffer::read_into`]: super::Buffer::read_into
    /// [`Buffer::move_split`]: super::Buffer::move_split
    pub unsafe fn read_at<T: Plain>(&self, from: Ptr<T>, out: &mut [T]) -> Result<(), Error> {
        self.driver.read_into(from.addr(), out, out.len())
    }

    /// `Ok` if `memory` is of this GPU: memory of another is not copied here.
    pub(crate) fn reaches(&self, memory: &Driver) -> Result<(), Error> {
        let message = "the memory is on another GPU than the copy is made on";
        self.driver.require_same_gpu(memory, "cuMemcpyAsync", message)
    }
}

/// A copy that runs beside the GPU's other work, which [`Cuda::copy_beside`] queued: it holds the memory it copies to,
/// `To`, and from, `From`, until it is done. Dropping it waits for the copy, and then drops the memory.
pub struct Beside<To, From> {
    /// The memory, until [`wait`](Beside::wait) gives it back.
    held: Option<(To, From)>,
    /// Recorded after the copy.
    done: Event,
    /// The stream the copy was queued on.
    _stream: Stream,
}

impl<To, From> Beside<To, From> {
    /// Whether the copy is done, with no wait: an error if it failed.
    pub fn done(&self) -> Result<bool, Error> {
        self.done.done()
    }

    /// Waits for the copy, and gives back the memory it copied to and from, which no work of the GPU reaches: an error
    /// if the copy failed, and the memory is dropped.
    pub fn wait(mut self) -> Result<(Settled<To>, Settled<From>), Error> {
        self.done.sync()?;
        let held = self.held.take();
        let (to, from) = held.ok_or_else(|| Error::new("cuEventSynchronize", "a copy given back".into()))?;
        Ok((Settled(to), Settled(from)))
    }

    /// Gives back the memory it copies to and from at once, with no wait of the host's, to the work that the current
    /// stream is given after this call, which the GPU has wait for the copy, as it does the work of each stream that
    /// waits for that. The host's calls that reach the memory wait for the copy, as they wait for one on the stream:
    /// `read` and `write`, by the null stream; `host` and `host_mut`, and dropping it, for all of the GPU's work. An
    /// error if the stream cannot be made to wait, and the memory is dropped once the copy is done.
    ///
    /// ```no_run
    /// # use kernite_cuda::Cuda;
    /// let cuda = Cuda::new()?;
    /// let (staged, mut landing) = (cuda.pinned::<u32>(1 << 20)?, cuda.alloc::<u32>(1 << 20)?);
    /// let copy = cuda.copy_beside(cuda.alloc::<u32>(1 << 20)?, staged, &[(0, 0..1 << 20)])?;
    /// // Kernels launched now run while the copy does, and those launched after `join` after it.
    /// let (copied, staged) = copy.join()?;
    /// cuda.copy(&mut landing, &copied)?;
    /// # Ok::<(), kernite_cuda::Error>(())
    /// ```
    pub fn join(mut self) -> Result<(To, From), Error> {
        // The work the current stream is given after waits for the event, recorded after the copy: the null stream's,
        // or a blocking stream's, which the null stream's work after waits for; a stream apart's in a `run`, whose
        // `# Safety` answers for the work of other streams. The copy's own stream and events go once it is done.
        self.done.wait()?;
        let held = self.held.take();
        held.ok_or_else(|| Error::new("cuStreamWaitEvent", "a copy given back".into()))
    }
}

impl<To, From> Drop for Beside<To, From> {
    fn drop(&mut self) {
        if self.held.is_some() {
            // The memory is dropped once the copy is done: where it failed, it is done too.
            let _ = self.done.sync();
        }
    }
}

/// Memory that no work of the GPU reaches, which a [`Beside`] gives back once its copy is done: the work queued before
/// the copy that reaches it was done before the copy, and no launch and no copy is lent it while it is settled. So the
/// host reaches page-locked memory with no wait for the GPU's work, where [`Unified::host_mut`] waits for all of it.
/// [`into_inner`](Settled::into_inner) gives the memory back, for a launch or a copy to be lent.
///
/// [`Unified::host_mut`]: super::Unified::host_mut
pub struct Settled<M>(M);

impl<M> Settled<M> {
    /// The memory, to be lent again.
    pub fn into_inner(self) -> M {
        self.0
    }
}

impl<T: Plain> Settled<Unified<'static, T>> {
    /// What it holds, as the host reads and writes it: with no wait, but for managed memory, which a GPU may not let
    /// the host reach while it runs a kernel, and which this waits for the GPU's work for, as `host_mut` does.
    pub fn host_mut(&mut self) -> Result<&mut [T], Error> {
        self.0.host_settled()
    }
}
