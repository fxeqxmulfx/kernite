//! A GPU as a place, and its memory as the calls there reach it.

use std::ops::Range;
use std::ptr::NonNull;

use kernite_cuda::{Buffer, Cuda, Event, Memory as _, MemoryMut, Part, Plain, Ptr, Stream, Unified};

use crate::error::{AnyError, Error};
use crate::memory::sealed::{Seal, Sealed};
use crate::memory::{Arg, Holds, Hosted, Lend, Memory, Reach, Slice, past};
use crate::queue::Queue;

/// A stream of a GPU, as a place for the calls of graphs. The calls there are made on the thread that runs the graph:
/// each launches kernels, copies and zeros, which go to the stream, and has ended once the GPU has done them.
///
/// The GPU does the work of one stream in the order it was given, and that of several at once, where it has room: it
/// has an engine of its own for the copies each way, beside its kernels. A call at one that waits for a call at another
/// of the same GPU is made before that has ended, and the GPU does the waiting.
pub struct Gpu {
    cuda: Cuda,
    /// The stream; the null stream if none.
    stream: Option<Stream>,
}

impl Gpu {
    /// The null stream of the GPU of `cuda`: what all of its work goes to unless the program says another stream.
    /// [`Graph::run`](crate::Graph::run) then waits for all the work of the GPU.
    pub fn new(cuda: &Cuda) -> Gpu {
        Gpu { cuda: cuda.clone(), stream: None }
    }

    /// A stream of the GPU of `cuda`, made now, whose work runs beside that of the GPU's other streams, but the null
    /// stream's: the two wait for each other.
    ///
    /// # Safety
    ///
    /// The work of a call at this stream reaches no memory that the work of a call at another stream of the GPU writes,
    /// and writes none that it reaches, where neither call waits for the other: the graph has a call wait for the
    /// memory that is the graph's, and cannot see what else a call reaches, as a buffer in a `RefCell` that two calls
    /// borrow.
    pub unsafe fn stream(cuda: &Cuda) -> Result<Gpu, Error> {
        Ok(Gpu { cuda: cuda.clone(), stream: Some(cuda.stream().map_err(Error::of)?) })
    }
}

// SAFETY: an event is the mark, which is done once all the work of its stream is that was given before it was recorded,
// and a stream that waits for one begins no work given after until then. What waits for a stream, and for the GPU,
// waits for its work, and where it is an error, the GPU does no more of it. What the calls at two streams reach beside
// the memory of the graph, the caller of `Gpu::stream` answers for.
unsafe impl Queue for Gpu {
    type Mark = Event;

    fn is_beside(&self, other: &Self) -> bool {
        self.cuda == other.cuda
    }

    fn give(&self, call: impl FnOnce() -> Result<(), AnyError>) -> Result<(), AnyError> {
        match &self.stream {
            // SAFETY: no work of another stream that may run beside the call's writes memory that it reaches, or
            // reaches memory that it writes. If it is the graph's, the calls that do wait for one another. If it is
            // not, the caller of `Gpu::stream` says so. The stream is a blocking one, which the null stream's work and
            // the drop of memory wait for.
            Some(stream) => unsafe { stream.run(call) },
            None => call(),
        }
    }

    fn mark(&self) -> Result<Event, AnyError> {
        Ok(self.cuda.event()?)
    }

    fn record(&self, mark: &Event) -> Result<(), AnyError> {
        Ok(mark.record()?)
    }

    fn wait(&self, mark: &Event) -> Result<(), AnyError> {
        Ok(mark.wait()?)
    }

    fn has_ended(&self, mark: &Event) -> Result<bool, AnyError> {
        Ok(mark.done()?)
    }

    fn sync(&self) -> Result<(), AnyError> {
        Ok(self.stream.as_ref().map_or_else(|| self.cuda.sync(), Stream::sync)?)
    }
}

/// Memory of a GPU's, a part of which a launcher and a copy take.
pub trait Device: MemoryMut<Self::Element> + 'static {
    /// What it has elements of.
    type Element: Plain;

    /// How many it has.
    fn elements(&self) -> usize;

    /// Its elements in `range`, to read, if it has them.
    fn elements_in(&self, range: Range<usize>) -> Option<Part<&Self>>;

    /// Its elements in `range`, to write, if it has them.
    fn elements_mut_in(&mut self, range: Range<usize>) -> Option<Part<&mut Self>>;
}

macro_rules! device {
    ($memory:ty) => {
        impl<T: Plain + 'static> Device for $memory {
            type Element = T;

            fn elements(&self) -> usize {
                self.len()
            }

            fn elements_in(&self, range: Range<usize>) -> Option<Part<&Self>> {
                self.part(range).ok()
            }

            fn elements_mut_in(&mut self, range: Range<usize>) -> Option<Part<&mut Self>> {
                self.part_mut(range).ok()
            }
        }

        impl<T: Plain + 'static> Sealed for $memory {}
    };
}

device!(Buffer<T>);
device!(Unified<'static, T>);

/// The address of memory of the GPU that a call which reaches it is at; or why it is of none there.
#[doc(hidden)]
pub struct OnGpu<M>(Result<*mut M, &'static str>);

impl<M> Clone for OnGpu<M> {
    fn clone(&self) -> OnGpu<M> {
        *self
    }
}

impl<M> Copy for OnGpu<M> {}

impl<M: Device> OnGpu<M> {
    /// The address of `memory`, for a call at `gpu`.
    ///
    /// # Safety
    ///
    /// The memory is there, and nothing reaches it.
    unsafe fn at(memory: *mut M, gpu: &Gpu) -> OnGpu<M> {
        // SAFETY: the caller's.
        match unsafe { (*memory).is_on(&gpu.cuda) } {
            true => OnGpu(Ok(memory)),
            // The work that a launch gives another GPU is not of the call's stream.
            false => OnGpu(Err("the memory is on another GPU than the call is at")),
        }
    }
}

impl<M: Device> Lend for OnGpu<M> {
    type Read<'a> = Part<&'a M>;
    type Write<'a> = Part<&'a mut M>;

    unsafe fn read<'a>(self, from: usize, to: usize) -> Result<Part<&'a M>, AnyError> {
        // SAFETY: the memory is there: the caller's. What the host has of it is reached by the calls at GPUs alone,
        // which are made one at a time, on the thread that runs the graph, and this one reads it.
        let memory = unsafe { &*self.0? };
        memory.elements_in(from..to).ok_or_else(|| past(from, to, memory.elements()))
    }

    unsafe fn write<'a>(self, from: usize, to: usize) -> Result<Part<&'a mut M>, AnyError> {
        // SAFETY: as in `read`, and this call reaches it here alone.
        let memory = unsafe { &mut *self.0? };
        let elements = memory.elements();
        memory.elements_mut_in(from..to).ok_or_else(|| past(from, to, elements))
    }
}

impl<M: Device> Arg for Part<&M> {
    type Lent<'a>
        = &'a Self
    where
        Self: 'a;
    type Address = Ptr<M::Element>;

    fn lend(&mut self) -> &Self {
        self
    }

    fn address(&mut self) -> Ptr<M::Element> {
        self.ptr()
    }
}

impl<M: Device> Arg for Part<&mut M> {
    type Lent<'a>
        = &'a mut Self
    where
        Self: 'a;
    type Address = Ptr<M::Element>;

    fn lend(&mut self) -> &mut Self {
        self
    }

    fn address(&mut self) -> Ptr<M::Element> {
        self.ptr()
    }
}

impl<T: Plain + 'static> Holds for Buffer<T> {
    type Memory = Buffer<T>;

    fn memory(&mut self) -> &mut Buffer<T> {
        self
    }
}

impl<T: Plain + 'static> Holds for Unified<'static, T> {
    type Memory = Unified<'static, T>;

    fn memory(&mut self) -> &mut Unified<'static, T> {
        self
    }
}

impl<T: Plain + 'static> Holds for Common<T> {
    type Memory = Common<T>;

    fn memory(&mut self) -> &mut Common<T> {
        self
    }
}

impl<T: Plain + 'static> Memory for Buffer<T> {
    type Base = *mut Buffer<T>;

    fn base(&mut self) -> Result<(*mut Buffer<T>, usize), AnyError> {
        Ok((self, self.len()))
    }
}

impl<T: Plain + 'static> Reach<Gpu> for Buffer<T> {
    type Lend = OnGpu<Buffer<T>>;

    unsafe fn lend(memory: *mut Buffer<T>, gpu: &Gpu, _: Seal) -> OnGpu<Buffer<T>> {
        // SAFETY: the caller's.
        unsafe { OnGpu::at(memory, gpu) }
    }
}

impl<T: Plain + 'static> Memory for Unified<'static, T> {
    /// What the host has of it, and the host's slice.
    type Base = (*mut Unified<'static, T>, Slice<T>);

    fn base(&mut self) -> Result<(Self::Base, usize), AnyError> {
        // The GPU has done the work that was given before, and is given no more that reaches the memory but the calls'.
        let host = Slice::of(self.host_mut()?);
        Ok(((self, host), self.len()))
    }
}

impl<T: Plain + 'static> Hosted for Unified<'static, T> {
    type Element = T;

    fn slice((_, host): Self::Base) -> Slice<T> {
        host
    }
}

impl<T: Plain + 'static> Reach<Gpu> for Unified<'static, T> {
    type Lend = OnGpu<Unified<'static, T>>;

    unsafe fn lend((memory, _): Self::Base, gpu: &Gpu, _: Seal) -> OnGpu<Unified<'static, T>> {
        // SAFETY: the caller's.
        unsafe { OnGpu::at(memory, gpu) }
    }
}

/// Memory that the host and a GPU both reach, or the host alone, where the program has no GPU. Its type is the same
/// either way, and so is the graph that has it: calls at CPUs reach it, and only those at a GPU are written or not.
///
/// ```
/// use kernite_cuda::Cuda;
/// use kernite_graph::{Common, Cpu, Gpu, Graph};
///
/// let cuda = (Cuda::count()? > 0).then(Cuda::new).transpose()?;
/// let mut g = Graph::new();
/// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
/// let mut x = g.memory(Common::new(cuda.as_ref(), 1000)?)?;
/// cpu0.call(&mut g, x.part_mut(..), |x| x.fill(1));
/// if let Some(cuda) = &cuda {
///     let gpu0 = g.queue(Gpu::new(cuda));
///     let mut a = g.memory(cuda.alloc(1000)?)?;
///     gpu0.call(&mut g, (x.part(..), a.part_mut(..)), |(x, mut a)| cuda.copy(&mut a, &x));
/// }
/// g.run()?;
/// assert_eq!(x.host(&g)?.iter().sum::<u32>(), 1000);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub enum Common<T: Plain + 'static> {
    /// The host's alone. A call at a GPU that is given it is an error: `the memory is the host's alone`.
    Host(Vec<T>),
    /// The host's and a GPU's.
    Both(Unified<'static, T>),
}

impl<T: Plain + 'static> Common<T> {
    /// `len` elements, all zero: page-locked memory, which the GPU of `cuda` reaches as well, or the host's, where
    /// there is none.
    pub fn new(cuda: Option<&Cuda>, len: usize) -> Result<Common<T>, Error> {
        match cuda {
            Some(cuda) => Ok(Common::Both(cuda.pinned(len).map_err(Error::of)?)),
            None => Ok(Common::Host(vec![T::default(); len])),
        }
    }
}

impl<T: Plain + 'static> Sealed for Common<T> {}

impl<T: Plain + 'static> Memory for Common<T> {
    /// What the host has of what a GPU reaches, if one does, and the host's slice.
    type Base = (Option<NonNull<Unified<'static, T>>>, Slice<T>);

    fn base(&mut self) -> Result<(Self::Base, usize), AnyError> {
        match self {
            Common::Host(x) => {
                let (host, len) = x.as_mut_slice().base()?;
                Ok(((None, host), len))
            }
            Common::Both(x) => {
                let ((memory, host), len) = x.base()?;
                Ok(((NonNull::new(memory), host), len))
            }
        }
    }
}

impl<T: Plain + 'static> Hosted for Common<T> {
    type Element = T;

    fn slice((_, host): Self::Base) -> Slice<T> {
        host
    }
}

impl<T: Plain + 'static> Reach<Gpu> for Common<T> {
    type Lend = OnGpu<Unified<'static, T>>;

    unsafe fn lend((memory, _): Self::Base, gpu: &Gpu, _: Seal) -> OnGpu<Unified<'static, T>> {
        match memory {
            // SAFETY: the caller's.
            Some(memory) => unsafe { OnGpu::at(memory.as_ptr(), gpu) },
            None => OnGpu(Err("the memory is the host's alone")),
        }
    }
}
