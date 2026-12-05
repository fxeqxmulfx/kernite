//! The calls of a sanitizer's runtime, LLVM's compiler-rt, that kernite writes where a build asks for them, to check
//! an access of memory. For AddressSanitizer, a call of `__asan_loadN` or `__asan_storeN` before it, with the address
//! and the size. For ThreadSanitizer, a call of `__tsan_read..` or `__tsan_write..` before it; after a load of 8 bytes
//! or fewer, which x86 makes atomic, an atomic load of the runtime's, which acquires; and around a locked instruction,
//! an atomic before, which releases, and one after. A call keeps what the kernel holds: kernite pushes and pops the
//! flags and every register a call of the C ABI may change, and saves every vector around it where the kernel holds
//! one, as the runtime may change them all.

use kernite_build::Sanitizer;
use kernite_core::{Access, Arg, Base, Class, Flow, Inst, Mem, Operand, PReg, Width};

use crate::op::Op;
use crate::sysv::{RDI, RSP};

/// The registers a call of the C ABI may change that a check keeps, in the order it pushes them.
const SAVED: [&str; 9] = ["rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"];

/// Where, past the stack pointer at a check's call, it keeps what: the vectors from 0, the stack pointer before it was
/// aligned, and, for an access made a part at a time, the address, the mask's bits and the vector of indices.
const OLD: u32 = 512;
const AT: u32 = 520;
const MASK: u32 = 528;
const INDICES: u32 = 544;
const ROOM: u32 = 576;

/// Where, past the stack pointer once a check has pushed, the address of an instruction that is told of after it runs
/// is kept, in the slot it pushed before: past the registers and the flags, and the red zone that it skips.
const SLOT: usize = 8 * (SAVED.len() + 1) + 128;

/// What an instruction reaches: the access to check, by what is checked of it.
enum Reach {
    /// So many bytes at the address.
    Bytes(u32),
    /// A bit at an offset in this register past the address: the unit of so many bytes that the bit is in.
    Bit(PReg, u32),
    /// The lanes of so many bytes at the address whose bit of the mask, this vector's sign bits, is set.
    Masked(PReg, Width, u32),
    /// The lanes of a gather of so many bytes at the address plus its index, of the first vector and its width, times
    /// the scale, whose bit of the mask is set: the index of so many bytes, and the lanes so many.
    Gathered { index: PReg, wide: Width, scale: u8, mask: (PReg, Width), elem: u32, size: u32, lanes: u32 },
}

/// The lines that go before `inst` and after it to tell `sanitizer` of the memory it reaches through a pointer, and,
/// for ThreadSanitizer, at a static of the module's: none for one that reaches none, or the stack's alone. `address`
/// writes an address and `register` a register as the listing does, `vectors` says whether the kernel holds a vector,
/// and `label` gives a local label no other has.
pub(crate) fn check(
    sanitizer: Sanitizer,
    inst: &Inst<Op, PReg>,
    address: impl Fn(&Mem<PReg>) -> Result<String, String>,
    register: impl Fn(PReg, Width) -> Result<String, String>,
    vectors: bool,
    mut label: impl FnMut() -> u32,
) -> Result<(Vec<String>, Vec<String>), String> {
    let Some((mem, write, reach)) = reached(inst)? else { return Ok(Default::default()) };
    // Two threads may race on a static, which is no block that AddressSanitizer checks the bounds of.
    if sanitizer == Sanitizer::Address && matches!(mem.base, Base::Static(_)) {
        return Ok(Default::default());
    }
    let at = match reach {
        Reach::Gathered { .. } => Mem { index: None, ..mem },
        _ => mem,
    };
    let at = match (at.base, at.index) {
        (Base::None, None) => format!("[{}]", at.disp),
        _ => address(&at)?,
    };
    // What is to be in `rdi` for a call: the address, of a bit that of its unit.
    let mut first = vec![];
    if let Reach::Bit(offset, size) = reach {
        // The address is of registers that no push changes, and `rsi` is free once it is in `rdi`. A bit's offset is
        // pushed before, as the address may use `rsi`.
        first.push(format!("push {}", register(offset, Width::W64)?));
        first.extend([format!("lea rdi, {at}"), "pop rsi".into()]);
        match size {
            2 => first.push("movsx rsi, si".into()),
            4 => first.push("movsxd rsi, esi".into()),
            _ => {}
        }
        // The bit is in the unit `offset / (8 * size)` of them past the address, rounded down.
        first.push(format!("sar rsi, {}", (8 * size).trailing_zeros()));
        first.push(format!("lea rdi, [rdi + rsi*{size}]"));
    } else {
        first.push(format!("lea rdi, {at}"));
    }
    let name = inst.op.name();
    if sanitizer == Sanitizer::Thread
        && let Reach::Bytes(size) | Reach::Bit(_, size) = reach
    {
        if name.starts_with("lock.") || name == "xchg" {
            return Ok(locked(first, size, vectors));
        }
        // A call or a jump through memory has nothing after it to tell of it.
        if !write && size <= 8 && name != "call" && inst.flow == Flow::Next {
            return Ok(load(first, matches!(reach, Reach::Bit(..)), size, vectors, [label(), label()]));
        }
    }
    let lines = kept(&first, vectors, |out| match reach {
        Reach::Bytes(size) if sanitizer == Sanitizer::Thread && size > 16 => {
            out.push(format!("mov qword ptr [rsp + {AT}], rdi"));
            call(out, sanitizer, write, 16);
            out.push(format!("mov rdi, qword ptr [rsp + {AT}]"));
            out.push("lea rdi, [rdi + 16]".into());
            call(out, sanitizer, write, 16);
        }
        Reach::Bytes(size) | Reach::Bit(_, size) => call(out, sanitizer, write, size),
        Reach::Masked(mask, wide, size) => {
            out.push(format!("mov qword ptr [rsp + {AT}], rdi"));
            out.extend(movmsk(mask, wide, size));
            for i in 0..wide.bytes() / size {
                lane(out, i, label(), |out| {
                    out.push(format!("lea rdi, [rdi + {}]", i * size));
                    call(out, sanitizer, write, size);
                });
            }
        }
        Reach::Gathered { index, wide, scale, mask, elem, size, lanes } => {
            out.push(format!("mov qword ptr [rsp + {AT}], rdi"));
            out.extend(movmsk(mask.0, mask.1, size));
            let at = if wide == Width::W256 { 'y' } else { 'x' };
            out.push(format!("vmovups {at}mmword ptr [rsp + {INDICES}], {at}mm{}", index.hw));
            for i in 0..lanes {
                let from = INDICES + i * elem;
                lane(out, i, label(), |out| {
                    out.push(match elem {
                        4 => format!("movsxd rsi, dword ptr [rsp + {from}]"),
                        _ => format!("mov rsi, qword ptr [rsp + {from}]"),
                    });
                    out.push(format!("lea rdi, [rdi + rsi*{scale}]"));
                    call(out, sanitizer, write, size);
                });
            }
        }
    });
    Ok((lines, vec![]))
}

/// The lines that call the runtime, keeping what the kernel holds: with the flags and each register of [`SAVED`]
/// pushed, `first` makes what the calls take, from the registers the kernel has there; then, with the stack aligned and
/// every vector saved where `vectors`, `calls` writes the calls.
fn kept(first: &[String], vectors: bool, calls: impl FnOnce(&mut Vec<String>)) -> Vec<String> {
    let mut out: Vec<String> = vec!["lea rsp, [rsp - 128]".into(), "pushfq".into()];
    out.extend(SAVED.iter().map(|r| format!("push {r}")));
    out.extend_from_slice(first);
    out.extend(["mov rax, rsp".into(), "and rsp, -16".into(), format!("sub rsp, {ROOM}")]);
    out.push(format!("mov qword ptr [rsp + {OLD}], rax"));
    if vectors {
        out.extend((0..16).map(|i| format!("vmovups ymmword ptr [rsp + {}], ymm{i}", 32 * i)));
    }
    calls(&mut out);
    if vectors {
        out.extend((0..16).map(|i| format!("vmovups ymm{i}, ymmword ptr [rsp + {}]", 32 * i)));
    }
    out.push(format!("mov rsp, qword ptr [rsp + {OLD}]"));
    out.extend(SAVED.iter().rev().map(|r| format!("pop {r}")));
    out.extend(["popfq".into(), "lea rsp, [rsp + 128]".into()]);
    out
}

/// The lines that tell `sanitizer` of an access of `size` bytes, 16 at most for ThreadSanitizer, at the address in
/// `rdi`.
fn call(out: &mut Vec<String>, sanitizer: Sanitizer, write: bool, size: u32) {
    match sanitizer {
        Sanitizer::Address => {
            let kind = if write { "store" } else { "load" };
            out.extend([format!("mov esi, {size}"), format!("call __asan_{kind}N")]);
        }
        Sanitizer::Thread => {
            let kind = if write { "write" } else { "read" };
            let unaligned = if size == 1 { "" } else { "unaligned_" };
            out.push(format!("call __tsan_{unaligned}{kind}{size}"));
        }
    }
}

/// The lines before and after an instruction that is told of after it runs: `before`, which runs with a slot pushed
/// past the red zone and leaves the address there, and the calls of `after`, with that address in `rdi`. It is kept on
/// the stack between the two, as the instruction may change a register of it.
fn around(before: Vec<String>, vectors: bool, after: impl FnOnce(&mut Vec<String>)) -> (Vec<String>, Vec<String>) {
    let mut lines = vec!["lea rsp, [rsp - 128]".into(), "push rax".into()];
    lines.extend(before);
    let mut later = kept(&[format!("mov rdi, qword ptr [rsp + {SLOT}]")], vectors, after);
    later.push("lea rsp, [rsp + 136]".into());
    (lines, later)
}

/// The runtime's numbers of `memory_order_acquire` and `memory_order_acq_rel`.
const ACQUIRE: u32 = 2;
const ACQ_REL: u32 = 4;

/// The lines around a load of `size` bytes, 8 at most: after it, as it acquires, an atomic load of the runtime's at a
/// multiple of its size, where x86 makes it atomic, and else a plain read. The two labels are the way past each. Before
/// it there is no call: its address, which `first` makes in `rdi`, goes to the slot, and `rdi` is kept, and of a `bit`
/// at a register's offset `rsi` and the flags too, which `first` changes.
fn load(
    first: Vec<String>,
    bit: bool,
    size: u32,
    vectors: bool,
    [plain, done]: [u32; 2],
) -> (Vec<String>, Vec<String>) {
    let kept: &[&str] = if bit { &["rsi", "rdi"] } else { &["rdi"] };
    let mut before: Vec<String> = if bit { vec!["pushfq".into()] } else { vec![] };
    before.extend(kept.iter().map(|r| format!("push {r}")));
    let past = 8 * before.len();
    before.extend(first);
    before.push(format!("mov qword ptr [rsp + {past}], rdi"));
    before.extend(kept.iter().rev().map(|r| format!("pop {r}")));
    if bit {
        before.push("popfq".into());
    }
    around(before, vectors, |out| {
        if size > 1 {
            out.extend([format!("test rdi, {}", size - 1), format!("jnz {plain}f")]);
        }
        out.extend([format!("mov esi, {ACQUIRE}"), format!("call __tsan_atomic{}_load", 8 * size)]);
        if size > 1 {
            out.extend([format!("jmp {done}f"), format!("{plain}:")]);
            call(out, Sanitizer::Thread, false, size);
            out.push(format!("{done}:"));
        }
    })
}

/// The lines around a locked instruction, which reaches `size` bytes: before it, a fetch and add of 0 that releases to
/// every thread that acquires there, so that one that sees what the instruction writes has what this thread did before,
/// and after it a load that acquires, so that this thread has what each did whose write it read. Each is an atomic to
/// the runtime, as the instruction is. 16 bytes are two atomics of 8.
fn locked(mut first: Vec<String>, size: u32, vectors: bool) -> (Vec<String>, Vec<String>) {
    let parts: &[u32] = if size == 16 { &[0, 8] } else { &[0] };
    let bits = 8 * size.min(8);
    // Each word's call, with `rdi` at it and its arguments set again, as the call before may have changed them.
    let each = |out: &mut Vec<String>, arguments: &[String], call: String| {
        out.push(format!("mov qword ptr [rsp + {AT}], rdi"));
        for at in parts {
            out.push(format!("mov rdi, qword ptr [rsp + {AT}]"));
            if *at > 0 {
                out.push(format!("lea rdi, [rdi + {at}]"));
            }
            out.extend_from_slice(arguments);
            out.push(call.clone());
        }
    };
    // The value to add, 0, in `rsi`, and the order in `edx`.
    let add = |out: &mut Vec<String>| {
        let arguments = ["xor esi, esi".into(), format!("mov edx, {ACQ_REL}")];
        each(out, &arguments, format!("call __tsan_atomic{bits}_fetch_add"));
    };
    let read = |out: &mut Vec<String>| {
        each(out, &[format!("mov esi, {ACQUIRE}")], format!("call __tsan_atomic{bits}_load"));
    };
    first.push(format!("mov qword ptr [rsp + {SLOT}], rdi"));
    around(kept(&first, vectors, add), vectors, read)
}

/// The memory `inst` reaches that a sanitizer is told of, whether it writes it, and what of it: none for an instruction
/// that reaches no memory, `lea`, a prefetch or `clflush`, which take an address alone, or one of the stack's, of the
/// constants or of the code's, which no thread writes.
fn reached(inst: &Inst<Op, PReg>) -> Result<Option<(Mem<PReg>, bool, Reach)>, String> {
    let name = inst.op.name();
    if matches!(name, "lea" | "clflush" | "prefetcht0" | "prefetcht1" | "prefetcht2" | "prefetchnta") {
        return Ok(None);
    }
    // `vmaskmovdqu` stores at `rdi`, which it writes out nowhere, each byte whose byte of its second operand, its mask,
    // has its high bit set.
    if name == "vmaskmovdqu" {
        let Some(&Arg { operand: Operand::Reg(mask, wide), .. }) = inst.args.get(1) else {
            return Err(format!("`{name}` with no mask"));
        };
        let at = Mem { base: Base::Reg(RDI), index: None, disp: 0, width: Width::W128 };
        return Ok(Some((at, true, Reach::Masked(mask, wide, 1))));
    }
    let found = inst.args.iter().enumerate().find_map(|(i, a)| match a.operand {
        Operand::Mem(m) => Some((i, m, a.access)),
        _ => None,
    });
    let Some((i, mem, access)) = found else { return Ok(None) };
    if matches!(mem.base, Base::Slot(_) | Base::Const(_) | Base::Func(_))
        || matches!(mem.base, Base::Reg(r) if r == RSP)
    {
        return Ok(None);
    }
    let write = access != Access::Read;
    let size = mem.width.bytes();
    let reach = if name.starts_with("vgather") || name.starts_with("vpgather") {
        let (index, scale) = mem.index.ok_or_else(|| format!("`{name}` with no vector of indices"))?;
        let wide = inst
            .implicit
            .iter()
            .find_map(|a| match a.operand {
                Operand::Reg(r, w) if r == index => Some(w),
                _ => None,
            })
            .ok_or_else(|| format!("`{name}` with a vector of indices of no width"))?;
        // `vpgather` or `vgather`, then the index's size, `d` or `q`, then the data's, `d`, `ps`, `q` or `pd`.
        let rest = name.trim_start_matches("vpgather").trim_start_matches("vgather");
        let elem = if rest.starts_with('d') { 4 } else { 8 };
        let size = if rest.ends_with('d') && !rest.ends_with("pd") || rest.ends_with("ps") { 4 } else { 8 };
        let (data, mask) = match (inst.args.first(), inst.args.get(2)) {
            (Some(&Arg { operand: Operand::Reg(_, data), .. }), Some(&Arg { operand: Operand::Reg(mask, w), .. })) => {
                (data, (mask, w))
            }
            _ => return Err(format!("`{name}` with no vector of data or of mask")),
        };
        let lanes = (data.bytes() / size).min(wide.bytes() / elem);
        Reach::Gathered { index, wide, scale, mask, elem, size, lanes }
    } else if name.starts_with("vmaskmov") || name.starts_with("vpmaskmov") {
        let size = if name.ends_with("ps") || name.ends_with('d') && !name.ends_with("pd") { 4 } else { 8 };
        match inst.args.get(1) {
            Some(&Arg { operand: Operand::Reg(mask, wide), .. }) => Reach::Masked(mask, wide, size),
            _ => return Err(format!("`{name}` with no mask")),
        }
    } else if matches!(name, "bt" | "bts" | "btr" | "btc" | "lock.bts" | "lock.btr" | "lock.btc")
        && let Some(&Arg { operand: Operand::Reg(offset, _), .. }) = inst.args.get(i + 1)
        && offset.class == Class::Gpr
    {
        Reach::Bit(offset, size)
    } else {
        Reach::Bytes(size)
    };
    Ok(Some((mem, write, reach)))
}

/// The sign bit of each lane of `size` bytes of `mask`, of the width `wide`, to the mask's room, through `esi`, which
/// the check has pushed.
fn movmsk(mask: PReg, wide: Width, size: u32) -> [String; 2] {
    let of = match size {
        1 => "vpmovmskb",
        4 => "vmovmskps",
        _ => "vmovmskpd",
    };
    let at = if wide == Width::W256 { 'y' } else { 'x' };
    [format!("{of} esi, {at}mm{}", mask.hw), format!("mov dword ptr [rsp + {MASK}], esi")]
}

/// What is done for lane `i`, if its bit of the mask is set, past the label `skip`: `take` has the address kept in
/// `rdi`, takes it to the lane's and tells of it.
fn lane(out: &mut Vec<String>, i: u32, skip: u32, take: impl FnOnce(&mut Vec<String>)) {
    out.extend([format!("test dword ptr [rsp + {MASK}], {}", 1u32 << i), format!("jz {skip}f")]);
    out.push(format!("mov rdi, qword ptr [rsp + {AT}]"));
    take(out);
    out.push(format!("{skip}:"));
}
