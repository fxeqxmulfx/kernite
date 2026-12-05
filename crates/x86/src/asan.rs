//! The checks of AddressSanitizer's runtime, LLVM's compiler-rt, that kernite writes before an access where a build
//! asks for them: a call of `__asan_loadN` or `__asan_storeN` with the address and the size, which reports an access
//! of memory that is no live block's. A check keeps what the kernel holds: it pushes and pops the flags and every
//! register a call of the C ABI may change, and saves every vector around it where the kernel holds one, as the runtime
//! may change them all.

use kernite_core::{Access, Arg, Base, Class, Inst, Mem, Operand, PReg, Width};

use crate::op::Op;
use crate::sysv::{RDI, RSP};

/// The registers a call of the C ABI may change that a check keeps, in the order it pushes them.
const SAVED: [&str; 9] = ["rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"];

/// Where, past the stack pointer at a check's call, it keeps what: the vectors from 0, the stack pointer before it was
/// aligned, and, for an access made a lane at a time, the address, the mask's bits and the vector of indices.
const OLD: u32 = 512;
const AT: u32 = 520;
const MASK: u32 = 528;
const INDICES: u32 = 544;
const ROOM: u32 = 576;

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

/// The lines that check the memory that `inst` reaches through a pointer, before it, or none for one that reaches none,
/// or the stack's or the module's memory alone. `address` writes an address and `register` a register as the listing
/// does, `vectors` says whether the kernel holds a vector, and `label` gives a local label no other has.
pub(crate) fn check(
    inst: &Inst<Op, PReg>,
    address: impl Fn(&Mem<PReg>) -> Result<String, String>,
    register: impl Fn(PReg, Width) -> Result<String, String>,
    vectors: bool,
    mut label: impl FnMut() -> u32,
) -> Result<Vec<String>, String> {
    let Some((mem, write, reach)) = reached(inst)? else { return Ok(vec![]) };
    let kind = if write { "store" } else { "load" };
    let at = match reach {
        Reach::Gathered { .. } => Mem { index: None, ..mem },
        _ => mem,
    };
    let at = match (at.base, at.index) {
        (Base::None, None) => format!("[{}]", at.disp),
        _ => address(&at)?,
    };
    let mut out: Vec<String> = vec!["lea rsp, [rsp - 128]".into(), "pushfq".into()];
    out.extend(SAVED.iter().map(|r| format!("push {r}")));
    // The address is of registers that no push changes, and `rdi` and `rsi` are the call's once it is in `rdi`. A
    // bit's offset is pushed before, as the address may use `rsi`.
    if let Reach::Bit(offset, _) = reach {
        out.push(format!("push {}", register(offset, Width::W64)?));
    }
    out.push(format!("lea rdi, {at}"));
    match reach {
        Reach::Bytes(size) => out.push(format!("mov esi, {size}")),
        Reach::Bit(_, size) => {
            out.push("pop rsi".into());
            match size {
                2 => out.push("movsx rsi, si".into()),
                4 => out.push("movsxd rsi, esi".into()),
                _ => {}
            }
            // The bit is in the unit `offset / (8 * size)` of them past the address, rounded down.
            out.push(format!("sar rsi, {}", (8 * size).trailing_zeros()));
            out.push(format!("lea rdi, [rdi + rsi*{size}]"));
            out.push(format!("mov esi, {size}"));
        }
        Reach::Masked(..) | Reach::Gathered { .. } => {}
    }
    out.extend(["mov rax, rsp".into(), "and rsp, -16".into(), format!("sub rsp, {ROOM}")]);
    out.push(format!("mov qword ptr [rsp + {OLD}], rax"));
    if vectors {
        out.extend((0..16).map(|i| format!("vmovups ymmword ptr [rsp + {}], ymm{i}", 32 * i)));
    }
    match reach {
        Reach::Bytes(_) | Reach::Bit(..) => out.push(format!("call __asan_{kind}N")),
        Reach::Masked(mask, wide, size) => {
            out.push(format!("mov qword ptr [rsp + {AT}], rdi"));
            out.extend(movmsk(mask, wide, size));
            for i in 0..wide.bytes() / size {
                lane(&mut out, i, label(), kind, size, |out| out.push(format!("lea rdi, [rdi + {}]", i * size)));
            }
        }
        Reach::Gathered { index, wide, scale, mask, elem, size, lanes } => {
            out.push(format!("mov qword ptr [rsp + {AT}], rdi"));
            out.extend(movmsk(mask.0, mask.1, size));
            let at = if wide == Width::W256 { 'y' } else { 'x' };
            out.push(format!("vmovups {at}mmword ptr [rsp + {INDICES}], {at}mm{}", index.hw));
            for i in 0..lanes {
                let from = INDICES + i * elem;
                lane(&mut out, i, label(), kind, size, |out| {
                    out.push(match elem {
                        4 => format!("movsxd rsi, dword ptr [rsp + {from}]"),
                        _ => format!("mov rsi, qword ptr [rsp + {from}]"),
                    });
                    out.push(format!("lea rdi, [rdi + rsi*{scale}]"));
                });
            }
        }
    }
    if vectors {
        out.extend((0..16).map(|i| format!("vmovups ymm{i}, ymmword ptr [rsp + {}]", 32 * i)));
    }
    out.push(format!("mov rsp, qword ptr [rsp + {OLD}]"));
    out.extend(SAVED.iter().rev().map(|r| format!("pop {r}")));
    out.extend(["popfq".into(), "lea rsp, [rsp + 128]".into()]);
    Ok(out)
}

/// The memory `inst` reaches through a pointer, whether it writes it, and what of it: none for an instruction that
/// reaches no memory, `lea`, a prefetch or `clflush`, which take an address alone, or one at the stack pointer or at
/// `rip`, the stack's and the module's.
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
    if matches!(mem.base, Base::Slot(_) | Base::Const(_) | Base::Func(_) | Base::Static(_))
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

/// The check of lane `i`, of `size` bytes, if its bit of the mask is set, past the label `skip`: `address` takes the
/// address in `rdi`, where it loads the address kept, to the lane's.
fn lane(out: &mut Vec<String>, i: u32, skip: u32, kind: &str, size: u32, address: impl FnOnce(&mut Vec<String>)) {
    out.extend([format!("test dword ptr [rsp + {MASK}], {}", 1u32 << i), format!("jz {skip}f")]);
    out.push(format!("mov rdi, qword ptr [rsp + {AT}]"));
    address(out);
    out.extend([format!("mov esi, {size}"), format!("call __asan_{kind}N"), format!("{skip}:")]);
}
