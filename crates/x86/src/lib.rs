//! x86-64-v3 and ADX, as `kernite` sees it: the adapter between the entities of `kernite-core`
//! and this instruction set, x86-64 with AVX2, FMA, F16C, BMI1, BMI2, LZCNT, POPCNT, MOVBE,
//! XSAVE and ADX.
//!
//! - [`forms`] is every form of every instruction kernite writes, as the assembler takes them,
//!   and the CPU feature each needs.
//! - [`lang::Kernel`] is x86 for `kernite-lang`, the language kernels are written in where
//!   they are called: its types and views, and every instruction it calls by name, checked
//!   against the forms x86 has for it.
//! - [`X86`] is x86 for `kernite-build`, the machine its use cases compile a module's kernels
//!   and statics with: kernels Rust calls in the process, and memory Rust lays out there.
//! - [`Asm`] builds the same programs from Rust: one method per instruction, operands typed
//!   by what the instruction accepts, variables instead of registers.
//! - [`SysV`] is the [`kernite_compile::Machine`] the allocator runs against: the registers of the
//!   System V calling convention and the ones it wants back.
//! - [`intel::print`] turns an allocated kernel into Intel-syntax lines, as `naked_asm!`
//!   takes them, and a listing for people.

mod asm;
mod backend;
mod bounds;
mod check;
mod docs;
pub mod forms;
mod frame;
mod grid;
pub mod intel;
pub mod lang;
mod numbers;
mod op;
mod operand;
mod order;
mod sysv;
mod traffic;
mod widths;

use kernite_core::{Arg, Mem, Operand, VReg};

pub use asm::{Asm, Stream};
pub use backend::X86;
pub use forms::Feature;
pub use op::Op;
pub use operand::{Addr, Gpr, Hint, Slot, Src, Vector, Xmm, Ymm};
pub use sysv::SysV;

/// `n` bytes, in words: `1 byte`, `4 bytes`.
fn bytes(n: u64) -> String {
    match n {
        1 => "1 byte".into(),
        n => format!("{n} bytes"),
    }
}

/// The address `base + index * scale + disp` as the source writes it: `[xs + i * 4 + 32]`.
fn address(base: Option<&str>, index: Option<(&str, u8)>, disp: i64) -> String {
    let scaled = |(i, k): (&str, u8)| if k == 1 { i.to_string() } else { format!("{i} * {k}") };
    let mut at = base.map(ToString::to_string).into_iter().chain(index.map(scaled)).collect::<Vec<_>>().join(" + ");
    match disp {
        d if at.is_empty() => at = d.to_string(),
        0 => {}
        d if d < 0 => at += &format!(" - {}", d.unsigned_abs()),
        d => at += &format!(" + {d}"),
    }
    format!("[{at}]")
}

/// The memory and the register of `name` with `args` where it reaches a bit of memory at the offset the register holds,
/// which lies as far from the memory as 2^60 bytes, either way: one at an offset known now lies in the operand, as the
/// forms take it.
fn bit_at(name: &str, args: &[Arg<VReg>]) -> Option<(Mem<VReg>, VReg)> {
    if !matches!(name.strip_prefix("lock.").unwrap_or(name), "bt" | "btc" | "btr" | "bts") {
        return None;
    }
    match args {
        [Arg { operand: Operand::Mem(m), .. }, Arg { operand: Operand::Reg(offset, _), .. }, ..] => Some((*m, *offset)),
        _ => None,
    }
}
