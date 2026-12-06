use kernite_core::{Access, Arg, Class, Imm, Operand, Register, Width};

pub(crate) fn arg<R>(operand: Operand<R>, access: Access) -> Arg<R> {
    Arg { operand, access }
}

/// A count or an addend, which a listing shows in decimal.
pub(crate) fn number<R>(value: i64) -> Arg<R> {
    arg(Operand::Imm(Imm { value, hex: false }), Access::Read)
}

/// Whether `a` is all of a ymm, whose upper half an instruction that reads or writes it may set.
pub(crate) fn ymm<R: Register>(a: &Arg<R>) -> bool {
    matches!(a.operand, Operand::Reg(r, Width::W256) if r.class() == Class::Vec)
}

/// What a constant of `len` bytes is aligned to: its size, rounded up to a power of 2, 32 at most. The size is cut to
/// 32 first: a `u32` holds no power of 2 above 2^31, and a size past 2^32 is no `u32`.
pub(crate) fn constant_align(len: usize) -> u32 {
    (len.min(32) as u32).next_power_of_two()
}

#[cfg(test)]
mod tests {
    use super::constant_align;

    #[test]
    fn a_constant_is_aligned_to_its_size_up_to_32_whatever_the_size() {
        let sizes =
            [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 4096, 1 << 31, (1 << 31) + 1, (1 << 32) + 3, usize::MAX];
        let aligns = sizes.map(constant_align);
        assert_eq!(aligns, [1, 1, 2, 4, 4, 8, 8, 16, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32]);
    }
}
