//! What a kernel needs of the PTX it is written in and of the GPU it runs on.

/// What a kernel needs of the PTX it is written in and of the GPU it runs on, as `ptxas` has
/// it; a module is of [`Needs::FLOOR`] at the least.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Needs {
    /// The version of PTX, as ten times its major and its minor: 78 for 7.8. 0 for any.
    pub ptx: u32,
    /// The GPU, by its `sm_` number: 80 for Ampere's first. 0 for any.
    pub sm: u32,
    /// The GPUs of [`OWN`] that have every instruction of it that only some GPUs have, by the bits of their places
    /// there, the first the lowest: then it runs on these alone, each through its own target. `None` if it has no such
    /// instruction, and `Some(0)` if no GPU has them all.
    pub own: Option<u8>,
    /// Whether one of those is of a GPU alone, which a target with an `a` names, as `sm_120a` does, and not of its
    /// family too, as `sm_120f` names those of `sm_120` and the GPUs after it of its family.
    pub alone: bool,
}

/// The GPUs kernite writes for, by their `sm_` numbers, and the version of PTX that came with
/// each, which a module for it is of at least.
pub const GPUS: [(u32, u32); 25] = [
    (30, 30),
    (32, 40),
    (35, 31),
    (37, 41),
    (50, 40),
    (52, 41),
    (53, 42),
    (60, 50),
    (61, 50),
    (62, 50),
    (70, 60),
    (72, 61),
    (75, 63),
    (80, 70),
    (86, 71),
    (87, 74),
    (88, 90),
    (89, 78),
    (90, 78),
    (100, 86),
    (103, 88),
    (107, 94),
    (110, 90),
    (120, 87),
    (121, 88),
];

/// The GPUs that have instructions of their own, which no GPU outside their family has, by their `sm_` numbers: those
/// whose compute capability has one major are a family. With each, the version of PTX that came with its family's
/// target, `sm_120f`, and with its own, `sm_120a`. A module with such an instruction runs only on a GPU that has it,
/// through that GPU's target, which no other GPU runs; and kernite writes the instructions some GPUs have that
/// `sm_120` and `sm_121` have, and no others.
pub const OWN: [(u32, u32, u32); 6] =
    [(100, 88, 86), (103, 88, 88), (107, 94, 94), (110, 90, 90), (120, 88, 87), (121, 88, 88)];

impl Needs {
    /// What every module is written for: Kepler, `sm_30`, and PTX 3.0, which came with it. The
    /// driver starts at most 65535 blocks along x of a module written for an older GPU, Fermi's
    /// `sm_20` or `sm_21`, whatever the GPU it runs on, and 2^31 - 1 of one written for Kepler.
    pub const FLOOR: Needs = Needs { ptx: 30, sm: 30, own: None, alone: false };

    /// What both need: the newer version of PTX, and the newer GPU; and of the GPUs with instructions of their own,
    /// those that have the instructions of both.
    pub fn and(self, other: Needs) -> Needs {
        let own = match (self.own, other.own) {
            (Some(a), Some(b)) => Some(a & b),
            (a, b) => a.or(b),
        };
        Needs { ptx: self.ptx.max(other.ptx), sm: self.sm.max(other.sm), own, alone: self.alone || other.alone }
    }

    /// The versions of PTX and the targets a module of it is written for, as its `.version` and `.target` write them:
    /// `("7.8", "sm_89")`. That is one for a module of no GPU's own instructions, and for one of them, one for each GPU
    /// that has them, its own target, `sm_120f`, at the version that came with it: the driver compiles the module for
    /// the GPU it runs on, which must be one of these. None if no GPU has them all.
    pub fn targets(self) -> Vec<(String, String)> {
        let sm = self.sm.max(Needs::FLOOR.sm);
        let came = |sm: u32| GPUS.iter().find(|&&(g, _)| g == sm).map_or(0, |&(_, v)| v);
        let at = |v: u32| {
            let v = v.max(self.ptx).max(Needs::FLOOR.ptx);
            format!("{}.{}", v / 10, v % 10)
        };
        let Some(own) = self.own else { return vec![(at(came(sm)), format!("sm_{sm}"))] };
        let letter = if self.alone { 'a' } else { 'f' };
        OWN.iter()
            .enumerate()
            .filter(|&(i, &(g, ..))| own >> i & 1 == 1 && g >= sm)
            .map(|(_, &(g, family, alone))| {
                let v = came(g).max(if self.alone { alone } else { family });
                (at(v), format!("sm_{g}{letter}"))
            })
            .collect()
    }
}
