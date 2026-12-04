//! kernite-build's refusals in words: what is wrong, where it can be mended.

use kernite_lang::{Error, Span, Value};

/// What a function is that may not be cooperative, or say a directive.
pub(crate) enum Of {
    /// A function the kernels call, `extern "ptx-func"`.
    Func,
    /// A helper, a function of no ABI, inlined where it is called.
    Helper,
    /// A kernel for x86-64, `extern "sysv64"`, which the process runs.
    Native,
}

impl Of {
    /// What it is, for a message.
    fn is(&self) -> &'static str {
        match self {
            Of::Func => "a function the kernels call, which runs as the kernel that calls it is launched",
            Of::Helper => "a helper, inlined where it is called",
            Of::Native => "a kernel for x86-64, which the process runs",
        }
    }
}

/// What kernite-build refuses.
pub(crate) enum Refusal<'a> {
    /// A module of both kinds of kernel and a static: two modules.
    TwoKinds,
    /// `#[cooperative]` on function `name`, which is no kernel but `of`.
    Cooperative { name: &'a str, of: Of },
    /// A directive, `#[maxntid(..)]` and the like, named `directive`, on function `name`, which
    /// is no GPU kernel but `of`.
    Directive { directive: &'a str, name: &'a str, of: Of },
    /// A function of ABI `abi`, which kernite compiles nothing for.
    UnknownAbi { abi: &'a str },
    /// An x86 kernel on the threads of a grid that is not an `unsafe fn`.
    Grid,
    /// A GPU kernel on the blocks of a grid, which wait for each other, that is not an `unsafe fn`.
    Blocks,
    /// An x86 kernel that reads where it is in a grid, and is not an `unsafe fn`.
    Placed,
    /// An item of the module's own named `name`, as a const it takes from module `from` is.
    GivenTwice { name: &'a str, from: &'a str },
}

/// `r`, in words, at `span`.
pub(crate) fn said(r: Refusal<'_>, span: Span) -> Error {
    let message = match r {
        Refusal::TwoKinds => {
            "a static is memory of the module's kernels: the GPU's, for PTX kernels, or the process's, \
             for x86 ones; and this module has both, so it is two modules, one of each kind of kernel and \
             the statics they name"
                .to_string()
        }
        Refusal::Cooperative { name, of } => format!(
            "`#[cooperative]` goes on a kernel whose blocks or threads wait for each other, `extern \"ptx-kernel\"` \
             or `extern \"sysv64\"`; `{name}` is {}",
            of.is()
        ),
        Refusal::Directive { directive, name, of } => {
            format!("`#[{directive}(..)]` goes on a GPU kernel, `extern \"ptx-kernel\"`; `{name}` is {}", of.is())
        }
        Refusal::UnknownAbi { abi } => format!(
            "kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \"ptx-kernel\"` ones, for NVIDIA \
             GPUs, with the `extern \"ptx-func\"` functions they call; `extern \"{abi}\"` is none of these"
        ),
        Refusal::Grid => {
            "the threads of a grid run at once, and kernite cannot prove that they reach memory apart, so a \
             `#[cooperative]` kernel is an `unsafe fn`"
                .to_string()
        }
        Refusal::Blocks => {
            "the blocks of a grid run at once and wait for each other, and kernite cannot prove that they reach memory \
             apart, so a `#[cooperative]` kernel is an `unsafe fn`"
                .to_string()
        }
        Refusal::Placed => {
            "the threads of a grid run at once, and kernite cannot prove that they reach memory apart, so a kernel \
             that reads where it is, `ctaid.x` say, is an `unsafe fn`"
                .to_string()
        }
        Refusal::GivenTwice { name, from } => {
            format!("`{name}` names one of the consts the module takes from `{from}` as well")
        }
    };
    Error { span, message }
}

/// `e`, which happened in instance `name` of a function, for `args`, saying so if it has any.
pub(crate) fn within(name: &str, args: &[Value], e: kernite_lang::Error) -> kernite_lang::Error {
    match args {
        [] => e,
        _ => kernite_lang::Error { message: format!("in `{name}`: {}", e.message), ..e },
    }
}
