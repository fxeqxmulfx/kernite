//! The PTX of a module of GPU kernels names the line of the kernel's Rust that each instruction comes from: by `.file`,
//! each file as `file!()` names it, and before each instruction whose line or column is not that of the one before, by
//! `.loc`.

#[kernite_macros::kernels]
pub mod kernels {
    /// A helper, inlined where it is called.
    fn bump(k: u32) {
        add.u32(k, k, 1);
    }

    pub extern "ptx-func" fn halve(x: u32) -> u32 {
        let y: u32;
        shr.u32(y, x, 1);
        ret(y);
    }

    /// Memory that the module has no room for: a kernel that names it loads its address first.
    pub static BIG: global<[u8; 6442450944]>;

    pub unsafe extern "ptx-kernel" fn three(a: *const f32, out: *mut f32, b: f32, c: f32) {
        let (i, at, to): (u32, u64, u64);
        mov.u32(i, tid.x);
        mad.wide.u32(at, i, 4, a);
        mad.wide.u32(to, i, 4, out);
        let (x, y): (f32, f32);
        ld.global.f32(x, [at]);
        mul.rn.f32(x, x, b);
        add.rn.f32(y, x, c);
        st.global.f32([to], y);
    }

    pub extern "ptx-kernel" fn proven(a: *const f32, out: *mut f32, n: u32) {
        let (block, size, thread, i): (u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at, to): (u64, u64);
        mad.wide.u32(at, i, 4, a);
        mad.wide.u32(to, i, 4, out);
        let x: f32;
        ld.global.f32(x, [at]);
        st.global.f32([to], x);
    }

    pub unsafe extern "ptx-kernel" fn branches(p: *mut u32, n: u32) {
        let (i, k): (u32, u32);
        mov.u32(i, tid.x);
        mov.u32(k, 0);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        label(top);
        bump(k);
        let more: pred;
        setp.lt.u32(more, k, n);
        if more {
            bra(top);
        }
        for j in 0..2 {
            add.u32(k, k, j);
        }
        call(k, halve, (k,));
        st.global.u32([p], k);
        st.global.u8([BIG], 7);
    }
}

pub mod gpu;

/// A module of one kernel, written here, whose body goes on with `$body`, written where the macro is called.
macro_rules! framed {
    ($($body:tt)*) => {
        #[kernite_macros::kernels]
        pub mod framed {
            pub unsafe extern "ptx-kernel" fn store(p: *mut u32) {
                st.global.u32([p], 1);
                $($body)*
            }
        }
    };
}
pub(crate) use framed;

/// The file this crate's root is, as `file!()` names it.
#[cfg(test)]
const ROOT: &str = file!();

/// Each instruction of the kernel or the function of `ptx` that `name` ends the symbol of, by its first word but its
/// guard, after the file, line and column of its `.loc`, as `1:23:13 mov.u32`. A `.loc` that says what the one before
/// it does is one too many.
#[cfg(test)]
fn placed(ptx: &str, name: &str) -> Vec<String> {
    let body = ptx.split_once(&format!("{name}E(\n")).and_then(|(_, rest)| rest.split_once("{\n"));
    let body = body.and_then(|(_, rest)| rest.split_once("\n\n")).and_then(|(_, rest)| rest.split_once("}\n"));
    let (mut at, mut placed) = (String::new(), vec![]);
    for line in body.map_or("", |(body, _)| body).lines().map(str::trim) {
        if let Some(loc) = line.strip_prefix(".loc ") {
            let loc = loc.replace(' ', ":");
            assert_ne!(loc, at, "{name}: a `.loc` says what the one before it does\n{ptx}");
            at = loc;
        } else if !line.starts_with('$') && !line.starts_with("//") {
            let word = line.split(' ').find(|word| !word.starts_with('@')).unwrap_or(line);
            placed.push(format!("{at} {word}"));
        }
    }
    placed
}

/// The loads of the parameters, of the addresses of memory outside the module and the last `ret` are at the kernel's
/// name; each instruction at the word of its name that kernite's errors point at, the last; a guarded one at its own,
/// not at the `if`'s; a helper's at the helper's lines; and the instructions of a `for` at the lines of its body.
#[test]
fn each_instruction_is_at_the_line_and_column_of_what_makes_it() {
    let ptx = kernels::PTX;
    let halve = placed(ptx, "5halve");
    assert_eq!(halve, ["1:12:30 ld.param.u32", "1:14:13 shr.u32", "1:15:9 st.param.u32", "1:15:9 ret;"]);
    assert_eq!(
        placed(ptx, "5three"),
        [
            "1:21:39 ld.param.u64",
            "1:21:39 cvta.to.global.u64",
            "1:21:39 ld.param.u64",
            "1:21:39 cvta.to.global.u64",
            "1:21:39 ld.param.f32",
            "1:21:39 ld.param.f32",
            "1:23:13 mov.u32",
            "1:24:18 mad.wide.u32",
            "1:25:18 mad.wide.u32",
            "1:27:19 ld.global.f32",
            "1:28:16 mul.rn.f32",
            "1:29:16 add.rn.f32",
            "1:30:19 st.global.f32",
            "1:21:39 ret;",
        ]
    );
    assert_eq!(
        placed(ptx, "6proven"),
        [
            "1:33:32 ld.param.u64",
            "1:33:32 cvta.to.global.u64",
            "1:33:32 ld.param.u64",
            "1:33:32 cvta.to.global.u64",
            "1:33:32 ld.param.u32",
            "1:35:13 mov.u32",
            "1:36:13 mov.u32",
            "1:37:13 mov.u32",
            "1:38:16 mad.lo.u32",
            "1:40:17 setp.ge.u32",
            "1:42:13 ret;",
            "1:45:18 mad.wide.u32",
            "1:46:18 mad.wide.u32",
            "1:48:19 ld.global.f32",
            "1:49:19 st.global.f32",
            "1:33:32 ret;",
        ]
    );
    assert_eq!(
        placed(ptx, "8branches"),
        [
            "1:52:39 ld.param.u64",
            "1:52:39 cvta.to.global.u64",
            "1:52:39 ld.param.u32",
            "1:52:39 ld.const.u64",
            "1:52:39 cvta.to.global.u64",
            "1:54:13 mov.u32",
            "1:55:13 mov.u32",
            "1:57:17 setp.ge.u32",
            "1:59:13 ret;",
            "1:9:13 add.u32",
            "1:64:17 setp.lt.u32",
            "1:66:13 bra",
            "1:69:17 add.u32",
            "1:69:17 add.u32",
            "1:71:9 call",
            "1:72:19 st.global.u32",
            "1:73:19 st.global.u8",
            "1:52:39 ret;",
        ]
    );
}

#[test]
fn a_module_names_its_file_as_file_does() {
    let ptx = kernels::PTX;
    assert!(ptx.contains(&format!("\n.file 1 \"{ROOT}\"\n")), "{ptx}");
    assert_eq!(ptx.matches(".file ").count(), 1, "{ptx}");
    println!("the crate's root is {ROOT}");
}
