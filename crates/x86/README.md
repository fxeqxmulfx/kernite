# kernite-x86

x86-64-v3 and ADX for kernite: its instructions, the System V calling convention, and the printer that writes an
allocated kernel in Intel syntax. `X86` is the machine that kernite-build compiles a module's kernels for the process
with. A crate of kernels does not add it: it adds `kernite-macros`.

```sh
cargo add kernite-x86 kernite-build kernite-lang
```

```rust
use kernite_build::one;
use kernite_lang::parse;
use kernite_x86::X86;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let src = r#"
        /// The eight floats of `xs`, added.
        pub extern "sysv64" fn sum8(xs: &[f32; 8]) -> f32 {
            let (v, half): (ymm, ymm);
            vmovups(v, [xs]);
            vextractf128(half.xmm, v, 1);
            vaddps(v.xmm, v.xmm, half.xmm);
            vmovhlps(half.xmm, v.xmm, v.xmm);
            vaddps(v.xmm, v.xmm, half.xmm);
            vmovshdup(half.xmm, v.xmm);
            vaddss(v.xmm, v.xmm, half.xmm);
            ret(v.xmm);
        }
    "#;
    // The allocator gives the variables registers, and the printer writes the lines that `naked_asm!` takes.
    let listing = one(&parse(src)?, &X86::default(), "sum8")?.map_err(|_| "no kernel `sum8`")?.code;
    let want = [
        "vmovups ymm0, ymmword ptr [rdi]",
        "vextractf128 xmm1, ymm0, 1",
        "vaddps xmm0, xmm0, xmm1",
        "vmovhlps xmm1, xmm0, xmm0",
        "vaddps xmm0, xmm0, xmm1",
        "vmovshdup xmm1, xmm0",
        "vaddss xmm0, xmm0, xmm1",
        "vzeroupper",
        "ret",
    ];
    assert_eq!(listing.code().collect::<Vec<_>>(), want);
    Ok(())
}
```

The language, the targets and the guarantees are in
[GUIDE.md](https://github.com/fxeqxmulfx/kernite/blob/master/GUIDE.md), and the API is in
[the docs](https://docs.rs/kernite-x86).
