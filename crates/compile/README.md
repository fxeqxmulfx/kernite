# kernite-compile

The allocator of kernite: it gives the variables of a program registers, spills to the stack the ones that do not fit,
and lays out the frame. It knows the machine only through two ports, `Machine` and `Spill`, so it runs for any
instruction set. It also follows the numbers a program works out, and proves that a grid's threads keep to their memory.
A crate of kernels does not add it: it adds `kernite-macros`. A machine runs it as `kernite_x86::X86` does, which the
example compiles a kernel with.

```sh
cargo add kernite-compile kernite-build kernite-lang kernite-x86
```

```rust
use kernite_build::one;
use kernite_compile::Frame;
use kernite_lang::parse;
use kernite_x86::X86;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Seventeen vectors alive at once, where x86-64 has sixteen vector registers.
    let src = r#"
        unsafe extern "sysv64" fn sum17(x: *mut f32) {
            let (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
            vxorps(v0, v0, v0);
            vxorps(v1, v1, v1);
            vxorps(v2, v2, v2);
            vxorps(v3, v3, v3);
            vxorps(v4, v4, v4);
            vxorps(v5, v5, v5);
            vxorps(v6, v6, v6);
            vxorps(v7, v7, v7);
            vxorps(v8, v8, v8);
            vxorps(v9, v9, v9);
            vxorps(v10, v10, v10);
            vxorps(v11, v11, v11);
            vxorps(v12, v12, v12);
            vxorps(v13, v13, v13);
            vxorps(v14, v14, v14);
            vxorps(v15, v15, v15);
            vxorps(v16, v16, v16);
            vaddps(v0, v0, v1);
            vaddps(v0, v0, v2);
            vaddps(v0, v0, v3);
            vaddps(v0, v0, v4);
            vaddps(v0, v0, v5);
            vaddps(v0, v0, v6);
            vaddps(v0, v0, v7);
            vaddps(v0, v0, v8);
            vaddps(v0, v0, v9);
            vaddps(v0, v0, v10);
            vaddps(v0, v0, v11);
            vaddps(v0, v0, v12);
            vaddps(v0, v0, v13);
            vaddps(v0, v0, v14);
            vaddps(v0, v0, v15);
            vaddps(v0, v0, v16);
            vmovups([x], v0);
        }
    "#;
    let listing = one(&parse(src)?, &X86::default(), "sum17")?.map_err(|_| "no kernel `sum17`")?.code;
    let frame: &Frame = &listing.frame;
    let spilled: Vec<_> = frame.slots.iter().filter(|slot| slot.spill).map(|slot| slot.name.as_str()).collect();
    assert_eq!(spilled, ["v15"]);
    assert_eq!((frame.size, frame.align), (32, 32));
    Ok(())
}
```

The language, the targets and the guarantees are in
[GUIDE.md](https://github.com/fxeqxmulfx/kernite/blob/master/GUIDE.md), and the API is in
[the docs](https://docs.rs/kernite-compile).
