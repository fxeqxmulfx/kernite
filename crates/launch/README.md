# kernite-launch

What a launch of a kernel that is no `unsafe fn` must hold for the kernel to be safe, and the check of it, which
kernite-cuda and kernite-cpu make before the kernel runs. A crate of kernels does not add it: it adds `kernite-macros`,
whose launchers call it.

```sh
cargo add kernite-launch
```

```rust
use kernite_launch::{Quantity, Requirement, Why, check};

fn main() {
    // `x.len() >= n`, parameter 1 of `x` and 2 of `n`: what keeps each element a kernel reaches of `x` inside it.
    const INSIDE: &[Requirement] =
        &[Requirement { sums: &[&[(1, &[Quantity::Len(1)]), (-1, &[Quantity::Param(2)])]], why: Why::Inside(1) }];
    let launch = |n| check([4, 1, 1], [256, 1, 1], 0, "saxpy", &["a", "x", "n"], &[0, 1000, n], &[0; 3], INSIDE);
    assert_eq!(launch(1000), Ok(()));
    assert_eq!(
        launch(1001).unwrap_err(),
        "`saxpy` is safe on this launch only if `x.len() >= n`, so that each element it reaches of `x` is inside it, \
         and that does not hold: `x.len()` is 1000, `n` is 1001"
    );
}
```

The language, the targets and the guarantees are in
[GUIDE.md](https://github.com/fxeqxmulfx/kernite/blob/master/GUIDE.md), and the API is in
[the docs](https://docs.rs/kernite-launch).
