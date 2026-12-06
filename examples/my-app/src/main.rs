//! An example user of kernite: kernels written where they are called, in
//! `#[kernite_macros::kernels]`, and safe functions over them. The tests hold each kernel to a
//! scalar reference that does the same float operations in the same order, bit for bit, or the
//! tensor cores, which add in an order of their own, to products of integers, exact in any order;
//! and its listing to the one in `snapshots/`.

/// The kernels for the cpu, and the memory of the module's, `COUNTS` and `WEIGHTS`, which they keep from call to call.
/// `sum8`, `sum16`, `scale`, `saxpy`, `stride_saxpy`, `gcd` and `gcds` are safe functions: they reach no memory but the
/// arrays and slices they are given and their own frames, each element of a slice below its length by a compare of the
/// kernel's own, and `saxpy` and `stride_saxpy`, which run on a grid, each element of a slice they write by one thread
/// alone. Each other kernel reads what its pointers point at, or names the module's memory, or waits or shares with the
/// rest of its block, so it is `unsafe`; all but `histogram`, `add_pairs`, `product_by_mulx` and `product_by_mul`,
/// which take integers, need AVX, `dot` FMA as well, and `count_bytes`, `normalize`, `scale`, `scale_counted` and
/// `scale_blocks` AVX2. `add_pairs` needs ADX, which x86-64-v3 has not, and `product_by_mulx` BMI2.
#[kernite_macros::kernels]
mod kernels {
    /// The sum of the eight floats at `xs`.
    pub extern "sysv64" fn sum8(xs: &[f32; 8]) -> f32 {
        let v: ymm;
        vmovups(v, [xs]);
        ret_sum(v);
    }

    /// The sum of the sixteen floats at `xs`: `sum8` of each half, added. A call changes the registers `sum8` writes,
    /// `ymm0` and `ymm1`, and its `vzeroupper` clears the upper half of every vector register; so the first half's sum,
    /// of which the kernel reads only the lower half, waits out the second call in `xmm2`, moved there as an xmm, as
    /// the listing says, and the kernel writes no `vzeroupper` of its own. And `xs` stays in `rdi`, where it arrived,
    /// which `sum8` does not write, so neither call moves it and the kernel saves none for its own caller.
    pub extern "sysv64" fn sum16(xs: &[f32; 16]) -> f32 {
        let (low, high): (ymm, ymm);
        call(low.xmm, sum8, [xs]);
        call(high.xmm, sum8, [xs + 32]);
        vaddss(high.xmm, low.xmm, high.xmm);
        ret(high.xmm);
    }

    /// Eight floats at an address that is a multiple of 32, which `vmovaps` of a `ymm` needs: Rust keeps each of a
    /// slice so, and a kernel that takes a slice of them knows it from the type, as it knows the bytes of a float.
    #[repr(C, align(32))]
    pub struct F8(pub [f32; 8]);

    /// `s` times each float of `xs`, an `F8` at a time, each moved with `vmovaps`. An `F8` is 32 bytes, more than x86
    /// scales an index by, so `o` holds the number of the `F8`, `i`, times 8, as `lea` makes it, and the address
    /// scales it by the 4 that is left. The compare of `i` with `xs.len` keeps each address inside the slice, and the
    /// kernel is `scale_counted`, instruction for instruction, where that takes a pointer and a count.
    pub extern "sysv64" fn scale(xs: &mut [F8], s: f32) {
        let (i, o): (gpr, gpr);
        let (v, k): (ymm, ymm);
        vbroadcastss(k, s);
        zero(i);
        label(top);
        cmp(i, xs.len);
        jae(done);
        lea(o, [i * 8]);
        vmovaps(v, [xs + o * 4]);
        vmulps(v, v, k);
        vmovaps([xs + o * 4], v);
        inc(i);
        jmp(top);
        label(done);
    }

    /// `scale` of the `n` `F8`s at `xs`, written as an `unsafe fn`: a safe kernel is this, and kernite adds nothing to
    /// it. Its caller promises that `xs` is at a multiple of 32, as it promises that the `n` `F8`s are there to
    /// write.
    pub unsafe extern "sysv64" fn scale_counted(xs: *mut F8, n: usize, s: f32) {
        let (i, o): (gpr, gpr);
        let (v, k): (ymm, ymm);
        vbroadcastss(k, s);
        zero(i);
        label(top);
        cmp(i, n);
        jae(done);
        lea(o, [i * 8]);
        vmovaps(v, [xs + o * 4]);
        vmulps(v, v, k);
        vmovaps([xs + o * 4], v);
        inc(i);
        jmp(top);
        label(done);
    }

    /// The dot product of the `n` floats at `x` and the `n` at `y`, `n` a multiple of
    /// `8 UNROLL`, compiled for one accumulator, for four and for sixteen. `UNROLL`
    /// accumulators of eight lanes take turns, so that a fused multiply-add does not wait for
    /// the one before it; then they are added in order, and the lanes summed as in `sum8`.
    /// Each holds a register through the loop and the load needs one more, so sixteen take 17
    /// of the 16 there are: two spill to the stack, loaded before their multiply-adds and
    /// stored after, as the listing says. It is `unsafe`, for it takes pointers and a count: a safe
    /// kernel would take slices and reach each float at an index, `[x + i * 4]`, and this loop, which
    /// moves the two addresses on, makes `dot::<16>` up to 5% faster on a Zen 3.
    #[instances(1, 4, 16)]
    pub unsafe extern "sysv64" fn dot<const UNROLL: usize>(x: *const f32, y: *const f32, n: usize) -> f32 {
        test(n, n);
        jz(empty);
        let acc: [ymm; UNROLL];
        for k in 0..UNROLL {
            zero(acc[k]);
        }
        label(top);
        for k in 0..UNROLL {
            let xs: ymm;
            vmovups(xs, [x + 32 * k]);
            vfmadd231ps(acc[k], xs, [y + 32 * k]);
        }
        add(x, 32 * UNROLL);
        add(y, 32 * UNROLL);
        sub(n, 8 * UNROLL);
        jnz(top);

        note("the accumulators, in order");
        for k in 1..UNROLL {
            vaddps(acc[0], acc[0], acc[k]);
        }
        ret_sum(acc[0]);

        label(empty);
        let zero: ymm;
        zero(zero);
        ret(zero.xmm);
    }

    /// Adds to `counts[b]` how many of the `n` bytes at `bytes` are `b`, for each of the 256
    /// values, wrapping past `u32::MAX`. `TABLES` tables of 256 counts in the kernel's stack
    /// memory take turns, a byte each, so that a run of one value does not wait on its own last
    /// count; the bytes past a whole turn go to the first. Stack memory holds whatever was
    /// there, so the tables are cleared first, and added to `counts` last. Compiled for 4
    /// tables, 4 KB, and for 16, whose 16 KB the prologue touches a page at a time in a loop.
    #[instances(4, 16)]
    pub unsafe extern "sysv64" fn count_bytes<const TABLES: usize>(bytes: *const u8, n: usize, counts: *mut u32) {
        let tables: local<[u32; 256 * TABLES], 32>;
        note("the tables cleared");
        let z: ymm;
        zero(z);
        let i: gpr;
        zero(i);
        label(clear);
        for k in 0..4 {
            vmovaps([tables + i + 32 * k], z);
        }
        add(i, 128);
        cmp(i, 1024 * TABLES);
        jnz(clear);

        note("a byte to each table in turn");
        cmp(n, TABLES);
        jb(tail);
        label(turn);
        for k in 0..TABLES {
            let b: gpr;
            movzx(b.r32, byte[bytes + k]);
            let count: gpr;
            mov(count.r32, [tables + b * 4 + 1024 * k]);
            inc(count);
            mov([tables + b * 4 + 1024 * k], count.r32);
        }
        add(bytes, TABLES);
        sub(n, TABLES);
        cmp(n, TABLES);
        jae(turn);

        label(tail);
        test(n, n);
        jz(fold);
        label(rest);
        let b: gpr;
        movzx(b.r32, byte[bytes]);
        let count: gpr;
        mov(count.r32, [tables + b * 4]);
        inc(count);
        mov([tables + b * 4], count.r32);
        inc(bytes);
        dec(n);
        jnz(rest);

        label(fold);
        note("the tables added to the counts");
        zero(i);
        label(sum);
        let s: ymm;
        vmovdqa(s, [tables + i]);
        for k in 1..TABLES {
            vpaddd(s, s, [tables + i + 1024 * k]);
        }
        vpaddd(s, s, [counts + i]);
        vmovdqu([counts + i], s);
        add(i, 32);
        cmp(i, 1024);
        jnz(sum);
    }

    /// `x[i] /= s` for each `i < n`, `s` the sum of `x`, in one launch of a grid of one block,
    /// `Grid::new(1, threads)`, bit for bit as `pascal::normalize` computes it on a GPU. The floats
    /// are in chunks of 1024, as the GPU's are in blocks of 256 threads of four, and the threads
    /// take the chunks in turn, each its `tid.x`th and every `ntid.x`th after. A chunk's sum is its
    /// block's: a lane of 32 vectors for each GPU thread, whose four floats, 256 apart, are
    /// added in order; then the vectors in the block's tree, the upper half added to the lower
    /// down to one, whose lanes are added as `sum8` adds them, which is the tree's order too.
    /// The last chunk, if it is partial, is summed in the kernel's stack memory, with zeros
    /// after its floats. The sums go to `sums`, a float a chunk; the threads wait for each other
    /// at `bar.sync(0)`; then each adds the sums in order, and divides its floats by that,
    /// rounded once.
    pub unsafe extern "sysv64" fn normalize(x: *mut f32, sums: *mut f32, n: usize) {
        let tail: local<[f32; 1024], 32>;
        let (whole, rest, c, p, i): (gpr, gpr, gpr, gpr, gpr);
        mov(whole, n);
        shr(whole, 10);
        mov(rest, n);
        and(rest, 1023);

        note("each of the thread's chunks summed");
        mov(c, tid.x);
        label(chunk);
        mov(p, c);
        shl(p, 12);
        add(p, x);
        cmp(c, whole);
        jb(sum);
        jnz(summed);
        test(rest, rest);
        jz(summed);

        note("the last chunk, partial, copied to the stack, zeros after it");
        let f: ymm;
        zero(f);
        zero(i);
        label(clear);
        for k in 0..4 {
            vmovaps([tail + i + 32 * k], f);
        }
        add(i, 128);
        cmp(i, 4096);
        jnz(clear);
        zero(i);
        label(copy);
        vmovss(f.xmm, [p + i * 4]);
        vmovss([tail + i * 4], f.xmm);
        inc(i);
        cmp(i, rest);
        jnz(copy);
        lea(p, [tail]);

        label(sum);
        note("a GPU thread's four floats to a lane, then the tree's first two halvings");
        let tree: [ymm; 8];
        for j in 0..8 {
            let v: [ymm; 4];
            for q in 0..4 {
                vmovups(v[q], [p + 32 * (j + 8 * q)]);
                for k in 1..4 {
                    vaddps(v[q], v[q], [p + 1024 * k + 32 * (j + 8 * q)]);
                }
            }
            vaddps(v[0], v[0], v[2]);
            vaddps(v[1], v[1], v[3]);
            vaddps(tree[j], v[0], v[1]);
        }
        note("the rest of the tree");
        for half in [4, 2, 1] {
            for j in 0..half {
                vaddps(tree[j], tree[j], tree[j + half]);
            }
        }
        let s: ymm;
        add_lanes(s, tree[0]);
        vmovss([sums + c * 4], s.xmm);
        add(c, ntid.x);
        jmp(chunk);

        label(summed);
        bar.sync(0);

        note("the chunks' sums, in order");
        let all: gpr;
        lea(all, [n + 1023]);
        shr(all, 10);
        zero(s);
        zero(c);
        label(next);
        cmp(c, all);
        jz(divide);
        vaddss(s.xmm, s.xmm, [sums + c * 4]);
        inc(c);
        jmp(next);

        label(divide);
        note("the thread's floats over the sum");
        let d: ymm;
        vbroadcastss(d, s.xmm);
        mov(c, tid.x);
        label(over);
        mov(p, c);
        shl(p, 12);
        add(p, x);
        cmp(c, whole);
        jae(part);
        zero(i);
        label(each);
        for k in 0..4 {
            let v: ymm;
            vmovups(v, [p + i + 32 * k]);
            vdivps(v, v, d);
            vmovups([p + i + 32 * k], v);
        }
        add(i, 128);
        cmp(i, 4096);
        jnz(each);
        add(c, ntid.x);
        jmp(over);

        label(part);
        jnz(done);
        test(rest, rest);
        jz(done);
        zero(i);
        label(one);
        vmovss(f.xmm, [p + i * 4]);
        vdivss(f.xmm, f.xmm, s.xmm);
        vmovss([p + i * 4], f.xmm);
        inc(i);
        cmp(i, rest);
        jnz(one);
        label(done);
    }

    /// `steps` steps of heat spreading along the `n` floats of `x`, in one launch of a grid of one
    /// block, `Grid::new(1, threads)`, bit for bit as `pascal::diffuse` computes them on a GPU: in
    /// each, each float becomes `x[i] + (x[i - 1] - x[i]) / 4 + (x[i + 1] - x[i]) / 4` of the
    /// floats before, each operation rounded once, an end's missing neighbour as warm as the end.
    /// The threads take chunks of 1024 floats in turn, as in `normalize`, eight floats at once
    /// where their neighbours are all there, else one. A step reads `x` and writes `y`, the next
    /// the other way, and the threads wait for each other at `bar.sync(0)` between them; after an
    /// odd number, each thread copies its chunks back to `x`.
    /// `y` is as long as `x`.
    pub unsafe extern "sysv64" fn diffuse(x: *mut f32, y: *mut f32, n: usize, steps: usize) {
        let (from, to, c, i, end, j): (gpr, gpr, gpr, gpr, gpr, gpr);
        mov(from, x);
        mov(to, y);
        let quarter: ymm;
        vbroadcastss(quarter, [0.25]);
        test(steps, steps);
        jz(done);

        label(step);
        mov(c, tid.x);
        label(chunk);
        mov(i, c);
        shl(i, 10);
        cmp(i, n);
        jae(stepped);
        lea(end, [i + 1024]);
        cmp(end, n);
        jbe(each);
        mov(end, n);
        label(each);
        cmp(i, end);
        jz(chunked);
        note("eight floats at once, if their neighbours are all there");
        test(i, i);
        jz(one);
        lea(j, [i + 9]);
        cmp(j, n);
        ja(one);
        lea(j, [i + 8]);
        cmp(j, end);
        ja(one);
        let (v, l, r): (ymm, ymm, ymm);
        vmovups(v, [from + i * 4]);
        vmovups(l, [from + i * 4 - 4]);
        vmovups(r, [from + i * 4 + 4]);
        vsubps(l, l, v);
        vmulps(l, l, quarter);
        vsubps(r, r, v);
        vmulps(r, r, quarter);
        vaddps(v, v, l);
        vaddps(v, v, r);
        vmovups([to + i * 4], v);
        add(i, 8);
        jmp(each);

        label(one);
        note("one float, an end's missing neighbour the end itself");
        vmovss(v.xmm, [from + i * 4]);
        vmovaps(l.xmm, v.xmm);
        vmovaps(r.xmm, v.xmm);
        test(i, i);
        jz(left);
        vmovss(l.xmm, [from + i * 4 - 4]);
        label(left);
        lea(j, [i + 1]);
        cmp(j, n);
        jz(right);
        vmovss(r.xmm, [from + i * 4 + 4]);
        label(right);
        vsubss(l.xmm, l.xmm, v.xmm);
        vmulss(l.xmm, l.xmm, quarter.xmm);
        vsubss(r.xmm, r.xmm, v.xmm);
        vmulss(r.xmm, r.xmm, quarter.xmm);
        vaddss(v.xmm, v.xmm, l.xmm);
        vaddss(v.xmm, v.xmm, r.xmm);
        vmovss([to + i * 4], v.xmm);
        inc(i);
        jmp(each);

        label(chunked);
        add(c, ntid.x);
        jmp(chunk);

        label(stepped);
        bar.sync(0);
        mov(j, from);
        mov(from, to);
        mov(to, j);
        dec(steps);
        jnz(step);

        note("after an odd number of steps, the thread's chunks back to `x`");
        cmp(from, x);
        jz(done);
        mov(c, tid.x);
        label(back);
        mov(i, c);
        shl(i, 10);
        cmp(i, n);
        jae(done);
        lea(end, [i + 1024]);
        cmp(end, n);
        jbe(copy);
        mov(end, n);
        label(copy);
        vmovss(v.xmm, [from + i * 4]);
        vmovss([x + i * 4], v.xmm);
        inc(i);
        cmp(i, end);
        jnz(copy);
        add(c, ntid.x);
        jmp(back);
        label(done);
    }

    /// `x[i] *= s` for each `i < n`, each product rounded once, in blocks of 1024 floats, as a GPU kernel runs them:
    /// block `ctaid.x` takes the floats from `1024 * ctaid.x` to the end of its chunk, or of `x`, eight at a time, then
    /// each of the rest. It names `ctaid.x`, so it runs on a grid, whose launch takes how many blocks,
    /// `n.div_ceil(1024)` for all of the floats, of one thread each: two threads of a block would each scale its
    /// floats. No block waits for another, or reads or writes what another does, so the blocks run in any order.
    pub unsafe extern "sysv64" fn scale_blocks(x: *mut f32, n: usize, s: f32) {
        let (i, end, next): (gpr, gpr, gpr);
        let (w, v): (ymm, ymm);
        vbroadcastss(w, s);
        note("the block's floats, from the first of its chunk to its last, or the last of x");
        mov(i, ctaid.x);
        shl(i, 10);
        lea(end, [i + 1024]);
        cmp(end, n);
        cmova(end, n);

        label(eight);
        lea(next, [i + 8]);
        cmp(next, end);
        ja(rest);
        vmulps(v, w, [x + i * 4]);
        vmovups([x + i * 4], v);
        mov(i, next);
        jmp(eight);

        label(rest);
        cmp(i, end);
        jae(done);
        vmulss(v.xmm, w.xmm, [x + i * 4]);
        vmovss([x + i * 4], v.xmm);
        inc(i);
        jmp(rest);
        label(done);
    }

    /// `y[i] = a * x[i] + y[i]`, the product and the sum each rounded once, for the one `i` of each thread of a grid,
    /// `ctaid.x * ntid.x + tid.x`, below `y.len`, as a GPU's saxpy has it. It is safe: each thread reaches only its own
    /// element, which the compare keeps inside `y`, and the launcher checks that `x` is no shorter than `y`. A grid of
    /// `y.len().div_ceil(threads)` blocks of `threads` threads takes every element.
    pub extern "sysv64" fn saxpy(x: &[f32], y: &mut [f32], a: f32) {
        let i: gpr;
        let v: xmm;
        mov(i, ctaid.x);
        imul(i, ntid.x);
        add(i, tid.x);
        cmp(i, y.len);
        jae(done);
        vmulss(v, a, [x + i * 4]);
        vaddss(v, v, [y + i * 4]);
        vmovss([y + i * 4], v);
        label(done);
    }

    /// `y[i] += x[i]` over matrices of `cols` columns, row after row, by the thread of a grid whose row is
    /// `ctaid.y * ntid.y + tid.y` and column `ctaid.x * ntid.x + tid.x`; a thread past the last column or element does
    /// nothing. It is safe: the compare of the column keeps each thread's element its own, and the launcher checks that
    /// `x` is no shorter than `y`.
    pub extern "sysv64" fn add_matrix(x: &[f32], y: &mut [f32], cols: usize) {
        let (i, col): (gpr, gpr);
        let v: xmm;
        mov(col, ctaid.x);
        imul(col, ntid.x);
        add(col, tid.x);
        cmp(col, cols);
        jae(done);
        mov(i, ctaid.y);
        imul(i, ntid.y);
        add(i, tid.y);
        imul(i, cols);
        add(i, col);
        cmp(i, y.len);
        jae(done);
        vmovss(v, [y + i * 4]);
        vaddss(v, v, [x + i * 4]);
        vmovss([y + i * 4], v);
        label(done);
    }

    /// `y[i] *= a` over a volume of planes of `rows` rows of `cols` columns, one after another, by the thread of a grid
    /// whose column is along x, row along y and plane along z. It is safe: the compares of the column and the row keep
    /// each thread's element its own.
    pub extern "sysv64" fn scale_volume(y: &mut [f32], rows: usize, cols: usize, a: f32) {
        let (i, row, col): (gpr, gpr, gpr);
        let v: xmm;
        mov(col, ctaid.x);
        imul(col, ntid.x);
        add(col, tid.x);
        cmp(col, cols);
        jae(done);
        mov(row, ctaid.y);
        imul(row, ntid.y);
        add(row, tid.y);
        cmp(row, rows);
        jae(done);
        mov(i, ctaid.z);
        imul(i, ntid.z);
        add(i, tid.z);
        imul(i, rows);
        add(i, row);
        imul(i, cols);
        add(i, col);
        cmp(i, y.len);
        jae(done);
        vmulss(v, a, [y + i * 4]);
        vmovss([y + i * 4], v);
        label(done);
    }

    /// `saxpy` for each `i` below `y.len`, by however many threads the grid has: each takes every one of the grid's
    /// threads'th from its own, a grid-stride loop. It is safe: each round moves a thread's element by whole grids, so
    /// no thread reaches another's.
    pub extern "sysv64" fn stride_saxpy(x: &[f32], y: &mut [f32], a: f32) {
        let (i, step): (gpr, gpr);
        let v: xmm;
        mov(i, ctaid.x);
        imul(i, ntid.x);
        add(i, tid.x);
        mov(step, nctaid.x);
        imul(step, ntid.x);
        label(top);
        cmp(i, y.len);
        jae(done);
        vmulss(v, a, [x + i * 4]);
        vaddss(v, v, [y + i * 4]);
        vmovss([y + i * 4], v);
        add(i, step);
        jmp(top);
        label(done);
    }

    /// For each block of 1024 floats of `x`, `n` of them, the sum of its floats in `sums[b]`, `b` its block's place:
    /// the block's threads each add every `ntid.x`th of its floats from their own, into `parts[b * ntid.x + tid.x]`,
    /// wait for each other at `bar.sync(0)`, and thread 0 adds the parts in order. A grid of `n.div_ceil(1024)`
    /// blocks; `parts` has a float for each thread of each, and `sums` a float a block.
    pub unsafe extern "sysv64" fn sum_blocks(x: *const f32, parts: *mut f32, sums: *mut f32, n: usize) {
        let (b, i, end, part): (gpr, gpr, gpr, gpr);
        let s: xmm;
        mov(b, ctaid.x);
        mov(i, b);
        shl(i, 10);
        lea(end, [i + 1024]);
        cmp(end, n);
        cmova(end, n);
        add(i, tid.x);
        zero(s);
        label(each);
        cmp(i, end);
        jae(added);
        vaddss(s, s, [x + i * 4]);
        add(i, ntid.x);
        jmp(each);
        label(added);
        mov(part, b);
        imul(part, ntid.x);
        add(part, tid.x);
        vmovss([parts + part * 4], s);
        bar.sync(0);
        cmp(tid.x, 0);
        jnz(done);
        zero(s);
        zero(i);
        label(sum);
        vaddss(s, s, [parts + part * 4]);
        inc(part);
        inc(i);
        cmp(i, ntid.x);
        jb(sum);
        vmovss([sums + b * 4], s);
        label(done);
    }

    /// `sums[b]`, the sum of the `N` floats of `x` from `N b`, as `gpu::block_sums` adds them on a GPU: in a tree in
    /// the block's shared memory, half as many additions each level, which the block's threads take in turn, waiting
    /// for each other between levels. `N` is a power of two.
    #[instances(256, 1024)]
    pub unsafe extern "sysv64" fn block_sums<const N: usize>(x: *const f32, sums: *mut f32) {
        let tile: shared<[f32; N], 64>;
        let (from, i, at, half): (gpr, gpr, gpr, gpr);
        let v: xmm;
        imul(from, ctaid.x, N);
        mov(i, tid.x);
        label(load);
        cmp(i, N);
        jae(loaded);
        lea(at, [from + i]);
        vmovss(v, [x + at * 4]);
        vmovss([tile + i * 4], v);
        add(i, ntid.x);
        jmp(load);
        label(loaded);
        mov(half, N / 2);
        label(level);
        bar.sync(0);
        mov(i, tid.x);
        label(each);
        cmp(i, half);
        jae(halved);
        lea(at, [i + half]);
        vmovss(v, [tile + i * 4]);
        vaddss(v, v, [tile + at * 4]);
        vmovss([tile + i * 4], v);
        add(i, ntid.x);
        jmp(each);
        label(halved);
        shr(half, 1);
        jnz(level);
        note("the last level is thread 0's, which has the sum");
        cmp(tid.x, 0);
        jnz(done);
        mov(i, ctaid.x);
        vmovss(v, [tile]);
        vmovss([sums + i * 4], v);
        label(done);
    }

    /// Each block's run of floats of `x`, a thread each, reversed in place through the shared memory the launch gives,
    /// 4 bytes a thread, as `gpu::reverse_runs` does on a GPU.
    pub unsafe extern "sysv64" fn reverse_runs(x: *mut f32) {
        let run: shared<[f32]>;
        let (i, j, t): (gpr, gpr, gpr);
        let v: xmm;
        mov(i, ctaid.x);
        imul(i, ntid.x);
        add(i, tid.x);
        mov(t, tid.x);
        vmovss(v, [x + i * 4]);
        vmovss([run + t * 4], v);
        bar.sync(0);
        mov(j, ntid.x);
        sub(j, t);
        dec(j);
        vmovss(v, [run + j * 4]);
        vmovss([x + i * 4], v);
    }

    /// Counts the thread in at the barrier at `b`, of `2^LOG` threads: a line of how many have come since the launch
    /// began, and a line of how many times they were enough, which the last of them to come ends. `t` is the round it
    /// came in.
    fn arrive<const LOG: u32>(b: gpr, t: gpr) {
        mov(t, 1);
        lock.xadd([b], t);
        let next: gpr;
        lea(next, [t + 1]);
        shr(t, LOG);
        test(next, (1 << LOG) - 1);
        jnz(going);
        lock.add(qword[b + 64], 1);
        label(going);
    }

    /// Waits until the barrier at `b` of [`arrive`] has ended round `t`.
    fn wait_for(b: gpr, t: gpr) {
        label(wait);
        cmp([b + 64], t);
        ja(done);
        pause();
        jmp(wait);
        label(done);
    }

    /// Comes to the barrier at `b`, of `2^LOG` threads, with the predicate `p`, 0 or 1, waits for the rest of its
    /// round, and gives in `d` how many of them said 1. The word at `b` holds how many have come in its lower half and
    /// what they said in its upper half: the last of them to come stores the sum beside the rounds, zeroes the word
    /// for the next round, which no thread comes to before the round has ended, and ends the round, so that the word
    /// never holds more than the threads of one round, however many rounds there are.
    fn popc<const LOG: u32>(b: gpr, p: gpr, d: gpr) {
        let (t, next): (gpr, gpr);
        mov(d, [b + 64]);
        mov(t, p);
        shl(t, 32);
        inc(t);
        mov(next, t);
        lock.xadd([b], t);
        add(next, t);
        test(next.r32, (1 << LOG) - 1);
        jnz(wait);
        shr(next, 32);
        mov([b + 72], next);
        mov(qword[b], 0);
        inc(d);
        mov([b + 64], d);
        mov(d, next);
        jmp(done);
        label(wait);
        pause();
        cmp([b + 64], d);
        jz(wait);
        mov(d, [b + 72]);
        label(done);
    }

    /// `rounds` times, a block of `2^LOG` threads goes through barriers it makes of shared memory, as GUIDE.md shows:
    /// each thread writes its round and its index in its word, comes to a barrier of a count and waits at it, and
    /// counts in `wrong` a word of the others' that is not what its thread wrote; comes to that barrier again, works,
    /// and then waits; and says whether bit 2 of `(tid.x + 1) * (round + 1)` is set to a `popc`. The sum of the counts
    /// it is given, each times its round and one, goes to `out[ctaid.x * ntid.x + tid.x]`.
    #[instances(1, 2, 3)]
    pub unsafe extern "sysv64" fn own_barriers<const LOG: u32>(out: *mut u64, wrong: *mut u64, rounds: usize) {
        let words: shared<[u64; 16]>;
        let bars: shared<[u64; 32], 64>;
        let (round, first, j, at, w, b, t, p, d, sum): (gpr, gpr, gpr, gpr, gpr, gpr, gpr, gpr, gpr, gpr);
        note("two barriers: the one of arrive's at bars, from 0, popc's two lines past it, its count 16 short of 2^32");
        cmp(tid.x, 0);
        jnz(zeroed);
        for line in [0, 64, 72, 192, 200] {
            mov(qword[bars + line], 0);
        }
        mov(t, 4294967280);
        mov([bars + 128], t);
        label(zeroed);
        bar.sync(0);
        zero(sum);
        zero(round);
        cmp(round, rounds);
        jae(done);
        label(next);
        note("the words of this round's parity, so that no thread writes one that another has still to read");
        mov(first, round);
        and(first, 1);
        shl(first, 3);
        mov(at, first);
        add(at, tid.x);
        mov(w, round);
        add(w, tid.x);
        mov([words + at * 8], w);
        lea(b, [bars]);
        arrive::<LOG>(b, t);
        wait_for(b, t);
        zero(j);
        label(check);
        mov(w, round);
        add(w, j);
        lea(at, [first + j]);
        cmp([words + at * 8], w);
        jz(right);
        lock.inc(qword[wrong]);
        label(right);
        inc(j);
        cmp(j, ntid.x);
        jb(check);
        arrive::<LOG>(b, t);
        mov(p, tid.x);
        inc(p);
        mov(w, round);
        inc(w);
        imul(p, w);
        shr(p, 2);
        and(p, 1);
        wait_for(b, t);
        lea(b, [bars + 128]);
        popc::<LOG>(b, p, d);
        imul(d, w);
        add(sum, d);
        inc(round);
        cmp(round, rounds);
        jb(next);
        label(done);
        note("popc's count of arrivals is 0 again after each round, so it was short of 2^32 in the first alone");
        cmp(qword[bars + 128], 0);
        jz(clean);
        lock.inc(qword[wrong]);
        label(clean);
        mov(at, ctaid.x);
        imul(at, ntid.x);
        add(at, tid.x);
        mov([out + at * 8], sum);
    }

    /// `g[i]`, the greatest common divisor of `a[i]` and `b[i]`, for each `i` below the shortest of the three lengths,
    /// by `gcd`. What lives across the calls, the addresses, `n` and `i`, is in registers `gcd` does not write, so the
    /// kernel saves none for its own caller.
    pub extern "sysv64" fn gcds(a: &[u32], b: &[u32], g: &mut [u32]) {
        let (n, i): (gpr, gpr);
        mov(n, a.len);
        cmp(n, b.len);
        cmova(n, b.len);
        cmp(n, g.len);
        cmova(n, g.len);
        test(n, n);
        jz(done);
        zero(i);
        label(next);
        let (x, y, d): (gpr, gpr, gpr);
        mov(x.r32, [a + i * 4]);
        mov(y.r32, [b + i * 4]);
        call(d, gcd, (x, y));
        mov([g + i * 4], d.r32);
        inc(i);
        cmp(i, n);
        jnz(next);
        label(done);
    }

    /// The greatest common divisor of `a` and `b` by Stein's algorithm, which halves and
    /// subtracts where Euclid's divides, a call of itself a step. A step takes a bit off one of
    /// them at least, so the calls go no deeper than the two have bits, 128.
    pub extern "sysv64" fn gcd(a: u64, b: u64) -> u64 {
        let (t, g): (gpr, gpr);
        note("`a` the larger");
        cmp(a, b);
        jae(ordered);
        mov(t, a);
        mov(a, b);
        mov(b, t);
        label(ordered);
        test(b, b);
        jnz(step);
        ret(a);

        label(step);
        test(a, 1);
        jnz(a_odd);
        test(b, 1);
        jnz(halve_a);
        note("both even: twice the gcd of their halves");
        shr(a, 1);
        shr(b, 1);
        call(g, gcd, (a, b));
        add(g, g);
        ret(g);

        label(a_odd);
        test(b, 1);
        jz(halve_b);
        note("both odd: their difference, which is even, for `a`");
        sub(a, b);
        label(halve_a);
        note("`a` even and `b` odd: `a` halved");
        shr(a, 1);
        call(g, gcd, (a, b));
        ret(g);

        label(halve_b);
        note("`b` even and `a` odd: `b` halved");
        shr(b, 1);
        call(g, gcd, (a, b));
        ret(g);
    }

    /// How many of the integers `histogram` has seen fall in each of 16 bins, by their top four
    /// bits: memory of the module's, in the process's, kept from one call to the next.
    pub static COUNTS: global<[u32; 16]>;

    /// What `weigh` multiplies each float by, by its place in a run of four: constant memory,
    /// which the kernel only reads, and the host writes.
    pub static WEIGHTS: constant<[f32; 4]> = [1.0, 0.5, 0.25, 2.0];

    /// Adds each of the `n` integers at `x` to its bin of `COUNTS`, the one its top four bits
    /// say, wrapping past `u32::MAX`, as `histogram` does on the GPU.
    pub unsafe extern "sysv64" fn histogram(x: *const u32, n: usize) {
        test(n, n);
        jz(done);
        let (bins, bin, count): (gpr, gpr, gpr);
        note("the bins' address, for an index");
        lea(bins, [COUNTS]);
        label(next);
        mov(bin.r32, [x]);
        shr(bin, 28);
        mov(count.r32, [bins + bin * 4]);
        inc(count);
        mov([bins + bin * 4], count.r32);
        add(x, 4);
        dec(n);
        jnz(next);
        label(done);
    }

    /// `x[i] *= WEIGHTS[i % 4]` for each `i < n`, rounded once, as `weigh` does on the GPU:
    /// eight floats at a time, by the four weights twice; then four, by them once; then each of
    /// the rest by its own.
    pub unsafe extern "sysv64" fn weigh(x: *mut f32, n: usize) {
        let (w, v): (ymm, ymm);
        vbroadcastf128(w, [WEIGHTS]);
        cmp(n, 8);
        jb(four);
        label(eight);
        vmulps(v, w, [x]);
        vmovups([x], v);
        add(x, 32);
        sub(n, 8);
        cmp(n, 8);
        jae(eight);

        label(four);
        cmp(n, 4);
        jb(rest);
        vmulps(v.xmm, w.xmm, [x]);
        vmovups([x], v.xmm);
        add(x, 16);
        sub(n, 4);

        label(rest);
        test(n, n);
        jz(done);
        let (weights, i): (gpr, gpr);
        note("the weights' address, for an index");
        lea(weights, [WEIGHTS]);
        zero(i);
        label(one);
        vmovss(v.xmm, [x + i * 4]);
        vmulss(v.xmm, v.xmm, [weights + i * 4]);
        vmovss([x + i * 4], v.xmm);
        inc(i);
        cmp(i, n);
        jnz(one);
        label(done);
    }

    /// `a + b` and `c + d`, each of two numbers of 256 bits, four words each, the least first: two carry chains at
    /// once, one by `adcx`, which reads and writes the carry flag alone, and the other by `adox`, which reads and
    /// writes the overflow flag alone. `sums` takes `a + b` in its first five words, the carry out in the fifth, and
    /// `c + d` in the five after. It is `unsafe`, for it takes pointers, and it needs the CPU feature `adx`.
    pub unsafe extern "sysv64" fn add_pairs(
        a: *const u64,
        b: *const u64,
        c: *const u64,
        d: *const u64,
        sums: *mut u64,
    ) {
        let (x, y, carry, overflow): (gpr, gpr, gpr, gpr);
        note("each carry out 0, and neither flag set, as `xor` leaves them");
        zero(carry);
        zero(overflow);
        for i in 0..4 {
            mov(x, [a + 8 * i]);
            adcx(x, [b + 8 * i]);
            mov([sums + 8 * i], x);
            mov(y, [c + 8 * i]);
            adox(y, [d + 8 * i]);
            mov([sums + 8 * i + 40], y);
        }
        note("0 and 0 and the flag are the carry out");
        adcx(carry, carry);
        adox(overflow, overflow);
        mov([sums + 32], carry);
        mov([sums + 72], overflow);
    }

    /// The product of the two numbers of 256 bits at `x`, `a` and then `b`, four words each, the least first, as eight
    /// words at `out`: a row of `a` times each word of `b` by `mulx`, which multiplies by `rdx` and changes no flag, so
    /// that a chain of `adc` adds the highs of a row to the lows after them, and another the row to the sum of the rows
    /// before. It is `unsafe`, for it takes pointers, and it needs the CPU feature `bmi2`.
    pub unsafe extern "sysv64" fn product_by_mulx(x: *const [u64; 8], out: *mut [u64; 8]) {
        let r: [gpr; 8];
        let low: [gpr; 4];
        let high: [gpr; 3];
        let word: gpr;
        mov(word, [x + 32]);
        mulx(r[1], r[0], [x], word);
        mulx(r[2], low[0], [x + 8], word);
        add(r[1], low[0]);
        mulx(r[3], low[1], [x + 16], word);
        adc(r[2], low[1]);
        mulx(r[4], low[2], [x + 24], word);
        adc(r[3], low[2]);
        adc(r[4], 0);
        mov([out], r[0]);
        for i in 1..4 {
            mov(word, [x + 32 + 8 * i]);
            mulx(high[0], low[0], [x], word);
            mulx(high[1], low[1], [x + 8], word);
            add(low[1], high[0]);
            mulx(high[2], low[2], [x + 16], word);
            adc(low[2], high[1]);
            mulx(r[i + 4], low[3], [x + 24], word);
            adc(low[3], high[2]);
            adc(r[i + 4], 0);
            add(r[i], low[0]);
            adc(r[i + 1], low[1]);
            adc(r[i + 2], low[2]);
            adc(r[i + 3], low[3]);
            adc(r[i + 4], 0);
            mov([out + 8 * i], r[i]);
        }
        for i in 4..8 {
            mov([out + 8 * i], r[i]);
        }
    }

    /// `product_by_mulx` by `mul`, which multiplies `rax` into `rdx:rax` and changes the flags, so that each product of
    /// two words is added in a chain of its own. It needs no CPU feature.
    pub unsafe extern "sysv64" fn product_by_mul(x: *const [u64; 8], out: *mut [u64; 8]) {
        let r: [gpr; 8];
        let high: [gpr; 4];
        let (word, low): (gpr, gpr);
        mov(word, [x + 32]);
        mov(r[0], [x]);
        mul(word, r[1], r[0]);
        for j in 1..4 {
            mov(low, [x + 8 * j]);
            mul(word, r[j + 1], low);
            add(r[j], low);
            adc(r[j + 1], 0);
        }
        mov([out], r[0]);
        for i in 1..4 {
            mov(word, [x + 32 + 8 * i]);
            mov(low, [x]);
            mul(word, high[0], low);
            add(r[i], low);
            adc(high[0], 0);
            for j in 1..3 {
                mov(low, [x + 8 * j]);
                mul(word, high[j], low);
                add(low, high[j - 1]);
                adc(high[j], 0);
                add(r[i + j], low);
                adc(high[j], 0);
            }
            mov(low, [x + 24]);
            mul(word, r[i + 4], low);
            add(low, high[2]);
            adc(r[i + 4], 0);
            add(r[i + 3], low);
            adc(r[i + 4], 0);
            mov([out + 8 * i], r[i]);
        }
        for i in 4..8 {
            mov([out + 8 * i], r[i]);
        }
    }

    /// Returns the sum of `v`'s lanes, as `add_lanes` adds them.
    fn ret_sum(v: ymm) {
        let sum: ymm;
        add_lanes(sum, v);
        ret(sum.xmm);
    }

    /// The sum of `v`'s lanes, in `sum`'s first: the high half added to the low, then the high
    /// pair of that to the low pair, then the second float to the first.
    fn add_lanes(sum: ymm, v: ymm) {
        note("the lanes");
        let high: ymm;
        vextractf128(high.xmm, v, 1);
        vaddps(sum.xmm, v.xmm, high.xmm);
        let pair: ymm;
        vmovhlps(pair.xmm, sum.xmm, sum.xmm);
        vaddps(sum.xmm, sum.xmm, pair.xmm);
        vmovshdup(pair.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, pair.xmm);
    }
}

// The GPU's modules, each in a file of its own, which `include!` takes in here: so each keeps its path, `my_app::gpu`
// say, which its kernels' names have, and its PTX names the lines of its own file, which move with its kernels alone.
include!("gpu.rs");
include!("ampere.rs");
include!("pascal.rs");
include!("hand_off.rs");

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use kernite_cuda::{Cuda, Grid, f16};
use kernite_graph::{Cpu, Gpu, Graph};
use kernite_macros::calls;

/// What a function below gives, or why it did not run its kernel: what it was given did not fit, or the cpu or the
/// GPU said so.
type Run<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Whether this cpu runs the kernels, or why not.
fn supported() -> Run {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        Ok(())
    } else {
        Err("this cpu lacks AVX2 or FMA, which the kernels are written in".into())
    }
}

/// `len` of what `what` names, as the `u32` a kernel is given to count them; or why it is none.
fn count(len: usize, what: &str) -> Run<u32> {
    u32::try_from(len).map_err(|_| format!("2^32 {what} or more").into())
}

/// Prints what `saxpy` and `stride_saxpy` give: safe functions that need AVX, run on a grid, whose launch each checks
/// before it runs.
#[target_feature(enable = "avx")]
fn saxpys() -> Run {
    let (x, mut y) = ([1.0, 2.0, 3.0, 4.0], [0.5; 4]);
    kernels::saxpy(kernite_cpu::Grid::new(y.len(), 1), &x, &mut y, 2.0)?;
    println!("2 * (1, 2, 3, 4) + 0.5, a thread for each of a grid: {y:?}");
    kernels::stride_saxpy(kernite_cpu::Grid::new(1, 1), &x, &mut y, -2.0)?;
    println!("and -2 * (1, 2, 3, 4) added, by one thread that takes each in turn: {y:?}");
    Ok(())
}

/// `grid` with `blocks` blocks of `threads` threads along x, y and z.
fn volume(blocks: [usize; 3], threads: [usize; 3]) -> kernite_cpu::Grid<'static> {
    let mut grid = kernite_cpu::Grid::new(1, 1);
    (grid.blocks, grid.threads) = (blocks, threads);
    grid
}

/// Prints what `add_matrix` and `scale_volume` give: safe functions on a grid that runs along x and y, and z.
#[target_feature(enable = "avx")]
fn matrices() -> Run {
    // Two rows of three columns, by a block of 4 columns for each row.
    let (x, mut y) = ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [10.0; 6]);
    kernels::add_matrix(volume([1, 2, 1], [4, 1, 1]), &x, &mut y, 3)?;
    println!("a matrix of 2 rows of 3 added to one of tens, a thread each element: {y:?}");
    let mut cube = [1.0; 8];
    kernels::scale_volume(volume([2, 2, 2], [1, 1, 1]), &mut cube, 2, 2, 3.0)?;
    println!("a volume of 2 planes of 2 rows of 2, times 3: {cube:?}");
    Ok(())
}

/// Prints what `sum8` and `sum16` give. They are safe functions that need AVX, so a function that has it calls them,
/// as it calls any function.
#[target_feature(enable = "avx")]
fn sums() {
    println!("sum8(1, ..., 8) = {}", kernels::sum8(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
    let ones: [f32; 16] = std::array::from_fn(|i| (i + 1) as f32);
    println!("sum16(1, ..., 16), which calls sum8 for each half = {}", kernels::sum16(&ones));
}

/// Prints what `scale` gives, for two `F8`s of ones and of twos, and what `scale_counted` gives of those. `scale` is a
/// safe function that needs AVX2, so a function that has it calls it, as it calls any function; `scale_counted` takes a
/// pointer and a count, which is `unsafe`.
#[target_feature(enable = "avx2")]
fn scales() {
    let mut xs = [kernels::F8([1.0; 8]), kernels::F8([2.0; 8])];
    kernels::scale(&mut xs, 3.0);
    println!("an F8 of ones and one of twos, times 3, a vector at a time: {:?}", xs.each_ref().map(|x| x.0));
    // SAFETY: Rust keeps each `F8` at a multiple of 32, and `xs` has the 2 that `scale_counted` writes.
    unsafe { kernels::scale_counted(xs.as_mut_ptr(), xs.len(), 0.5) };
    println!("and half of those, by a pointer and a count: {:?}", xs.each_ref().map(|x| x.0));
}

/// The product of the two numbers of 256 bits `a` and `b`, four words each, the least first: by `mulx` where the cpu
/// has BMI2, and else by `mul`.
fn product(a: &[u64; 4], b: &[u64; 4]) -> [u64; 8] {
    let mut x = [0; 8];
    for (to, from) in x.iter_mut().zip(a.iter().chain(b)) {
        *to = *from;
    }
    let mut out = [0; 8];
    if is_x86_feature_detected!("bmi2") {
        // SAFETY: eight words behind each pointer, which do not overlap, and the cpu has BMI2.
        unsafe { kernels::product_by_mulx(&x, &mut out) };
    } else {
        // SAFETY: eight words behind each pointer, which do not overlap.
        unsafe { kernels::product_by_mul(&x, &mut out) };
    }
    out
}

/// `a + b` and `c + d`, each a sum of two numbers of 256 bits, four words each, the least first, with the carry out in
/// a fifth word: two carry chains at once, as ADX has them. An error on a cpu that has no ADX.
fn add_pairs(a: &[u64; 4], b: &[u64; 4], c: &[u64; 4], d: &[u64; 4]) -> Run<[[u64; 5]; 2]> {
    if !is_x86_feature_detected!("adx") {
        return Err("this cpu lacks ADX, which `add_pairs` is written in".into());
    }
    let mut sums = [[0; 5]; 2];
    let out = sums.as_flattened_mut().as_mut_ptr();
    // SAFETY: four words behind each of the first four pointers, and the ten of `sums` behind the last, which
    // overlaps none of them; and the cpu has ADX.
    unsafe { kernels::add_pairs(a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(), out) };
    Ok(sums)
}

/// The dot product of `x` and `y`, which must be as long as each other and a multiple of
/// eight floats, or it is an error: by four accumulators when it is a multiple of 32, else by one.
fn dot(x: &[f32], y: &[f32]) -> Run<f32> {
    supported()?;
    if x.len() != y.len() {
        return Err("x and y differ in length".into());
    }
    if !x.len().is_multiple_of(8) {
        return Err(format!("{} floats are not a multiple of eight", x.len()).into());
    }
    let kernel = if x.len().is_multiple_of(32) { kernels::dot::<4> } else { kernels::dot::<1> };
    // SAFETY: `x.len()` floats are there to read behind each pointer, a whole number of the
    // kernel's steps, and the cpu has what it needs.
    Ok(unsafe { kernel(x.as_ptr(), y.as_ptr(), x.len()) })
}

/// Adds to `counts[b]` how many of `bytes` are `b`, for each byte `b`, wrapping past
/// `u32::MAX`, by four tables in turn.
fn count_bytes(bytes: &[u8], counts: &mut [u32; 256]) -> Run {
    supported()?;
    // SAFETY: `bytes.len()` bytes are there to read and 256 counts to write, and the cpu has
    // what the kernel needs.
    unsafe { kernels::count_bytes::<4>(bytes.as_ptr(), bytes.len(), counts.as_mut_ptr()) };
    Ok(())
}

/// The greatest common divisor of each `a[i]` and `b[i]` on the cpu, by Stein's algorithm in
/// a function that calls itself; `a` and `b` must be as long as each other, or it is an error.
fn gcds_on_cpu(a: &[u32], b: &[u32]) -> Run<Vec<u32>> {
    if a.len() != b.len() {
        return Err("a and b differ in length".into());
    }
    let mut g = vec![0; a.len()];
    kernels::gcds(a, b, &mut g);
    Ok(g)
}

/// Keeps the module's memory, `kernels::COUNTS` and `kernels::WEIGHTS`, to one call of the
/// kernels that name it at a time, as their safety contract asks: each call holds it.
static MEMORY: Mutex<()> = Mutex::new(());

/// Adds each of `x` to its bin of `kernels::COUNTS`, by its top four bits, on the cpu, which
/// keeps the counts from one call to the next, as `histogram` does on the GPU: the host reads,
/// writes and zeroes them there.
fn histogram_on_cpu(x: &[u32]) {
    let _held = MEMORY.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: `x.len()` integers are there to read, no other call touches `COUNTS` while the
    // lock is held, and the kernel needs no more of the cpu than x86-64 has.
    unsafe { kernels::histogram(x.as_ptr(), x.len()) }
}

/// `x[i] *= w[i % 4]` on the cpu, each product rounded once, as `weigh` does on the GPU, of `w`
/// the weights in the module's constant memory, `kernels::WEIGHTS`: `[1, 0.5, 0.25, 2]` until
/// the host writes others.
fn weigh_on_cpu(x: &mut [f32]) -> Run {
    supported()?;
    let _held = MEMORY.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: `x.len()` floats are there to read and write, no other call touches `WEIGHTS`
    // while the lock is held, and the cpu has what the kernel needs.
    unsafe { kernels::weigh(x.as_mut_ptr(), x.len()) };
    Ok(())
}

/// `x / s` on `threads` threads of the cpu, `s` the sum of `x`, in one launch: each thread
/// sums its chunks of 1024 floats while the others sum theirs, then waits for them to add the
/// chunks' sums, bit for bit as `normalize` does on the GPU. `threads` is one at least, and at
/// most as many as the process runs at once, `kernite_cpu::most()`: the CPUs the caller's thread
/// may run on, or fewer where a cgroup limits the process to fewer. More is an error.
fn normalize_on_threads(x: &mut [f32], threads: usize) -> Run {
    supported()?;
    let mut sums = vec![0.0; x.len().div_ceil(1024)];
    // SAFETY: `x.len()` floats behind `x` and a float a chunk behind `sums`, which nothing
    // else touches while the threads run, and the cpu has what the kernel needs.
    unsafe { kernels::normalize(kernite_cpu::Grid::new(1, threads), x.as_mut_ptr(), sums.as_mut_ptr(), x.len()) }?;
    Ok(())
}

/// `steps` steps of heat spreading along `x` on `threads` threads of the cpu, in one launch,
/// the threads waiting for each other between steps, bit for bit as `diffuse` does on the
/// GPU. `threads` is one at least, and at most as many as the process runs at once,
/// `kernite_cpu::most()`: the CPUs the caller's thread may run on, or fewer where a cgroup limits
/// the process to fewer. More is an error.
fn diffuse_on_threads(x: &mut [f32], steps: usize, threads: usize) -> Run {
    supported()?;
    let mut y = vec![0.0; x.len()];
    // SAFETY: `x.len()` floats behind each pointer, which nothing else touches while the
    // threads run, and the cpu has what the kernel needs.
    unsafe { kernels::diffuse(kernite_cpu::Grid::new(1, threads), x.as_mut_ptr(), y.as_mut_ptr(), x.len(), steps) }?;
    Ok(())
}

/// `x[i] *= s` on the cpu, each product rounded once, in blocks of 1024 floats that wait for none: the threads of the
/// grid take them one at a time, so a thread that comes late takes fewer. `on` says where the threads run, if anywhere:
/// each of the CPUs it names runs one.
fn scale_on_blocks(x: &mut [f32], s: f32, on: Option<&[usize]>) -> Run {
    supported()?;
    let grid = kernite_cpu::Grid::new(x.len().div_ceil(1024), 1);
    let grid = match on {
        Some(cpus) => grid.on(cpus),
        None => grid,
    };
    // SAFETY: `x.len()` floats behind `x`, which nothing else touches while the blocks run, each of one thread, which
    // writes its own 1024 of them and none past the last; and the cpu has what the kernel needs.
    unsafe { kernels::scale_blocks(grid, x.as_mut_ptr(), x.len(), s) }?;
    Ok(())
}

/// The sum of each block of 1024 floats of `x` on blocks of `threads` threads of the cpu, whose parts a block's first
/// thread adds in order. The grid runs where `on` says, if anywhere: each of the CPUs it names runs one thread.
fn sum_on_blocks(x: &[f32], threads: usize, on: Option<&[usize]>) -> Run<Vec<f32>> {
    supported()?;
    let blocks = x.len().div_ceil(1024);
    let (mut parts, mut sums) = (vec![0.0; blocks * threads], vec![0.0; blocks]);
    let grid = kernite_cpu::Grid::new(blocks, threads);
    let grid = match on {
        Some(cpus) => grid.on(cpus),
        None => grid,
    };
    // SAFETY: `x.len()` floats behind `x`, a float for each thread of each block behind `parts` and one a block behind
    // `sums`, which nothing else touches while the threads run, and the cpu has what the kernel needs.
    unsafe { kernels::sum_blocks(grid, x.as_ptr(), parts.as_mut_ptr(), sums.as_mut_ptr(), x.len()) }?;
    Ok(sums)
}

/// The sum of each run of `N` floats of `x` on blocks of `threads` threads of the cpu, added in a tree in their shared
/// memory, bit for bit as `block_sums` does on a GPU; `x` must be a whole number of runs, and `N` 256 or 1024.
fn tree_on_blocks<const N: usize>(x: &[f32], threads: usize) -> Run<Vec<f32>> {
    supported()?;
    if !x.len().is_multiple_of(N) {
        return Err(format!("{} floats are no whole number of runs of {N}", x.len()).into());
    }
    let mut sums = vec![0.0; x.len() / N];
    let grid = kernite_cpu::Grid::new(sums.len(), threads);
    // SAFETY: `N` floats a block behind `x` and a float a block behind `sums`, which nothing else touches while the
    // threads run, and the cpu has what the kernel needs.
    unsafe { kernels::block_sums::<N>(grid, x.as_ptr(), sums.as_mut_ptr()) }?;
    Ok(sums)
}

/// Each run of `run` floats of `x` reversed, a thread of the cpu's for each of its floats, through their shared memory;
/// `x` must be a whole number of runs, or it is an error.
fn reverse_on_blocks(x: &mut [f32], run: usize) -> Run {
    supported()?;
    if run == 0 || !x.len().is_multiple_of(run) {
        return Err(format!("{} floats are no whole number of runs of {run}", x.len()).into());
    }
    let grid = kernite_cpu::Grid::new(x.len() / run, run).with_shared(4 * run);
    // SAFETY: `run` floats a block behind `x`, which nothing else touches while the threads run, 4 bytes of shared
    // memory a thread, and the cpu has what the kernel needs.
    unsafe { kernels::reverse_runs(grid, x.as_mut_ptr()) }?;
    Ok(())
}

/// What each thread of `blocks` blocks of `2^LOG` threads of the cpu is given in `rounds` rounds of barriers it makes
/// itself, as `kernels::own_barriers` says, or how many words they read that were not what their thread wrote.
fn on_own_barriers<const LOG: u32>(blocks: usize, rounds: usize) -> Run<Result<Vec<u64>, u64>> {
    supported()?;
    let (mut out, mut wrong) = (vec![0; blocks << LOG], 0);
    let grid = kernite_cpu::Grid::new(blocks, 1 << LOG);
    // SAFETY: a word a thread behind `out` and one behind `wrong`, which the threads reach by locked instructions, and
    // nothing else touches while they run; and the cpu has what the kernel needs.
    unsafe { kernels::own_barriers::<LOG>(grid, out.as_mut_ptr(), &raw mut wrong, rounds) }?;
    Ok(if wrong == 0 { Ok(out) } else { Err(wrong) })
}

/// How many looks at an ack `hand_off::ask` makes before it gives up: about 50 s on page-locked memory. That is the
/// kernel's way out where no host answers it, which a host that answers never needs.
const LOOKS: u64 = 1 << 26;

/// The sums that `hand_off::ask` makes of the `jobs` jobs it asks while it runs, one at a time, each for the dots of
/// `rows` rows of `matrix`, of `width` floats each, with the job's `x`: the CPUs of `on` dot them while the kernel
/// waits, a row a block of a grid whose threads spin for the next job. `jobs` and `rows` are 1 or more, `width` is a
/// positive multiple of 32, and `matrix` has `rows` rows at least. `gpu` is the kernel, loaded on GPU `index`.
///
/// The thread that answers calls the driver for nothing while the kernel runs, as a call of it may wait for the kernel,
/// which waits for the answer: another thread's `cuMemFree` waits for every kernel of the GPU, this one too, and holds
/// a lock of the driver's that its other calls wait for. A thread of its own waits for the kernel to end, and says so
/// in `ended`, which the answering thread reads, so that it does not wait for a job that a kernel which has ended will
/// never ask. An error before the last ack leaves the kernel to give up after its looks, and the call waits for that.
fn answer_asks(
    index: usize,
    gpu: &hand_off::Kernels,
    matrix: &[f32],
    width: usize,
    rows: usize,
    jobs: u32,
    on: &[usize],
) -> Run<Vec<f32>> {
    supported()?;
    if jobs == 0 || rows == 0 || width == 0 || !width.is_multiple_of(32) {
        return Err("a job asks 1 row at least of a positive multiple of 32 floats, and there is 1 job at least".into());
    }
    let cuda = Cuda::on(index)?;
    let span = (matrix.len() / width).checked_sub(rows).ok_or("the matrix has fewer rows than a job asks")? + 1;
    let mut job = cuda.pinned::<u32>(2 + width)?;
    let mut ack = cuda.pinned::<u32>(1)?;
    let mut dots = cuda.pinned::<f32>(rows)?;
    let sums = cuda.pinned::<f32>(jobs as usize)?;
    let gave_up = cuda.pinned::<u32>(1)?;
    let (floats, asked, spans) = (count(width, "floats")?, count(rows, "rows")?, count(span, "rows")?);
    // SAFETY: each pointer is to as many elements as the kernel reaches, memory that lasts until the kernel is done, as
    // dropping it waits. Until then the host reaches `job` and `ack` by their atomics alone, which the kernel reaches
    // an element at a time; it writes `dots` only between the kernel's asking a job and its seeing the ack, before
    // which the kernel reads none of it; and it reads `sums` and `gave_up`, which the kernel writes, after it.
    unsafe {
        gpu.ask(
            Grid::new(1, 1),
            job.ptr(),
            ack.ptr(),
            dots.ptr(),
            sums.ptr(),
            gave_up.ptr(),
            jobs,
            floats,
            asked,
            spans,
            LOOKS,
        )
    }?;
    let ended = AtomicBool::new(false);
    std::thread::scope(|scope| -> Run {
        let waiting = scope.spawn(|| {
            let waited = Cuda::on(index).and_then(|cuda| cuda.sync());
            ended.store(true, Ordering::Release);
            waited
        });
        let answered = (|| -> Run {
            let [posted, first, x_bits @ ..] = job.atomics() else { return Err("a job has no words".into()) };
            let acked = ack.atomics().first().ok_or("the ack has no word")?;
            let spin = Duration::from_millis(10);
            let cpus = kernite_cpu::Grid::new(rows, 1).on(on).spin(spin);
            let mut x = vec![0.0; width];
            for i in 1..=jobs {
                let mut looks = 0u32;
                while posted.load(Ordering::Acquire) != i {
                    // A kernel that has ended asks no more: it gave up, or it failed, which `sync` says.
                    looks = looks.wrapping_add(1);
                    if looks.is_multiple_of(1 << 16)
                        && ended.load(Ordering::Acquire)
                        && posted.load(Ordering::Acquire) != i
                    {
                        return Err(format!("the kernel ended before it asked job {i}").into());
                    }
                    std::hint::spin_loop();
                }
                for (x, bits) in x.iter_mut().zip(x_bits) {
                    *x = f32::from_bits(bits.load(Ordering::Relaxed));
                }
                let from = first.load(Ordering::Relaxed) as usize * width;
                let asked = matrix.get(from..from + rows * width).ok_or("the job asks rows past the matrix")?;
                // SAFETY: the kernel reads `dots` only once `ack` holds `i`, which is stored after this slice is let
                // go, and writes none of it.
                let answer = unsafe { dots.host_now_mut() };
                kernite_cpu::launch_parts(cpus, kernite_cpu::Rows::new(answer, 1).by_rows(1), |_, mut part| {
                    for r in part.rows() {
                        if let (Some(to), Some(row)) = (part.row_mut(r), asked.chunks_exact(width).nth(r)) {
                            // SAFETY: `row` and `x` are `width` floats each, a multiple of 32, and the cpu has what the
                            // kernel needs.
                            to.fill(unsafe { kernels::dot::<4>(row.as_ptr(), x.as_ptr(), width) });
                        }
                    }
                })?;
                acked.store(i, Ordering::Release);
            }
            Ok(())
        })();
        // A kernel that failed is the first error to say.
        waiting.join().map_err(|_| "the thread that waits for the kernel panicked")??;
        answered
    })?;
    if gave_up.host()?.first() != Some(&0) {
        return Err("the kernel gave up on an ack".into());
    }
    Ok(sums.host()?.to_vec())
}

/// `y = a * x + y` on the GPU, each element rounded once; `x` and `y` must be as long as each
/// other, or it is an error.
fn saxpy(cuda: &Cuda, kernels: &gpu::Kernels, a: f32, x: &[f32], y: &mut [f32]) -> Run {
    if x.len() != y.len() {
        return Err("x and y differ in length".into());
    }
    let n = count(x.len(), "floats")?;
    if n == 0 {
        return Ok(());
    }
    let (xs, mut ys) = (cuda.upload(x)?, cuda.upload(y)?);
    kernels.saxpy(Grid::new(n.div_ceil(256), 256), a, &xs, &mut ys, n)?;
    Ok(ys.read_into(y)?)
}

/// `c = a + b` on the GPU, over matrices of `rows` rows of `cols` columns, row after row, each element rounded once;
/// `a` and `b` must have `rows * cols` floats each, or it is an error.
fn add_matrices(cuda: &Cuda, kernels: &gpu::Kernels, a: &[f32], b: &[f32], rows: usize, cols: usize) -> Run<Vec<f32>> {
    let n = rows.checked_mul(cols).ok_or("rows * cols is more than a count holds")?;
    if a.len() != n || b.len() != n {
        return Err("a and b must have rows * cols floats each".into());
    }
    if n == 0 {
        return Ok(vec![]);
    }
    let (rows, cols) = (count(rows, "rows")?, count(cols, "columns")?);
    let (xs, ys) = (cuda.upload(a)?, cuda.upload(b)?);
    let mut sums = cuda.upload(a)?;
    // Blocks of 64 threads along x and 4 along y: the grid runs its rows along y.
    let mut grid = Grid::new(cols.div_ceil(64), 64);
    (grid.blocks[1], grid.threads[1]) = (rows.div_ceil(4), 4);
    kernels.add_matrices(grid, &xs, &ys, &mut sums, rows, cols)?;
    let mut c = vec![0.0; n];
    sums.read_into(&mut c)?;
    Ok(c)
}

/// `y = a * x` on the GPU, four floats a thread, each rounded once; `x` and `y` must be as long as each other, and a
/// whole number of fours, or it is an error.
fn scale4(cuda: &Cuda, kernels: &gpu::Kernels, a: f32, x: &[f32], y: &mut [f32]) -> Run {
    if x.len() != y.len() {
        return Err("x and y differ in length".into());
    }
    if !x.len().is_multiple_of(4) {
        return Err(format!("{} floats are no whole number of fours", x.len()).into());
    }
    let quads = count(x.len() / 4, "fours")?;
    if quads == 0 {
        return Ok(());
    }
    let (xs, mut ys) = (cuda.upload(x)?, cuda.alloc::<f32>(y.len())?);
    kernels.scale4(Grid::new(quads.div_ceil(256), 256), a, &xs, &mut ys, quads)?;
    Ok(ys.read_into(y)?)
}

/// The sum of each run of `N` floats of `x`, on the GPU, added in a tree; `x` must be a whole
/// number of runs, or it is an error, and `N` a run `gpu::block_sums` is compiled for, 256 or 1024:
/// another is a compile error.
fn block_sums<const N: u32>(cuda: &Cuda, kernels: &gpu::Kernels, x: &[f32]) -> Run<Vec<f32>> {
    let run = N as usize;
    if !x.len().is_multiple_of(run) {
        return Err(format!("{} floats are no whole number of runs of {N}", x.len()).into());
    }
    let blocks = count(x.len() / run, "runs")?;
    let mut sums = vec![0.0; blocks as usize];
    if blocks == 0 {
        return Ok(sums);
    }
    let (xs, out) = (cuda.upload(x)?, cuda.alloc::<f32>(sums.len())?);
    // SAFETY: `N` floats a block behind `xs`, and a float a block behind `out`, in buffers
    // that last until `read_into` has waited for the kernel.
    unsafe { kernels.block_sums::<N>(Grid::new(blocks, N), xs.ptr(), out.ptr())? };
    out.read_into(&mut sums)?;
    Ok(sums)
}

/// Each run of `run` floats of `x` reversed, on the GPU; `x` must be a whole number of runs,
/// or it is an error, and a run no more threads than a block has.
fn reverse_runs(cuda: &Cuda, kernels: &gpu::Kernels, x: &mut [f32], run: usize) -> Run {
    if run == 0 || !x.len().is_multiple_of(run) {
        return Err(format!("{} floats are no whole number of runs of {run}", x.len()).into());
    }
    let (blocks, threads) = (count(x.len() / run, "runs")?, run as u32);
    if blocks == 0 {
        return Ok(());
    }
    let xs = cuda.upload(x)?;
    // SAFETY: `run` floats a block behind `xs`, and 4 bytes of shared memory a thread, in a
    // buffer that lasts until `read_into` has waited for the kernel.
    unsafe { kernels.reverse_runs(Grid::new(blocks, threads).with_shared(4 * threads), xs.ptr())? };
    Ok(xs.read_into(x)?)
}

/// `x *= a` on the GPU, each element in `f16`, rounded once.
fn scale_f16(cuda: &Cuda, kernels: &gpu::Kernels, a: f16, x: &mut [f16]) -> Run {
    let n = count(x.len(), "halves")?;
    if n == 0 {
        return Ok(());
    }
    let mut xs = cuda.upload(x)?;
    kernels.scale_f16(Grid::new(n.div_ceil(256), 256), &mut xs, a, n)?;
    Ok(xs.read_into(x)?)
}

/// The greatest common divisor of each `a[i]` and `b[i]`, on the GPU, by a function that calls
/// itself; `a` and `b` must be as long as each other, or it is an error.
fn gcds(cuda: &Cuda, kernels: &gpu::Kernels, a: &[u32], b: &[u32]) -> Run<Vec<u32>> {
    if a.len() != b.len() {
        return Err("a and b differ in length".into());
    }
    let n = count(a.len(), "pairs")?;
    let mut g = vec![0; a.len()];
    if n == 0 {
        return Ok(g);
    }
    let (xs, ys, out) = (cuda.upload(a)?, cuda.upload(b)?, cuda.alloc::<u32>(g.len())?);
    // SAFETY: `n` integers behind each pointer, in buffers that last until `read_into` has
    // waited for the kernel.
    unsafe { kernels.gcds(Grid::new(n.div_ceil(256), 256), xs.ptr(), ys.ptr(), out.ptr(), n)? };
    out.read_into(&mut g)?;
    Ok(g)
}

/// The greatest common divisor of each `a[i]` and `b[i]`, a third of them worked out at each of two places of the cpu
/// and on the GPU, at once, by one graph of calls. The GPU's third goes there and back through page-locked memory,
/// which the cpu and the GPU both reach, by copies that are calls of the graph as the kernels are. `a` and `b` must be
/// as long as each other, or it is an error.
fn gcds_at_once(cpus: &mut [Cpu; 2], cuda: &Cuda, gpu: &gpu::Kernels, a: &[u32], b: &[u32]) -> Run<Vec<u32>> {
    if a.len() != b.len() {
        return Err("a and b differ in length".into());
    }
    let third = a.len() / 3;
    let ((a0, rest), (b0, others)) = (a.split_at(third), b.split_at(third));
    let ((a1, a2), (b1, b2)) = (rest.split_at(third), others.split_at(third));
    let n = count(a2.len(), "pairs")?;
    let mut g = vec![0; a.len()];
    if n == 0 {
        return Ok(g);
    }
    let pinned = || cuda.pinned::<u32>(a2.len());
    let (mut x, mut y, mut z) = (pinned()?, pinned()?, pinned()?);
    let alloc = || cuda.alloc::<u32>(a2.len());
    let (mut xs, mut ys, mut zs) = (alloc()?, alloc()?, alloc()?);
    let grid = Grid::new(n.div_ceil(256), 256);
    let [cpu0, cpu1] = cpus;
    let mut graph = Graph::new();
    let (cpu0, cpu1, gpu0) = (graph.cpu(cpu0), graph.cpu(cpu1), graph.queue(Gpu::new(cuda)));
    let (mut x, mut y, mut z) = (graph.memory(&mut x)?, graph.memory(&mut y)?, graph.memory(&mut z)?);
    let (mut xs, mut ys, mut zs) = (graph.memory(&mut xs)?, graph.memory(&mut ys)?, graph.memory(&mut zs)?);
    let mut to = graph.memory(&mut g[..])?;
    // SAFETY: `n` integers behind each pointer, in buffers that the graph has until each call has ended.
    calls! { &mut graph =>
        cpu0: <[u32]>::copy_from_slice(&mut x, a2);
        cpu1: <[u32]>::copy_from_slice(&mut y, b2);
        gpu0: cuda.copy(&mut xs, &x);
        gpu0: cuda.copy(&mut ys, &y);
        cpu0: kernels::gcds(a0, b0, &mut to[..third]);
        cpu1: kernels::gcds(a1, b1, &mut to[third..2 * third]);
        gpu0: unsafe { gpu.gcds(grid, &raw const xs, &raw const ys, &raw mut zs, n) };
        gpu0: cuda.copy(&mut z, &zs);
        cpu0: <[u32]>::copy_from_slice(&mut to[2 * third..], &z);
    }
    graph.run()?;
    drop(graph);
    Ok(g)
}

/// Adds each of `x` to its bin of `gpu::COUNTS`, by its top four bits, on the GPU, which keeps
/// the counts from one call to the next: `kernels.COUNTS()` reads them, writes them, and
/// zeroes them.
fn histogram(cuda: &Cuda, kernels: &gpu::Kernels, x: &[u32]) -> Run {
    let n = count(x.len(), "integers")?;
    if n == 0 {
        return Ok(());
    }
    let xs = cuda.upload(x)?;
    // SAFETY: `n` integers behind the pointer, in a buffer that lasts until `sync` has waited
    // for the kernel.
    unsafe { kernels.histogram(Grid::new(n.div_ceil(256), 256), xs.ptr(), n)? };
    Ok(cuda.sync()?)
}

/// `x[i] *= w[i % 4]` on the GPU, each product rounded once, of `w` the weights in its
/// constant memory, `gpu::WEIGHTS`: `[1, 0.5, 0.25, 2]` until `kernels.WEIGHTS()` writes others.
fn weigh(cuda: &Cuda, kernels: &gpu::Kernels, x: &mut [f32]) -> Run {
    let n = count(x.len(), "floats")?;
    if n == 0 {
        return Ok(());
    }
    let xs = cuda.upload(x)?;
    // SAFETY: `n` floats behind the pointer, in a buffer that lasts until `read_into` has
    // waited for the kernel.
    unsafe { kernels.weigh(Grid::new(n.div_ceil(256), 256), xs.ptr(), n)? };
    Ok(xs.read_into(x)?)
}

/// `a b` in `f32`, of `a`, `m` rows of `k` halves, and `b`, `k` rows of `n`, given as its
/// transpose `bt`, `n` rows of `k`, on the tensor cores; `m` must be a multiple of 16, `n` of
/// 8 and `k` of 16, or it is an error. The kernels load only on an Ampere GPU or newer, `sm_80`.
fn matmul(
    cuda: &Cuda,
    kernels: &ampere::Kernels,
    a: &[f16],
    bt: &[f16],
    (m, n, k): (usize, usize, usize),
) -> Run<Vec<f32>> {
    if !(m.is_multiple_of(16) && n.is_multiple_of(8) && k.is_multiple_of(16)) {
        return Err(format!("{m} by {n} by {k} is no whole number of tiles of 16 by 8 by 16").into());
    }
    if a.len() != m * k {
        return Err(format!("a is not {m} rows of {k}").into());
    }
    if bt.len() != n * k {
        return Err(format!("bt is not {n} rows of {k}").into());
    }
    if [m * k, n * k, m * n].iter().any(|&len| u32::try_from(len).is_err()) {
        return Err(format!("{m} by {n} by {k} has 2^32 elements or more").into());
    }
    let mut c = vec![0.0; m * n];
    if c.is_empty() || k == 0 {
        return Ok(c);
    }
    let (xs, ys, out) = (cuda.upload(a)?, cuda.upload(bt)?, cuda.alloc::<f32>(c.len())?);
    let tiles = (m / 16 * (n / 8)) as u32;
    // SAFETY: `m` rows of `k` halves behind `xs`, `n` behind `ys`, and `m` rows of `n` floats
    // behind `out`, in whole tiles, in buffers that last until `read_into` has waited for the
    // kernel.
    unsafe { kernels.matmul(Grid::new(tiles, 32), xs.ptr(), ys.ptr(), out.ptr(), n as u32, k as u32)? };
    out.read_into(&mut c)?;
    Ok(c)
}

/// `x / s` on the GPU, `s` the sum of `x`, in one launch: each thread keeps its floats in its
/// registers while the grid waits for every block's sum. `x` is at most as many floats as the
/// GPU holds at once, `256 pascal::K` a block of as many blocks as it runs at once,
/// `kernels.normalize_blocks(256, 0)`; more is an error.
fn normalize(cuda: &Cuda, kernels: &pascal::Kernels, x: &mut [f32]) -> Run {
    let n = count(x.len(), "floats")?;
    if n == 0 {
        return Ok(());
    }
    let blocks = n.div_ceil(256 * pascal::K);
    let (xs, sums) = (cuda.upload(x)?, cuda.alloc::<f32>(blocks as usize)?);
    // SAFETY: `n` floats behind `xs`, and a float a block behind `sums`, in buffers that last
    // until `read_into` has waited for the kernel.
    unsafe { kernels.normalize(Grid::new(blocks, 256), xs.ptr(), sums.ptr(), n)? };
    Ok(xs.read_into(x)?)
}

/// `steps` steps of heat spreading along `x` on the GPU, in one launch: in each, each float
/// becomes `x[i] + (x[i - 1] - x[i]) / 4 + (x[i + 1] - x[i]) / 4` of the floats before, an
/// end's missing neighbour as warm as the end. `x` is at most a float a thread of as many
/// blocks of 256 as the GPU runs at once, `kernels.diffuse_blocks(256, 0)`; more is an error.
fn diffuse(cuda: &Cuda, kernels: &pascal::Kernels, x: &mut [f32], steps: u32) -> Run {
    let n = count(x.len(), "floats")?;
    if n == 0 {
        return Ok(());
    }
    let (xs, ys) = (cuda.upload(x)?, cuda.alloc::<f32>(x.len())?);
    // SAFETY: `n` floats behind each pointer, in buffers that last until `read_into` has
    // waited for the kernel.
    unsafe { kernels.diffuse(Grid::new(n.div_ceil(256), 256), xs.ptr(), ys.ptr(), n, steps)? };
    Ok(xs.read_into(x)?)
}

fn main() -> Run {
    supported()?;
    // SAFETY: `supported` found AVX2, which is AVX and more, and `sums` needs AVX alone.
    unsafe { sums() };
    // SAFETY: `supported` found AVX2, which `scales` needs.
    unsafe { scales() };
    // SAFETY: `supported` found AVX2, which is AVX and more, and `saxpys` needs AVX alone.
    unsafe { saxpys() }?;
    // SAFETY: `supported` found AVX2, which is AVX and more, and `matrices` needs AVX alone.
    unsafe { matrices() }?;
    for n in [1024, 1000] {
        let x: Vec<f32> = Vec::from_fn(n, |i| (i % 7) as f32 - 3.0);
        let y: Vec<f32> = Vec::from_fn(n, |i| (i % 5) as f32 / 2.0);
        let naive: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        println!("dot of {n} floats = {}; a loop in Rust says {naive}", dot(&x, &y)?);
    }
    match add_pairs(&[u64::MAX; 4], &[1, 0, 0, 0], &[1, 2, 3, 4], &[5, 6, 7, 8]) {
        Ok([wide, small]) => println!("(2^256 - 1) + 1 is {wide:?}, and (1, 2, 3, 4) + (5, 6, 7, 8) is {small:?}"),
        Err(e) => println!("add_pairs failed: {e}"),
    }
    println!("(2^256 - 1) squared is {:?}", product(&[u64::MAX; 4], &[u64::MAX; 4]));
    let mut counts = [0; 256];
    count_bytes(b"hello, world", &mut counts)?;
    let count = |byte: u8| counts.get(usize::from(byte)).ok_or("a count for each byte");
    println!(
        "in \"hello, world\", counted in tables on the stack: {} l, {} o and {} h",
        count(b'l')?,
        count(b'o')?,
        count(b'h')?
    );
    let g = gcds_on_cpu(&[1071, 2_971_215_073], &[462, 1_836_311_903])?;
    let [gcd, fibonacci] = <[u32; 2]>::try_from(g.as_slice())?;
    println!("by Stein's algorithm on the cpu: gcd(1071, 462) = {gcd}, and of two Fibonacci numbers: {fibonacci}");
    let seen: Vec<Vec<u32>> = (0..2)
        .map(|call| {
            histogram_on_cpu(&[call << 28, 0x1000_0000, u32::MAX]);
            kernels::COUNTS.read().into_iter().take(4).collect()
        })
        .collect();
    println!("4 of the 16 bins in the process's memory after a call of 3 integers, and after another: {seen:?}");
    let mut x = [1.0; 6];
    weigh_on_cpu(&mut x)?;
    println!("six ones weighed on the cpu by the weights in the module's constant memory: {x:?}");
    let blocks = || -> Run<_> {
        let threads = kernite_cpu::most()?.min(4);
        let x = vec![0.5; 2048];
        let mut run: Vec<f32> = Vec::from_fn(2 * threads, |i| i as f32);
        reverse_on_blocks(&mut run, threads)?;
        let given = on_own_barriers::<1>(1, 100)?.map_err(|wrong| format!("{wrong} words read wrong"))?;
        Ok((threads, sum_on_blocks(&x, threads, None)?, tree_on_blocks::<1024>(&x, threads)?, run, given))
    };
    match blocks() {
        Ok((threads, parts, tree, run, given)) => {
            println!("2048 halves summed on blocks of {threads} threads of the cpu, in parts: {parts:?}");
            println!("and in a tree in their shared memory: {tree:?}");
            println!("0..{} reversed in runs of {threads}, in shared memory the launch gives: {run:?}", run.len());
            println!("what two threads are given by barriers they make of shared memory: {given:?}");
        }
        Err(e) => println!("the cpu's kernels of blocks that wait and share failed: {e}"),
    }
    let waiting = || -> Run<_> {
        let threads = kernite_cpu::most()?.min(4);
        let mut x = [1.0, 2.0, 3.0, 4.0];
        normalize_on_threads(&mut x, threads)?;
        let mut heat = [0.0, 0.0, 0.0, 16.0, 0.0, 0.0, 0.0];
        diffuse_on_threads(&mut heat, 2, threads)?;
        Ok((threads, x, heat))
    };
    match waiting() {
        Ok((threads, x, heat)) => {
            println!("1 to 4 over their sum, on {threads} threads of the cpu that wait for each other: {x:?}");
            println!("16 among cold floats, after two steps of heat spreading on {threads} threads: {heat:?}");
        }
        Err(e) => println!("the cpu's kernels whose threads wait failed: {e}"),
    }
    let mut x: Vec<f32> = Vec::from_fn(3000, |i| i as f32);
    match scale_on_blocks(&mut x, 0.5, None) {
        Ok(()) => println!("3000 floats halved on the cpu in 3 blocks, the last three: {:?}", x.get(2997..)),
        Err(e) => println!("the cpu's kernel of blocks failed: {e}"),
    }
    let gpu = Cuda::new().and_then(|cuda| gpu::Kernels::load(&cuda).map(|kernels| (cuda, kernels)));
    match gpu {
        Ok((cuda, kernels)) => {
            let x: [f32; 1000] = std::array::from_fn(|i| i as f32 / 8.0);
            let mut y = [1.0; 1000];
            match saxpy(&cuda, &kernels, 2.0, &x, &mut y) {
                Ok(()) => println!("saxpy on the {}: 2 * {} + 1 = {}", cuda.name(), x[999], y[999]),
                Err(e) => println!("saxpy failed on the {}: {e}", cuda.name()),
            }
            match add_matrices(&cuda, &kernels, &x[..6], &y[..6], 2, 3) {
                Ok(c) => println!("a matrix of 2 rows of 3 added to another on the {}: {c:?}", cuda.name()),
                Err(e) => println!("add_matrices failed on the {}: {e}", cuda.name()),
            }
            let mut scaled = [0.0; 8];
            match scale4(&cuda, &kernels, 0.5, &x[..8], &mut scaled) {
                Ok(()) => println!("the first 8 of them halved, four floats at once: {scaled:?}"),
                Err(e) => println!("scale4 failed: {e}"),
            }
            let ones: Vec<f32> = Vec::from_fn(1024, |i| i as f32);
            match block_sums::<256>(&cuda, &kernels, &ones)
                .and_then(|q| Ok((q, block_sums::<1024>(&cuda, &kernels, &ones)?)))
            {
                Ok((quarters, whole)) => {
                    println!(
                        "sums of 0..1024 in runs of 256, in shared memory: {quarters:?}; in one of 1024: {whole:?}"
                    )
                }
                Err(e) => println!("block_sums failed: {e}"),
            }
            let mut run: Vec<f32> = Vec::from_fn(8, |i| i as f32);
            match reverse_runs(&cuda, &kernels, &mut run, 4) {
                Ok(()) => println!("0..8 reversed in runs of 4, in shared memory the launch gives: {run:?}"),
                Err(e) => println!("reverse_runs failed: {e}"),
            }
            let mut halves = [f16::from_f32(0.1), f16::from_f32(1000.0)];
            match scale_f16(&cuda, &kernels, f16::from_f32(3.0), &mut halves) {
                Ok(()) => println!("[0.1, 1000] times 3 in f16: {halves:?}"),
                Err(e) => println!("scale_f16 failed: {e}"),
            }
            match gcds(&cuda, &kernels, &[1071, 2_971_215_073], &[462, 1_836_311_903]) {
                Ok(g) => {
                    let [gcd, fibonacci] = <[u32; 2]>::try_from(g.as_slice())?;
                    println!("gcd(1071, 462) = {gcd}, and of two Fibonacci numbers, 46 calls deep: {fibonacci}")
                }
                Err(e) => println!("gcds failed: {e}"),
            }
            let at_once = || -> Run<_> {
                let cpus = kernite_cpu::cpus()?;
                let (first, last) = cpus.first().zip(cpus.last()).ok_or("no cpu to run on")?;
                let mut places = [Cpu::on(&[*first])?, Cpu::on(&[*last])?];
                gcds_at_once(&mut places, &cuda, &kernels, &[1071, 48, 17], &[462, 18, 51])
            };
            match at_once() {
                Ok(g) => {
                    println!("the gcds of (1071, 462), (48, 18) and (17, 51), at two cpus and the GPU at once: {g:?}")
                }
                Err(e) => println!("gcds_at_once failed: {e}"),
            }
            let seen = (0..2).try_fold(vec![], |mut seen, launch| -> Run<_> {
                histogram(&cuda, &kernels, &[launch << 28, 0x1000_0000, u32::MAX])?;
                seen.push(kernels.COUNTS()?.read()?.into_iter().take(4).collect::<Vec<u32>>());
                Ok(seen)
            });
            match seen {
                Ok(seen) => println!("4 of the 16 bins after a launch of 3 integers, and after another: {seen:?}"),
                Err(e) => println!("histogram failed: {e}"),
            }
            let mut x = [1.0; 6];
            match weigh(&cuda, &kernels, &mut x) {
                Ok(()) => println!("six ones weighed by the weights in constant memory: {x:?}"),
                Err(e) => println!("weigh failed: {e}"),
            }
            if cuda.sm() >= 80 {
                let a: Vec<f16> = Vec::from_fn(64 * 64, |i| f16::from_f32((i % 7) as f32 - 3.0));
                let bt: Vec<f16> = Vec::from_fn(64 * 64, |i| f16::from_f32((i % 5) as f32 - 2.0));
                let naive: f32 = a.iter().zip(&bt).take(64).map(|(a, b)| a.to_f32() * b.to_f32()).sum();
                let c = || -> Run<_> { matmul(&cuda, &ampere::Kernels::load(&cuda)?, &a, &bt, (64, 64, 64)) };
                match c() {
                    Ok(c) => {
                        let c00 = c.first().ok_or("matmul gave no numbers")?;
                        println!("64 by 64 by 64 on the tensor cores: c[0][0] = {c00}; a loop in Rust says {naive}")
                    }
                    Err(e) => println!("matmul failed: {e}"),
                }
            } else {
                println!("the {} is older than Ampere, sm_80, for the tensor cores' matmul", cuda.name());
            }
            if cuda.sm() >= 70 {
                let matrix: Vec<f32> = Vec::from_fn(64 * 256, |i| (i % 11) as f32 - 5.0);
                let answered = || -> Run<_> {
                    let kernels = hand_off::Kernels::load(&cuda)?;
                    answer_asks(0, &kernels, &matrix, 256, 12, 1000, &kernite_cpu::cpus()?)
                };
                match answered() {
                    Ok(sums) => println!(
                        "a GPU kernel's {} jobs answered on the CPU while it ran, the last by a sum of {:?}",
                        sums.len(),
                        sums.last()
                    ),
                    Err(e) => println!("the kernel that asks failed: {e}"),
                }
            }
            if cuda.sm() >= 60 {
                let cooperative = || -> Run<_> {
                    let kernels = pascal::Kernels::load(&cuda)?;
                    let mut x = [1.0, 2.0, 3.0, 4.0];
                    normalize(&cuda, &kernels, &mut x)?;
                    let mut heat = [0.0, 0.0, 0.0, 16.0, 0.0, 0.0, 0.0];
                    diffuse(&cuda, &kernels, &mut heat, 2)?;
                    Ok((x, heat, kernels.normalize_blocks(256, 0)? * 256 * pascal::K))
                };
                match cooperative() {
                    Ok((x, heat, most)) => {
                        println!("1 to 4 over their sum, in a launch whose grid waits for every block's: {x:?}");
                        println!("the {} keeps {most} floats in its registers so, at most", cuda.name());
                        println!("16 among cold floats, after two steps of heat spreading in one launch: {heat:?}");
                    }
                    Err(e) => println!("the cooperative kernels failed: {e}"),
                }
            } else {
                println!("the {} is older than Pascal, sm_60, for a kernel whose grid waits", cuda.name());
            }
        }
        Err(e) if matches!(Cuda::count(), Ok(0)) => println!("no GPU: {e}"),
        Err(e) => println!("the GPU failed: {e}"),
    }
    Ok(())
}

#[cfg(test)]
mod lines;

#[cfg(test)]
mod traffic;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use kernite_cuda::{Cuda, Error, Grid, f16};

    use super::{Cpu, ampere, answer_asks, gpu, hand_off, kernels, pascal};

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    /// GPU 0; or `None` on a machine with no GPU, after a line that says the test is skipped. A GPU that fails, with a
    /// context a kernel has faulted say, fails the test.
    fn first_gpu() -> Result<Option<Cuda>> {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(None);
        }
        Ok(Some(Cuda::new()?))
    }

    /// Says that `what` is skipped, where `e` refuses memory the GPU says it cannot make or reach: it ends with the
    /// GPU's `CU_DEVICE_ATTRIBUTE` of it, `is 0`. Any other error fails the test.
    fn cannot(e: &Error, what: &str) {
        assert!(e.message.contains("its CU_DEVICE_ATTRIBUTE_") && e.message.ends_with(" is 0"), "{e}");
        eprintln!("the GPU cannot: {what} is skipped. {e}");
    }

    /// Each kernel's listing against the one in `snapshots/`, and the GPU kernels' PTX, so that a
    /// change to kernite or to a kernel that moves an instruction shows in review. With
    /// `KERNITE_BLESS=1` the files are written instead, for the diff to be reviewed and committed.
    #[test]
    fn listings_match_their_snapshots() -> Result {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("snapshots");
        let bless = std::env::var_os("KERNITE_BLESS").is_some();
        let mut changed = vec![];
        // An instance's listing, of `dot::<4>`, is `dot4.s`.
        let files =
            kernels::LISTINGS.iter().map(|&(name, text)| (format!("{}.s", name.replace(['<', '>', ':'], "")), text));
        let ptx = [
            ("gpu.ptx".to_string(), gpu::PTX),
            ("ampere.ptx".to_string(), ampere::PTX),
            ("pascal.ptx".to_string(), pascal::PTX),
            ("hand_off.ptx".to_string(), hand_off::PTX),
        ];
        for (name, text) in files.chain(ptx) {
            let path = dir.join(&name);
            if bless {
                fs::create_dir_all(&dir)?;
                fs::write(&path, text)?;
            } else if fs::read_to_string(&path).ok().as_deref() != Some(text) {
                changed.push(name);
            }
        }
        assert!(changed.is_empty(), "listings changed: {changed:?}; rerun with KERNITE_BLESS=1 and review the diff");
        Ok(())
    }

    /// Each PTX listing names the lines of its module's own file alone, so that a change to this file, to an x86
    /// kernel or a test, changes none.
    #[test]
    fn each_ptx_listing_names_its_modules_file_alone() {
        let modules = [
            (gpu::PTX, "gpu.rs"),
            (ampere::PTX, "ampere.rs"),
            (pascal::PTX, "pascal.rs"),
            (hand_off::PTX, "hand_off.rs"),
        ];
        for (ptx, file) in modules {
            let named: Vec<&str> = ptx.lines().filter(|line| line.starts_with(".file ")).collect();
            assert_eq!(named, [format!(".file 1 \"examples/my-app/src/{file}\"")]);
        }
    }

    /// Pseudo-random integers, the same for the same seed.
    fn words(n: usize, seed: u32) -> Vec<u32> {
        let mut s = seed;
        Vec::from_fn(n, |_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        })
    }

    /// Pseudo-random floats in [-1, 1), the same for the same seed.
    fn floats(n: usize, seed: u32) -> Vec<f32> {
        words(n, seed).iter().map(|s| (s >> 8) as f32 / (1 << 23) as f32 - 1.0).collect()
    }

    /// What `sum8` does to eight floats, in its order: the high half added to the low, then
    /// the high pair of that to the low pair, then the second float to the first.
    fn sum_lanes(v: [f32; 8]) -> f32 {
        let s: [f32; 4] = std::array::from_fn(|j| v[j] + v[j + 4]);
        (s[0] + s[2]) + (s[1] + s[3])
    }

    /// What `dot(unroll)` computes, in its order: `unroll` accumulators of eight lanes, each
    /// product added with one rounding, then the accumulators added in order, then the lanes
    /// as `sum8` adds them.
    fn dot(x: &[f32], y: &[f32], unroll: usize) -> f32 {
        let mut acc = vec![[0f32; 8]; unroll];
        for (xs, ys) in x.chunks(8 * unroll).zip(y.chunks(8 * unroll)) {
            for (k, lanes) in acc.iter_mut().enumerate() {
                for (j, lane) in lanes.iter_mut().enumerate() {
                    *lane = xs[8 * k + j].mul_add(ys[8 * k + j], *lane);
                }
            }
        }
        let mut v = acc[0];
        for other in &acc[1..] {
            for (lane, o) in v.iter_mut().zip(other) {
                *lane += o;
            }
        }
        sum_lanes(v)
    }

    #[test]
    fn sum8_is_its_reference_bit_for_bit() -> Result {
        super::supported()?;
        // SAFETY: `supported` found AVX2, which is AVX and more, and `sum8_against_its_reference` needs AVX alone.
        unsafe { sum8_against_its_reference() }
    }

    /// `sum8_is_its_reference_bit_for_bit`, in a function that has AVX, which `sum8` needs: a call of a safe function.
    #[target_feature(enable = "avx")]
    fn sum8_against_its_reference() -> Result {
        for seed in 1..=1000 {
            let xs: [f32; 8] = floats(8, seed).try_into().map_err(|_| "floats gave the wrong length")?;
            assert_eq!(kernels::sum8(&xs).to_bits(), sum_lanes(xs).to_bits(), "{xs:?}");
        }
        Ok(())
    }

    /// For one accumulator and for four, and for sixteen, two of which spill, where `n` is a
    /// multiple of the 128 floats they take in a turn.
    /// `sum16` against `sum8`'s reference of each half, added: what it returns has been in the
    /// kernel's stack memory and back, across a call.
    #[test]
    fn sum16_is_sum8_of_each_half_bit_for_bit() -> Result {
        super::supported()?;
        // SAFETY: `supported` found AVX2, which is AVX and more, and `sum16_against_its_reference` needs AVX alone.
        unsafe { sum16_against_its_reference() }
    }

    /// `sum16_is_sum8_of_each_half_bit_for_bit`, in a function that has AVX, which `sum16` needs.
    #[target_feature(enable = "avx")]
    fn sum16_against_its_reference() -> Result {
        for seed in 1..=1000 {
            let xs: [f32; 16] = floats(16, seed).try_into().map_err(|_| "floats gave the wrong length")?;
            let want = sum_lanes(xs[..8].try_into()?) + sum_lanes(xs[8..].try_into()?);
            assert_eq!(kernels::sum16(&xs).to_bits(), want.to_bits(), "{xs:?}");
        }
        Ok(())
    }

    /// `scale` of 0, 1 and 1 000 `F8`s, each float the one multiplied once, as the scalar reference does, bit for bit;
    /// and `scale_counted` of the same, which writes what it does.
    #[test]
    fn scale_is_its_reference_bit_for_bit() -> Result {
        super::supported()?;
        // SAFETY: `supported` found AVX2, which `scale_against_its_reference` needs.
        unsafe { scale_against_its_reference() }
    }

    /// `scale_is_its_reference_bit_for_bit`, in a function that has AVX2, which `scale` needs: a call of a safe
    /// function.
    #[target_feature(enable = "avx2")]
    fn scale_against_its_reference() -> Result {
        for n in [0, 1, 1000] {
            let words = floats(8 * n + 1, n as u32 + 1);
            let (s, floats) = (words[8 * n], &words[..8 * n]);
            let want: Vec<u32> = floats.iter().map(|x| (x * s).to_bits()).collect();
            let from = |floats: &[f32]| -> Vec<kernels::F8> {
                floats.chunks(8).map(|chunk| kernels::F8(std::array::from_fn(|j| chunk[j]))).collect()
            };
            let bits = |xs: &[kernels::F8]| -> Vec<u32> { xs.iter().flat_map(|x| x.0).map(f32::to_bits).collect() };
            let mut safe = from(floats);
            kernels::scale(&mut safe, s);
            assert_eq!(bits(&safe), want, "scale of {n}");
            let mut counted = from(floats);
            // SAFETY: a `Vec` of `F8`s is at a multiple of 32, and has the `n` `F8`s that `scale_counted` writes.
            unsafe { kernels::scale_counted(counted.as_mut_ptr(), n, s) };
            assert_eq!(bits(&counted), want, "scale_counted of {n}");
        }
        Ok(())
    }

    /// A safe kernel is its pointer and count's, instruction for instruction: `scale` and `scale_counted` differ in
    /// the names of the length and the count, and in nothing the machine runs.
    #[test]
    fn scale_is_scale_counted_with_a_pointer_and_a_count() -> Result {
        let listing = |name: &str| -> Result<Vec<String>> {
            let (_, text) = kernels::LISTINGS.iter().find(|(n, _)| *n == name).ok_or("no such kernel")?;
            Ok(text.lines().filter(|line| !line.starts_with('#')).map(str::to_string).collect())
        };
        assert_eq!(listing("scale")?, listing("scale_counted")?);
        Ok(())
    }

    /// The greatest common divisor of `a` and `b`, by Euclid's algorithm, as the GPU's `gcd`
    /// takes it.
    fn euclid(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { euclid(b, a % b) }
    }

    /// Pairs for `gcds`, and their greatest common divisors by `euclid`: zeros, pairs with a
    /// factor in common, and those of the most steps of Euclid's, consecutive Fibonacci
    /// numbers, up to the largest pair below 2^32, which takes the GPU's `gcd` 46 calls deep.
    fn gcd_pairs() -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut fibonacci = vec![1u32, 2];
        while let Some(next) = fibonacci[fibonacci.len() - 2].checked_add(fibonacci[fibonacci.len() - 1]) {
            fibonacci.push(next);
        }
        let mut pairs: Vec<(u32, u32)> = fibonacci.windows(2).map(|w| (w[1], w[0])).collect();
        pairs.extend([(0, 0), (0, 7), (7, 0), (u32::MAX, u32::MAX), (u32::MAX, 1 << 31), (1071, 462)]);
        for w in words(30_000, 5).chunks(3) {
            let common = w[0] % 1000 + 1;
            pairs.push((w[1] % (u32::MAX / common) * common, w[2] % (u32::MAX / common) * common));
        }
        // A divisor of two `u32`s is a `u32`.
        let want = pairs.iter().map(|&(x, y)| euclid(x.into(), y.into()) as u32).collect();
        let (a, b) = pairs.into_iter().unzip();
        (a, b, want)
    }

    /// The code of a kernel with a loop is at a multiple of 64 bytes, as kernite writes `.p2align 6` as its first line,
    /// which raises the alignment of the kernel's section. A safe kernel, or one of instances, is called by a function
    /// of Rust's, so each of these is neither: its name is its code.
    #[test]
    fn a_kernel_with_a_loop_is_at_a_multiple_of_64_bytes() {
        for at in [kernels::weigh as *const () as usize, kernels::histogram as *const () as usize] {
            assert_eq!(at % 64, 0, "{at:#x}");
        }
    }

    /// `gcds` on the cpu against Euclid's algorithm in Rust, on the GPU's pairs; and `gcd`
    /// alone on 64 bits, at the ends of the range and on pairs with a factor in common, a
    /// power of two in it, which Stein's algorithm halves away a call a bit.
    #[test]
    fn gcds_on_the_cpu_are_euclids() -> Result {
        let (a, b, want) = gcd_pairs();
        assert_eq!(super::gcds_on_cpu(&a, &b)?, want);
        let mut pairs =
            vec![(u64::MAX, u64::MAX), (u64::MAX, 1 << 63), (1 << 63, 1 << 62), (0, u64::MAX), (u64::MAX, 0)];
        for w in words(60_000, 9).chunks(6) {
            let common = u64::from(w[0] % 1000 + 1) << (w[1] % 24);
            let wide = |hi: u32, lo: u32| (u64::from(hi) << 32 | u64::from(lo)) % (u64::MAX / common) * common;
            pairs.push((wide(w[2], w[3]), wide(w[4], w[5])));
        }
        for (x, y) in pairs {
            assert_eq!(kernels::gcd(x, y), euclid(x, y), "gcd({x}, {y})");
        }
        Ok(())
    }

    /// `histogram` on the cpu against the counts of each bin in Rust, as on the GPU: kept in the
    /// module's memory from one call to the next, and from what the host writes, wrapping past
    /// `u32::MAX`.
    #[test]
    fn histogram_on_the_cpu_keeps_its_counts_from_call_to_call() {
        let counts = &kernels::COUNTS;
        assert_eq!((counts.len(), counts.is_empty()), (16, false));
        assert_eq!(counts.read(), [0; 16], "zeros until something writes them");
        let mut want = [0u32; 16];
        for (n, seed) in [(1000, 1), (0, 2), (1, 3), (100_000, 4)] {
            let x = words(n, seed);
            for v in &x {
                want[(v >> 28) as usize] += 1;
            }
            super::histogram_on_cpu(&x);
            assert_eq!(counts.read(), want, "after {n} more integers");
        }
        counts.write(&[7; 16]);
        super::histogram_on_cpu(&[0, u32::MAX, u32::MAX]);
        let mut want = [7; 16];
        want[0] += 1;
        want[15] += 2;
        assert_eq!(counts.read(), want, "after the host's");
        counts.write(&[u32::MAX; 16]);
        super::histogram_on_cpu(&[0x1234_5678]);
        let mut read = [0; 16];
        counts.read_into(&mut read);
        assert_eq!((read[0], read[1]), (u32::MAX, 0), "past `u32::MAX`");
        counts.zero();
        assert_eq!(counts.read(), [0; 16]);
    }

    /// `weigh` on the cpu against each float times its weight in Rust, rounded once, as on the
    /// GPU: by the weights the module starts with, and then by those the host writes; eight at
    /// a time, four, and one.
    #[test]
    fn weigh_on_the_cpu_multiplies_by_the_weights_in_constant_memory() -> Result {
        let weights = &kernels::WEIGHTS;
        assert_eq!(weights.read(), [1.0, 0.5, 0.25, 2.0]);
        for w in [[1.0, 0.5, 0.25, 2.0], [3.0, -0.1, 1.0e-30, 7.5]] {
            weights.write(&w);
            for n in [0, 1, 3, 4, 7, 8, 12, 15, 257, 10_000] {
                let mut x = floats(n, n as u32 + 9);
                let want: Vec<u32> = x.iter().enumerate().map(|(i, x)| (x * w[i % 4]).to_bits()).collect();
                super::weigh_on_cpu(&mut x)?;
                assert_eq!(x.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want, "{n} floats by {w:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn dot_is_its_reference_bit_for_bit() -> Result {
        super::supported()?;
        for n in [0, 32, 96, 128, 1024, 3968, 4000] {
            let (x, y) = (floats(n, 2 * n as u32 + 1), floats(n, 2 * n as u32 + 2));
            // SAFETY: `n` floats behind each pointer, a multiple of 32, and a cpu that runs
            // the kernels.
            let (one, four) =
                unsafe { (kernels::dot::<1>(x.as_ptr(), y.as_ptr(), n), kernels::dot::<4>(x.as_ptr(), y.as_ptr(), n)) };
            assert_eq!(one.to_bits(), dot(&x, &y, 1).to_bits(), "{n} floats, one accumulator");
            assert_eq!(four.to_bits(), dot(&x, &y, 4).to_bits(), "{n} floats, four accumulators");
            if n.is_multiple_of(128) {
                // SAFETY: as above, and a multiple of 128.
                let sixteen = unsafe { kernels::dot::<16>(x.as_ptr(), y.as_ptr(), n) };
                assert_eq!(sixteen.to_bits(), dot(&x, &y, 16).to_bits(), "{n} floats, sixteen accumulators");
            }
        }
        Ok(())
    }

    /// Each count, from counts that start anywhere, some near `u32::MAX`, and called again and
    /// again on the same stack, so that tables left uncleared would show; at lengths short of a
    /// turn of the tables, past one, and a run of one byte.
    #[test]
    fn count_bytes_counts_each_byte() -> Result {
        super::supported()?;
        let start: [u32; 256] = std::array::from_fn(|b| (b as u32).wrapping_mul(0x9e37_79b9));
        let mut inputs: Vec<Vec<u8>> = [0, 1, 3, 4, 5, 15, 16, 17, 1000, 4097, 100_000]
            .iter()
            .map(|&n| words(n, n as u32 + 7).iter().map(|w| (w >> 24) as u8).collect())
            .collect();
        inputs.push(vec![7; 1001]);
        for bytes in &inputs {
            let mut want = start;
            for &b in bytes {
                want[usize::from(b)] = want[usize::from(b)].wrapping_add(1);
            }
            let (mut four, mut sixteen) = (start, start);
            // SAFETY: `bytes.len()` bytes and 256 counts, and a cpu that runs the kernels.
            unsafe {
                kernels::count_bytes::<4>(bytes.as_ptr(), bytes.len(), four.as_mut_ptr());
                kernels::count_bytes::<16>(bytes.as_ptr(), bytes.len(), sixteen.as_mut_ptr());
            }
            assert_eq!(four, want, "{} bytes, four tables", bytes.len());
            assert_eq!(sixteen, want, "{} bytes, sixteen tables", bytes.len());
        }
        Ok(())
    }

    /// A kernel for the tests alone.
    #[kernite_macros::kernels]
    mod deep {
        /// Clears the first and the last word of a megabyte of stack memory.
        pub extern "sysv64" fn deep() {
            let words: local<[u64; 131072]>;
            let zero: gpr;
            zero(zero);
            mov([words], zero);
            mov([words + 8 * 131071], zero);
        }
    }

    /// Kernels for the tests alone, of blocks whose threads wait for each other or share memory.
    #[kernite_macros::kernels]
    mod blocks {
        /// `rounds` times, each thread writes the round plus its index in its word of that round's parity, waits at
        /// `bar.sync(0)`, and counts in `wrong` its neighbour's word, the next thread's, round to the first, that is
        /// not the round plus the neighbour's index. `words` has two words for each thread of each block.
        pub unsafe extern "sysv64" fn neighbours(words: *mut u64, wrong: *mut u64, rounds: usize) {
            let (r, at, n, w, base): (gpr, gpr, gpr, gpr, gpr);
            mov(base, ctaid.x);
            imul(base, ntid.x);
            shl(base, 1);
            zero(r);
            cmp(r, rounds);
            jae(done);
            label(next);
            note("the words of this round's parity, after the block's before them");
            mov(at, r);
            and(at, 1);
            imul(at, ntid.x);
            add(at, base);
            mov(n, tid.x);
            add(n, at);
            mov(w, r);
            add(w, tid.x);
            mov([words + n * 8], w);
            bar.sync(0);
            mov(n, tid.x);
            inc(n);
            cmp(n, ntid.x);
            jb(neighbour);
            zero(n);
            label(neighbour);
            mov(w, r);
            add(w, n);
            add(n, at);
            cmp([words + n * 8], w);
            jz(right);
            lock.inc(qword[wrong]);
            label(right);
            inc(r);
            cmp(r, rounds);
            jb(next);
            label(done);
        }

        /// Names the block's barrier alone, and runs on a grid as it does: each thread counts itself in `came`, waits,
        /// and adds what it then finds there to `seen`.
        pub unsafe extern "sysv64" fn waits(came: *mut u64, seen: *mut u64) {
            let t: gpr;
            lock.inc(qword[came]);
            bar.sync(0);
            mov(t, [came]);
            lock.add([seen], t);
        }

        /// Names shared memory alone, and runs on a grid as it does: writes `v` to its block's, reads it back and adds
        /// it to `out`.
        pub unsafe extern "sysv64" fn shares(out: *mut u64, v: u64) {
            let own: shared<[u64; 1]>;
            mov([own], v);
            mov(v, [own]);
            lock.add([out], v);
        }

        /// Records the addresses of its block's two variables of shared memory, two words a thread, in `out`.
        pub unsafe extern "sysv64" fn addresses(out: *mut usize) {
            let page: shared<[u8; 100], 4096>;
            let small: shared<[u32; 3]>;
            let (at, p): (gpr, gpr);
            mov(at, ctaid.x);
            imul(at, ntid.x);
            add(at, tid.x);
            shl(at, 1);
            lea(p, [page]);
            mov([out + at * 8], p);
            lea(p, [small]);
            mov([out + at * 8 + 8], p);
        }
    }

    /// `neighbours` on a grid of `blocks` blocks of `threads` threads, `rounds` times: every thread reads the word that
    /// its neighbour wrote that round, each time.
    fn neighbours(blocks: usize, threads: usize, rounds: usize) -> Result {
        let (mut words, mut wrong) = (vec![0u64; 2 * blocks * threads], 0u64);
        let grid = kernite_cpu::Grid::new(blocks, threads);
        // SAFETY: two words a thread behind `words` and one behind `wrong`, which the threads reach by locked
        // instructions, and nothing else touches while they run; and the kernel needs nothing of the cpu.
        unsafe { blocks::neighbours(grid, words.as_mut_ptr(), &raw mut wrong, rounds) }?;
        assert_eq!(wrong, 0, "{blocks} blocks of {threads}");
        if let Some(round) = rounds.checked_sub(1) {
            let last = |b: usize, t: usize| words.get((2 * b + round % 2) * threads + t).copied();
            let wrote = (0..blocks).all(|b| (0..threads).all(|t| last(b, t) == Some((round + t) as u64)));
            assert!(wrote, "{blocks} blocks of {threads}: {words:?}");
        }
        Ok(())
    }

    /// `bar.sync(0)` holds each thread until every thread of its block has come: on blocks of 1 to 12 threads, and of
    /// as many as the process runs at once, each thread reads its neighbour's word of every round. Launches of blocks
    /// of 3, 12, 5 and 8 threads one after another run on the same threads, as do grids of many blocks, whose threads
    /// take them. A kernel that names its barrier alone, and one that names shared memory alone, runs on a grid.
    #[test]
    fn bar_sync_waits_for_every_thread_of_the_block() -> Result {
        let most = kernite_cpu::most()?;
        let fits = |threads: &usize| *threads <= most;
        for threads in (1..=12).chain([most]).filter(fits) {
            neighbours(1, threads, 1000)?;
        }
        for threads in [3, 12, 5, 8].into_iter().filter(fits) {
            neighbours(1, threads, 100)?;
        }
        for (blocks, threads) in [(100, 1), (50, 3), (20, 4), (3, 5)] {
            if fits(&threads) {
                neighbours(blocks, threads, 20)?;
            }
        }
        neighbours(1, 2.min(most), 0)?;
        let threads = most.min(4);
        let (mut came, mut seen) = (0u64, 0u64);
        // SAFETY: a word behind each pointer, which the threads reach by locked instructions and loads, and nothing
        // else touches while they run.
        unsafe { blocks::waits(kernite_cpu::Grid::new(1, threads), &raw mut came, &raw mut seen) }?;
        assert_eq!((came, seen), (threads as u64, (threads * threads) as u64));
        let mut out = 0u64;
        // SAFETY: a word behind `out`, which the threads reach by locked instructions.
        unsafe { blocks::shares(kernite_cpu::Grid::new(100, 1), &raw mut out, 3) }?;
        assert_eq!(out, 300);
        Ok(())
    }

    /// Every thread of a block finds each variable of shared memory at the same address, a multiple of what it says;
    /// blocks that run at once have memory apart, no line of 64 bytes in two blocks'; and a block that runs later on
    /// the same threads has the same memory, so a launch has as much as its blocks that run at once need. A launch
    /// that asks for more than the system gives is an error that says so, before any block runs.
    #[test]
    fn blocks_have_shared_memory_apart() -> Result {
        let most = kernite_cpu::most()?;
        for (blocks, threads) in [(1, 1), (1, 4), (2, 2), (3, 4), (100, 2), (100, 1)] {
            if threads > most {
                continue;
            }
            let mut out = vec![0usize; 2 * blocks * threads];
            // SAFETY: two words a thread behind `out`, which nothing else touches while the threads run.
            unsafe { blocks::addresses(kernite_cpu::Grid::new(blocks, threads), out.as_mut_ptr()) }?;
            let mut memory = std::collections::BTreeSet::new();
            for block in out.chunks(2 * threads) {
                let [page, small] = <[usize; 2]>::try_from(block.get(..2).ok_or("no block")?)?;
                assert!(block.chunks(2).all(|t| t == [page, small]), "{blocks} blocks of {threads}: {block:?}");
                assert!(page % 4096 == 0 && small % 4 == 0, "{page:#x} {small:#x}");
                assert!(small >= page + 100 || small + 12 <= page, "{page:#x} {small:#x}");
                memory.insert((page.min(small), (page + 100).max(small + 12)));
            }
            assert!(memory.len() <= (most / threads).max(1), "{blocks} blocks of {threads}: {memory:?}");
            if blocks * threads <= most {
                assert_eq!(memory.len(), blocks, "{blocks} blocks of {threads}: {memory:?}");
            }
            let lines: Vec<(usize, usize)> = memory.iter().map(|&(from, to)| (from / 64, (to - 1) / 64)).collect();
            assert!(lines.windows(2).all(|w| w[0].1 < w[1].0), "{blocks} blocks of {threads}: {lines:?}");
        }
        let mut out = [0usize; 2];
        let grid = kernite_cpu::Grid::new(1, 1).with_shared(usize::MAX / 2);
        // SAFETY: two words behind `out`; the launch refuses the grid, so no thread runs.
        let refused = unsafe { blocks::addresses(grid, out.as_mut_ptr()) };
        let given = usize::MAX / 2;
        assert_eq!(
            refused.err().ok_or("addresses gave Ok")?.message,
            format!(
                "each block has {} bytes of shared memory, the kernel's 4096 and the launch's {given}, and 1 run at \
                 once: more than the system gives",
                4096 + given
            )
        );
        assert_eq!(out, [0, 0]);
        Ok(())
    }

    /// A kernel for the tests alone, whose threads wait for each other.
    #[kernite_macros::kernels]
    mod framed {
        /// Each thread writes `t + 1` to the first word of a frame of 192 KB, and `t + 2` to the
        /// last; waits for the others; and stores the sum of the two words it reads back in
        /// `out[t]`, `t` its index in the grid, of one block.
        pub unsafe extern "sysv64" fn framed(out: *mut u64) {
            let words: local<[u64; 24576]>;
            let (t, v): (gpr, gpr);
            mov(t, tid.x);
            lea(v, [t + 1]);
            mov([words], v);
            lea(v, [t + 2]);
            mov([words + 8 * 24575], v);
            bar.sync(0);
            mov(v, [words]);
            add(v, [words + 8 * 24575]);
            mov([out + t * 8], v);
        }
    }

    /// A frame past the end of a thread's stack faults at the guard page below the stack, which
    /// Rust reports as the overflow it is, since the prologue touches the frame a page at a
    /// time: a frame taken at once would reach past the guard page, into memory of another's
    /// or none. The test runs itself again in a process of its own, which the overflow aborts.
    #[test]
    fn a_frame_past_the_end_of_the_stack_faults_at_its_guard_page() -> Result {
        if std::env::var_os("MY_APP_DEEP").is_some() {
            let thread = std::thread::Builder::new().name("deep".into()).stack_size(64 << 10);
            thread.spawn(|| deep::deep())?.join().map_err(|_| "the deep thread panicked")?;
            return Ok(());
        }
        let out = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "tests::a_frame_past_the_end_of_the_stack_faults_at_its_guard_page", "--nocapture"])
            .env("MY_APP_DEEP", "1")
            .output()?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let overflowed = stderr.contains("thread 'deep'") && stderr.contains("has overflowed its stack");
        assert!(!out.status.success() && overflowed, "{stderr}");
        Ok(())
    }

    /// Kernels of a grid for the tests alone, which take arrays and slices as the safe ones do, but are `unsafe`.
    #[kernite_macros::kernels]
    mod given {
        /// `y[t] = a[1] + x[t]` for thread `t` of a block, below `y.len`.
        pub unsafe extern "sysv64" fn plus(a: &[u64; 2], x: &[u64], y: &mut [u64]) {
            let (t, v): (gpr, gpr);
            mov(t, tid.x);
            cmp(t, y.len);
            jae(done);
            mov(v, [a + 8]);
            add(v, [x + t * 8]);
            mov([y + t * 8], v);
            label(done);
        }

        /// `y[t] = x[t]` for thread `t` of a block, below `y.len`, then waits for the rest of the block.
        pub unsafe extern "sysv64" fn copy(x: &[u64], y: &mut [u64]) {
            let (t, v): (gpr, gpr);
            mov(t, tid.x);
            cmp(t, y.len);
            jae(done);
            mov(v, [x + t * 8]);
            mov([y + t * 8], v);
            label(done);
            bar.sync(0);
        }
    }

    #[test]
    fn an_unsafe_kernel_of_a_grid_takes_arrays_and_slices() -> Result {
        let (x, mut y) = ([1, 2, 3], [0; 3]);
        // SAFETY: each block's thread 0, the only one, writes `y[0]` alone, and `x` is as long as `y`.
        unsafe { given::plus(kernite_cpu::Grid::new(1, 1), &[10, 20], &x, &mut y) }?;
        assert_eq!(y, [21, 0, 0]);
        // SAFETY: each thread reaches its own element, below `y.len`, and `x` is as long as `y`.
        unsafe { given::copy(kernite_cpu::Grid::new(1, 1), &x, &mut y) }?;
        assert_eq!(y, [1, 0, 0]);
        Ok(())
    }

    /// Kernels for the tests alone, which compare and exchange.
    #[kernite_macros::kernels]
    mod exchange {
        /// Gives back the number `state` holds, and adds 1 to it in one atomic step, as a pool takes work: it loads
        /// the number, and `lock.cmpxchg` replaces it with the next unless another thread has, where it goes round
        /// with the number it found.
        pub unsafe extern "sysv64" fn take(state: *mut u64) -> u64 {
            let (old, new): (gpr, gpr);
            mov(old, [state]);
            label(again);
            lea(new, [old + 1]);
            lock.cmpxchg([state], new, old);
            jne(again);
            ret(old);
        }

        /// `take` with a call between the load and the `lock.cmpxchg`, which changes `rax`, so that `old` waits in
        /// another register and moves to `rax` for the `lock.cmpxchg`, and back.
        pub unsafe extern "sysv64" fn take_after_a_call(state: *mut u64) -> u64 {
            let (old, new): (gpr, gpr);
            mov(old, [state]);
            call(writes_rax);
            label(again);
            lea(new, [old + 1]);
            lock.cmpxchg([state], new, old);
            jne(again);
            ret(old);
        }

        /// Changes `rax`.
        pub extern "sysv64" fn writes_rax() {
            let t: gpr;
            mov(t, 1);
            add(t, t);
        }

        /// `lock.cmpxchg` of the byte at `p`: it holds `new` after if it held `old` before, and `old` gives back what
        /// it held. Only the low byte of `old` and of `new` is read.
        pub unsafe extern "sysv64" fn lock8(p: *mut u64, old: u64, new: u64) -> u64 {
            lock.cmpxchg(byte[p], new.r8, old.r8);
            ret(old);
        }

        /// `lock8` of the two bytes at `p`.
        pub unsafe extern "sysv64" fn lock16(p: *mut u64, old: u64, new: u64) -> u64 {
            lock.cmpxchg(word[p], new.r16, old.r16);
            ret(old);
        }

        /// `lock8` of the four bytes at `p`.
        pub unsafe extern "sysv64" fn lock32(p: *mut u64, old: u64, new: u64) -> u64 {
            lock.cmpxchg(dword[p], new.r32, old.r32);
            ret(old);
        }

        /// `lock8` of the eight bytes at `p`.
        pub unsafe extern "sysv64" fn lock64(p: *mut u64, old: u64, new: u64) -> u64 {
            lock.cmpxchg([p], new, old);
            ret(old);
        }

        /// `cmpxchg` of the low byte of the register `cell`, which is stored at `out` after, and `old` gives back what
        /// it held.
        pub unsafe extern "sysv64" fn reg8(out: *mut u64, cell: u64, old: u64, new: u64) -> u64 {
            cmpxchg(cell.r8, new.r8, old.r8);
            mov([out], cell);
            ret(old);
        }

        /// `reg8` of the low two bytes.
        pub unsafe extern "sysv64" fn reg16(out: *mut u64, cell: u64, old: u64, new: u64) -> u64 {
            cmpxchg(cell.r16, new.r16, old.r16);
            mov([out], cell);
            ret(old);
        }

        /// `reg8` of the low four bytes.
        pub unsafe extern "sysv64" fn reg32(out: *mut u64, cell: u64, old: u64, new: u64) -> u64 {
            cmpxchg(cell.r32, new.r32, old.r32);
            mov([out], cell);
            ret(old);
        }

        /// `reg8` of all eight.
        pub unsafe extern "sysv64" fn reg64(out: *mut u64, cell: u64, old: u64, new: u64) -> u64 {
            cmpxchg(cell, new, old);
            mov([out], cell);
            ret(old);
        }

        /// `take` of a pair of numbers at `state`, 16 bytes at a multiple of 16: it adds 1 to each in one atomic
        /// step, and gives back the low one it took. `lock.cmpxchg16b` replaces the pair unless another thread has,
        /// where it goes round with the pair it found.
        pub unsafe extern "sysv64" fn take_pair(state: *mut u64) -> u64 {
            let (old_high, old_low, new_high, new_low): (gpr, gpr, gpr, gpr);
            mov(old_low, [state]);
            mov(old_high, [state + 8]);
            label(again);
            lea(new_low, [old_low + 1]);
            lea(new_high, [old_high + 1]);
            lock.cmpxchg16b([state], new_high, new_low, old_high, old_low);
            jne(again);
            ret(old_low);
        }

        /// `take_pair` with a call between the loads and the `lock.cmpxchg16b`, which changes `rax`, so that the low
        /// half waits in another register and moves to `rax` for the `lock.cmpxchg16b`, and back.
        pub unsafe extern "sysv64" fn take_pair_after_a_call(state: *mut u64) -> u64 {
            let (old_high, old_low, new_high, new_low): (gpr, gpr, gpr, gpr);
            mov(old_low, [state]);
            mov(old_high, [state + 8]);
            call(writes_rax);
            label(again);
            lea(new_low, [old_low + 1]);
            lea(new_high, [old_high + 1]);
            lock.cmpxchg16b([state], new_high, new_low, old_high, old_low);
            jne(again);
            ret(old_low);
        }

        /// `take_pair` while it holds twelve numbers more, those at `more`, and adds their sum to what it gives back.
        /// Those and the halves are more than x86 has registers for, so some of the twelve wait on the stack, and none
        /// is in a register the `lock.cmpxchg16b` names while it runs.
        pub unsafe extern "sysv64" fn take_pair_holding(state: *mut u64, more: *const [u64; 12]) -> u64 {
            let (old_high, old_low, new_high, new_low): (gpr, gpr, gpr, gpr);
            let (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11): (
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
                gpr,
            );
            mov(v0, [more]);
            mov(v1, [more + 8]);
            mov(v2, [more + 16]);
            mov(v3, [more + 24]);
            mov(v4, [more + 32]);
            mov(v5, [more + 40]);
            mov(v6, [more + 48]);
            mov(v7, [more + 56]);
            mov(v8, [more + 64]);
            mov(v9, [more + 72]);
            mov(v10, [more + 80]);
            mov(v11, [more + 88]);
            mov(old_low, [state]);
            mov(old_high, [state + 8]);
            label(again);
            lea(new_low, [old_low + 1]);
            lea(new_high, [old_high + 1]);
            lock.cmpxchg16b([state], new_high, new_low, old_high, old_low);
            jne(again);
            add(old_low, v0);
            add(old_low, v1);
            add(old_low, v2);
            add(old_low, v3);
            add(old_low, v4);
            add(old_low, v5);
            add(old_low, v6);
            add(old_low, v7);
            add(old_low, v8);
            add(old_low, v9);
            add(old_low, v10);
            add(old_low, v11);
            ret(old_low);
        }

        /// `take_pair` of a pair whose halves are alike: it faults if the halves it took are not.
        pub unsafe extern "sysv64" fn take_pair_alike(state: *mut u64) -> u64 {
            let (old_high, old_low, new_high, new_low): (gpr, gpr, gpr, gpr);
            mov(old_low, [state]);
            mov(old_high, [state + 8]);
            label(again);
            lea(new_low, [old_low + 1]);
            lea(new_high, [old_high + 1]);
            lock.cmpxchg16b([state], new_high, new_low, old_high, old_low);
            jne(again);
            cmp(old_high, old_low);
            je(alike);
            ud2();
            label(alike);
            ret(old_low);
        }

        /// `cmpxchg8b` of the 8 bytes at `p`, which compares them with the low halves of `old_high` and `old_low` and
        /// holds those of `new_high` and `new_low` after, where they are equal. What it leaves in the gprs of
        /// `old_high` and `old_low` is stored at `out`, the high one first.
        pub unsafe extern "sysv64" fn exchange8(
            p: *mut u64,
            old_high: u64,
            old_low: u64,
            new_high: u64,
            new_low: u64,
            out: *mut [u64; 2],
        ) {
            cmpxchg8b([p], new_high.r32, new_low.r32, old_high.r32, old_low.r32);
            mov([out], old_high);
            mov([out + 8], old_low);
        }
    }

    /// Counters at a multiple of 16 bytes, as `lock.cmpxchg16b` reaches a pair of them.
    #[repr(C, align(16))]
    struct Aligned<const N: usize>([AtomicU64; N]);

    /// `threads` threads each take `each` numbers from the counters `state`, which start at 0, by `take`: the counters
    /// after, and how many times each number below `threads * each` was taken.
    fn taken<const N: usize>(
        take: unsafe extern "sysv64" fn(*mut u64) -> u64,
        state: &Aligned<N>,
        threads: usize,
        each: usize,
    ) -> Result<([u64; N], Vec<u8>)> {
        let taken: Vec<Vec<u64>> = std::thread::scope(|s| {
            let spawned: Vec<_> = (0..threads)
                .map(|_| {
                    s.spawn(|| {
                        // SAFETY: the counters are as many `u64`s as `take` reaches, at a multiple of 16 bytes, that
                        // live past the scope, which every thread changes only through `take`, in atomic steps.
                        (0..each).map(|_| unsafe { take(state.0.as_ptr().cast_mut().cast()) }).collect::<Vec<u64>>()
                    })
                })
                .collect();
            spawned.into_iter().map(|t| t.join().map_err(|_| "a thread panicked")).collect::<Result<_, _>>()
        })?;
        let mut times = vec![0u8; threads * each];
        for number in taken.into_iter().flatten() {
            let slot = times.get_mut(number as usize).ok_or_else(|| format!("{number} is past the end"))?;
            *slot = slot.saturating_add(1);
        }
        Ok((state.0.each_ref().map(|counter| counter.load(Ordering::SeqCst)), times))
    }

    /// 12 threads take 1 000 000 numbers each from one counter, and the counter ends at 12 000 000 and each number
    /// below it was taken once: no two took one, and none was skipped, as `lock.cmpxchg` takes the next number only
    /// where the counter still holds the one that was loaded, and goes round with the new one where it does not. So
    /// with a call between the load and the `lock.cmpxchg`, which moves the number to `rax` and back.
    #[test]
    fn twelve_threads_take_each_number_once() -> Result {
        for take in [exchange::take, exchange::take_after_a_call] {
            let (end, times) = taken(take, &Aligned([AtomicU64::new(0)]), 12, 1_000_000)?;
            assert_eq!(end, [12_000_000]);
            assert!(times.iter().all(|&n| n == 1), "a number was taken twice or never");
        }
        Ok(())
    }

    /// 12 threads take 1 000 000 pairs of numbers each from one pair of counters at a multiple of 16 bytes, by
    /// `lock.cmpxchg16b`: both end at 12 000 000, each number below it was taken once, and the halves each take took
    /// were alike, which `take_pair_alike` faults on otherwise. So with a call between the loads and the
    /// `lock.cmpxchg16b`.
    #[test]
    fn twelve_threads_take_each_pair_once() -> Result {
        if !std::arch::is_x86_feature_detected!("cmpxchg16b") {
            eprintln!("this CPU has no `cmpxchg16b`: skipped");
            return Ok(());
        }
        for take in [exchange::take_pair, exchange::take_pair_after_a_call, exchange::take_pair_alike] {
            let state = Aligned([AtomicU64::new(0), AtomicU64::new(0)]);
            let (end, times) = taken(take, &state, 12, 1_000_000)?;
            assert_eq!(end, [12_000_000; 2]);
            assert!(times.iter().all(|&n| n == 1), "a pair was taken twice or never");
        }
        Ok(())
    }

    /// A take of a pair that holds twelve numbers across its `lock.cmpxchg16b`, more than x86 has registers for, takes
    /// the pair and adds the twelve as it found them.
    #[test]
    fn a_take_of_a_pair_keeps_what_it_holds() {
        if !std::arch::is_x86_feature_detected!("cmpxchg16b") {
            eprintln!("this CPU has no `cmpxchg16b`: skipped");
            return;
        }
        let state = Aligned([AtomicU64::new(7), AtomicU64::new(9)]);
        let more: [u64; 12] = std::array::from_fn(|i| 100 << i);
        // SAFETY: the pair is 16 bytes at a multiple of 16, which this thread alone reaches, and `more` twelve `u64`s.
        let got = unsafe { exchange::take_pair_holding(state.0.as_ptr().cast_mut().cast(), &more) };
        assert_eq!(got, 7 + more.iter().sum::<u64>());
        assert_eq!(state.0.each_ref().map(|half| half.load(Ordering::SeqCst)), [8, 10]);
    }

    /// `cmpxchg8b` compares the 8 bytes at `p` with `old_high:old_low`, the low halves of their gprs: equal, the bytes
    /// hold `new_high:new_low` after, and the gprs it compared with are as they were, upper halves too; unequal, they
    /// are as they were, and each gpr holds the half of them, its upper half cleared.
    #[test]
    fn cmpxchg8b_leaves_what_x86_does_in_the_gprs_it_compares_with() {
        let high = 0xAAAA_AAAA_0000_0000u64;
        let (new_high, new_low) = (high | 0x6666_6666, high | 0x5555_5555);
        for (old, equal) in [([0x2222_2222, 0x1111_1111], true), ([0x2222_2222, 0x1111_1110], false)] {
            let mut held = 0x2222_2222_1111_1111u64;
            let mut out = [0; 2];
            let old = old.map(|half: u64| high | half);
            // SAFETY: `held` is 8 bytes to read and write, and `out` two `u64`s to write.
            unsafe { exchange::exchange8(&mut held, old[0], old[1], new_high, new_low, &mut out) };
            let want =
                if equal { (0x6666_6666_5555_5555, old) } else { (0x2222_2222_1111_1111, [0x2222_2222, 0x1111_1111]) };
            assert_eq!((held, out), want, "equal: {equal}");
        }
    }

    /// Each width of `lock.cmpxchg` of memory and of `cmpxchg` of a register compares as many bits as it is written
    /// at, `al`, `ax`, `eax` or `rax` with it, and no more: where it holds `old` it holds `new` after, and where not it
    /// is as it was; and `old` is what it held. The bits past the width, of memory, are as they were, and of a register
    /// of 8 or 16 bits too. A register of 32 bits is given none: where the compare finds it unequal, Intel's manual
    /// clears them and AMD's CPUs keep them.
    #[test]
    fn cmpxchg_compares_as_many_bits_as_it_is_written_at() {
        type Memory = unsafe extern "sysv64" fn(*mut u64, u64, u64) -> u64;
        type Register = unsafe extern "sysv64" fn(*mut u64, u64, u64, u64) -> u64;
        // Each width's mask of the bits it reaches, and the kernels that compare at it.
        let widths: [(u64, Memory, Register); 4] = [
            (0xFF, exchange::lock8, exchange::reg8),
            (0xFFFF, exchange::lock16, exchange::reg16),
            (0xFFFF_FFFF, exchange::lock32, exchange::reg32),
            (u64::MAX, exchange::lock64, exchange::reg64),
        ];
        // Bits past the width, which no compare of it reads and no write of it changes.
        let pad = 0xA5A5_A5A5_A5A5_A5A5u64;
        for (mask, lock, reg) in widths {
            let (held, new) = (0x0123_4567_89AB_CDEF & mask, 0xFEDC_BA98_7654_3210 & mask);
            // `old`: what is held, as it is in the bits that are compared and no other, then one bit off in the lowest
            // of them, and in the highest.
            let top = mask ^ (mask >> 1);
            for (old, equal) in [(held, true), (held | !mask, true), (held ^ 1, false), (held ^ top, false)] {
                let mut cell = pad & !mask | held;
                // SAFETY: `cell` is a `u64` there to read and write, and x86 is little-endian, so the bytes the kernel
                // reaches are the low ones of it.
                let got = unsafe { lock(&mut cell, old, new) };
                let want = pad & !mask | if equal { new } else { held };
                assert_eq!((cell, got & mask), (want, held), "memory of {mask:#x}, old {old:#x}");
                // The register a kernel compares is `cell`, with bits past its width where the CPUs agree on what
                // becomes of them: of 8 and of 16 bits.
                let cell = if mask < 0xFFFF_FFFF { pad & !mask | held } else { held };
                let mut out = 0;
                // SAFETY: `out` is a `u64` there to write.
                let got = unsafe { reg(&mut out, cell, old, new) };
                let want = cell & !mask | if equal { new } else { held };
                assert_eq!((out, got & mask), (want, held), "register of {mask:#x}, old {old:#x}");
            }
        }
    }

    /// The GPU, and its kernels; on a machine with none, `None`, and the test is skipped.
    fn cuda() -> Result<Option<(Cuda, gpu::Kernels)>> {
        let Some(cuda) = first_gpu()? else { return Ok(None) };
        let kernels = gpu::Kernels::load(&cuda)?;
        Ok(Some((cuda, kernels)))
    }

    /// What `block_sums` does to each run, a power of two long, in its order: each float of
    /// the lower half added to the one as far into the upper, then the same of what that
    /// leaves.
    fn tree(run: &[f32]) -> f32 {
        let mut tile = run.to_vec();
        let mut half = tile.len() / 2;
        while half > 0 {
            for t in 0..half {
                tile[t] += tile[t + half];
            }
            half /= 2;
        }
        tile[0]
    }

    #[test]
    fn block_sums_is_its_tree_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        for runs in [0, 1, 2, 37] {
            let x = floats(1024 * runs, runs as u32 + 7);
            let sums = |run: usize| x.chunks(run).map(|run| tree(run).to_bits()).collect::<Vec<_>>();
            let bits = |got: Vec<f32>| got.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(super::block_sums::<256>(&cuda, &kernels, &x)?), sums(256), "{runs} runs of 1024");
            assert_eq!(bits(super::block_sums::<1024>(&cuda, &kernels, &x)?), sums(1024), "{runs} runs of 1024");
        }
        Ok(())
    }

    #[test]
    fn reverse_runs_reverses_each_run() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        // A run of 1024 is as many threads as a block has, and 4 KB of shared memory.
        for (n, run) in [(12, 3), (1024, 1), (4096, 1024), (1000, 40)] {
            let mut x: Vec<f32> = Vec::from_fn(n, |i| i as f32);
            let want: Vec<f32> = x.chunks(run).flat_map(|r| r.iter().rev().copied()).collect();
            super::reverse_runs(&cuda, &kernels, &mut x, run)?;
            assert_eq!(x, want, "{n} floats in runs of {run}");
        }
        Ok(())
    }

    /// `scale_f16` on every `f16` against the product in `f32`, which is exact, rounded to an
    /// `f16` once as `mul.rn.f16` rounds it.
    #[test]
    fn scale_f16_rounds_the_product_once() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        for a in [3.0, -0.1, 1.0e-3, 600.0] {
            let a = f16::from_f32(a);
            let mut x: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
            let want: Vec<f16> = x.iter().map(|x| f16::from_f32(x.to_f32() * a.to_f32())).collect();
            super::scale_f16(&cuda, &kernels, a, &mut x)?;
            for (bits, (got, want)) in (0..=u16::MAX).zip(x.iter().zip(&want)) {
                match want.to_f32().is_nan() {
                    true => assert!(got.to_f32().is_nan(), "{bits:#06x} times {a}"),
                    false => assert_eq!(got.to_bits(), want.to_bits(), "{bits:#06x} times {a}"),
                }
            }
        }
        Ok(())
    }

    /// `gcds` on the GPU against Euclid's algorithm in Rust, on `gcd_pairs`.
    #[test]
    fn gcds_are_euclids() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        let (a, b, want) = gcd_pairs();
        assert_eq!(super::gcds(&cuda, &kernels, &a, &b)?, want);
        Ok(())
    }

    /// `gcds` on two places of the cpu and on the GPU, in one graph, against Euclid's algorithm in Rust: on
    /// `gcd_pairs`, twice at the same places, and on so few pairs that a place has none.
    #[test]
    fn gcds_at_once_are_euclids() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        let cpus = kernite_cpu::cpus()?;
        let mut places = [Cpu::on(&cpus[..1])?, Cpu::on(&cpus[cpus.len() - 1..])?];
        let (a, b, want) = gcd_pairs();
        for pairs in [a.len(), a.len() - 1, 2, 1, 0] {
            let got = super::gcds_at_once(&mut places, &cuda, &kernels, &a[..pairs], &b[..pairs])?;
            assert_eq!(got, want[..pairs], "{pairs} pairs");
        }
        let e = super::gcds_at_once(&mut places, &cuda, &kernels, &a, &b[1..]).err().ok_or("gcds_at_once gave Ok")?;
        assert_eq!(e.to_string(), "a and b differ in length");
        Ok(())
    }

    /// `histogram` against the counts of each bin in Rust, kept on the GPU from one launch to
    /// the next, and from what the host writes.
    #[test]
    fn histogram_keeps_its_counts_from_launch_to_launch() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        let counts = kernels.COUNTS()?;
        assert_eq!(counts.len(), 16);
        assert_eq!(counts.read()?, [0; 16], "zeros until something writes them");
        let mut want = [0u32; 16];
        for (n, seed) in [(1000, 1), (0, 2), (1, 3), (100_000, 4)] {
            let x = words(n, seed);
            for v in &x {
                want[(v >> 28) as usize] += 1;
            }
            super::histogram(&cuda, &kernels, &x)?;
            assert_eq!(counts.read()?, want, "after {n} more integers");
        }
        counts.write(&[7; 16])?;
        super::histogram(&cuda, &kernels, &[0, u32::MAX, u32::MAX])?;
        let mut want = [7; 16];
        want[0] += 1;
        want[15] += 2;
        assert_eq!(counts.read()?, want, "after the host's");
        counts.zero()?;
        assert_eq!(counts.read()?, [0; 16]);
        Ok(())
    }

    /// `weigh` against each float times its weight in Rust, which rounds once as `mul.rn.f32`
    /// does: by the weights the module starts with, and then by those the host writes.
    #[test]
    fn weigh_multiplies_by_the_weights_in_constant_memory() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        let weights = kernels.WEIGHTS()?;
        assert_eq!(weights.read()?, [1.0, 0.5, 0.25, 2.0]);
        for w in [[1.0, 0.5, 0.25, 2.0], [3.0, -0.1, 1.0e-30, 7.5]] {
            weights.write(&w)?;
            for n in [0, 1, 257, 10_000] {
                let mut x = floats(n, n as u32 + 9);
                let want: Vec<u32> = x.iter().enumerate().map(|(i, x)| (x * w[i % 4]).to_bits()).collect();
                super::weigh(&cuda, &kernels, &mut x)?;
                assert_eq!(x.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want, "{n} floats by {w:?}");
            }
        }
        Ok(())
    }

    /// Integers from -8 to 8, as halves, the same for the same seed.
    fn integers(n: usize, seed: u32) -> Vec<f16> {
        floats(n, seed).iter().map(|x| f16::from_f32((x * 8.0).round())).collect()
    }

    /// `matmul` against the product of integers, of which each sum is exact in an `f32` in any
    /// order the tensor cores add: of `k` products of at most 64, less than 2^24 in all.
    #[test]
    fn matmul_is_exact_on_integers() -> Result {
        let Some((cuda, _)) = cuda()? else { return Ok(()) };
        if cuda.sm() < 80 {
            eprintln!("the {} is older than Ampere, sm_80: skipped", cuda.name());
            return Ok(());
        }
        let kernels = ampere::Kernels::load(&cuda)?;
        for (m, n, k) in [(16, 8, 16), (0, 8, 16), (16, 8, 0), (32, 24, 48), (48, 40, 160), (128, 128, 1024)] {
            let (a, bt) = (integers(m * k, (m + k) as u32 + 1), integers(n * k, (n + k) as u32 + 2));
            let want: Vec<f32> = Vec::from_fn(m * n, |ij| {
                let (i, j) = (ij / n, ij % n);
                let sum: i32 = (0..k).map(|l| a[i * k + l].to_f32() as i32 * bt[j * k + l].to_f32() as i32).sum();
                sum as f32
            });
            let got = super::matmul(&cuda, &kernels, &a, &bt, (m, n, k))?;
            assert_eq!(got, want, "{m} by {n} by {k}");
        }
        Ok(())
    }

    /// The GPU, and its kernels whose blocks wait for each other; on a machine with none, or
    /// with one older than Pascal, `sm_60`, `None`, and the test is skipped.
    fn pascal() -> Result<Option<(Cuda, pascal::Kernels)>> {
        let Some((cuda, _)) = cuda()? else { return Ok(None) };
        if cuda.sm() < 60 {
            eprintln!("the {} is older than Pascal, sm_60: skipped", cuda.name());
            return Ok(None);
        }
        let kernels = pascal::Kernels::load(&cuda)?;
        Ok(Some((cuda, kernels)))
    }

    /// What `normalize` computes, in its order: each thread's `K` floats added in order, 0 past
    /// the end, then the sums of a block's threads in a tree, then the blocks' in order from 0,
    /// and each float divided by that.
    fn normalized(x: &[f32]) -> Vec<f32> {
        let k = pascal::K as usize;
        let sum = x
            .chunks(256 * k)
            .map(|block| {
                let at = |j: usize| block.get(j).copied().unwrap_or(0.0);
                let threads: Vec<f32> = Vec::from_fn(256, |t| (1..k).fold(at(t), |s, k| s + at(256 * k + t)));
                tree(&threads)
            })
            .fold(0.0, |s, b| s + b);
        x.iter().map(|v| v / sum).collect()
    }

    /// The end of the error of a cooperative launch of `blocks` blocks, which is more than the
    /// GPU runs at once, `most`.
    fn too_large(e: Box<dyn std::error::Error + Send + Sync>, blocks: u32, most: u32) -> Result {
        let e = e.downcast::<kernite_cuda::Error>().map_err(|e| format!("`{e}` is no error of the driver's"))?;
        assert!(e.message.starts_with("CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720): "), "{e}");
        assert!(
            e.message.ends_with(&format!(": the grid has {blocks} blocks, and the GPU runs {most} of these at once")),
            "{e}"
        );
        Ok(())
    }

    /// `normalize` against [`normalized`], bit for bit, each time of ten: of a float, of a block
    /// and a float more, and of as many as the GPU holds at once, so that a block that went on
    /// before the others had written their sums would show; and one more is an error.
    #[test]
    fn normalize_is_its_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = pascal()? else { return Ok(()) };
        let most = kernels.normalize_blocks(256, 0)?;
        let all = (most * 256 * pascal::K) as usize;
        for n in [1, 1023, 1025, 10_000, all] {
            // In [0.5, 1.5), so that the sum is far from 0.
            let x: Vec<f32> = floats(n, n as u32 + 11).iter().map(|x| x / 2.0 + 1.0).collect();
            let want: Vec<u32> = normalized(&x).iter().map(|v| v.to_bits()).collect();
            for _ in 0..10 {
                let mut got = x.clone();
                super::normalize(&cuda, &kernels, &mut got)?;
                assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "{n} floats");
            }
        }
        too_large(
            super::normalize(&cuda, &kernels, &mut vec![1.0; all + 1]).err().ok_or("normalize gave Ok")?,
            most + 1,
            most,
        )
    }

    /// What `diffuse` computes, a step at a time, in its order.
    fn diffused(x: &[f32], steps: u32) -> Vec<f32> {
        let mut x = x.to_vec();
        for _ in 0..steps {
            x = Vec::from_fn(x.len(), |i| {
                let v = x[i];
                let (l, r) = (if i > 0 { x[i - 1] } else { v }, x.get(i + 1).copied().unwrap_or(v));
                v + (l - v) * 0.25 + (r - v) * 0.25
            });
        }
        x
    }

    /// `diffuse` against [`diffused`], bit for bit: of a float, of a block and a float more,
    /// and of as many as the GPU holds at once over a thousand steps, each a wait of the grid,
    /// so that a thread that read a neighbour of another step would show; and one more is an
    /// error.
    #[test]
    fn diffuse_is_its_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = pascal()? else { return Ok(()) };
        let most = kernels.diffuse_blocks(256, 0)?;
        let all = (most * 256) as usize;
        for (n, steps) in [(1, 3), (2, 1), (257, 2), (1000, 0), (all, 1000)] {
            let x = floats(n, n as u32 + 13);
            let want: Vec<u32> = diffused(&x, steps).iter().map(|v| v.to_bits()).collect();
            let mut got = x.clone();
            super::diffuse(&cuda, &kernels, &mut got, steps)?;
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "{n} floats, {steps} steps");
        }
        too_large(
            super::diffuse(&cuda, &kernels, &mut vec![0.0; all + 1], 1).err().ok_or("diffuse gave Ok")?,
            most + 1,
            most,
        )
    }

    /// How many threads the cpu tests run on at most: four, or as many as the process runs at
    /// once if fewer, since `cargo test` runs tests beside each other and each thread spins at
    /// a barrier.
    fn threads() -> Result<usize> {
        Ok(kernite_cpu::most()?.min(4))
    }

    /// The error of a block of more threads than the process runs at once.
    fn too_many(e: Box<dyn std::error::Error + Send + Sync>) -> Result {
        let e = e.downcast::<kernite_cpu::Error>().map_err(|e| format!("`{e}` is no error of a launch"))?;
        let most = kernite_cpu::most()?;
        assert_eq!(
            e.message,
            format!(
                "each block has {} threads, and the process runs {most} at once: the CPUs the caller's thread may run \
                 on, or fewer where a cgroup limits the process to fewer",
                most + 1
            )
        );
        Ok(())
    }

    /// The cpu's `scale_blocks`, which runs on a grid, against a scalar loop, bit for bit: of no float, of one, of a
    /// block's floats and one more, and of a million, the last block partial, on the threads the system places and on
    /// threads placed on the first CPUs the caller's thread may run on. A grid of no blocks runs nothing.
    #[test]
    fn scale_on_blocks_is_its_reference_bit_for_bit() -> Result {
        super::supported()?;
        let cpus = kernite_cpu::cpus()?;
        let placed = &cpus[..threads()?];
        for n in [0, 1, 1024, 1025, 1_000_000] {
            let x = floats(n, n as u32 + 17);
            let want: Vec<u32> = x.iter().map(|x| (x * 1.7).to_bits()).collect();
            for on in [None, Some(placed)] {
                let mut got = x.clone();
                super::scale_on_blocks(&mut got, 1.7, on)?;
                assert_eq!(bits(&got), want, "{n} floats, on {on:?}");
            }
        }
        let mut x = floats(2048, 3);
        let before = bits(&x);
        // SAFETY: a grid of no blocks runs no kernel, and `x` is as long as it says.
        unsafe { super::kernels::scale_blocks(kernite_cpu::Grid::new(0, 1), x.as_mut_ptr(), x.len(), 2.0) }?;
        assert_eq!(bits(&x), before);
        Ok(())
    }

    #[test]
    fn saxpy_on_a_grid_is_its_reference_bit_for_bit() -> Result {
        super::supported()?;
        // SAFETY: `supported` found AVX2, which is AVX and more, and `saxpy_against_its_reference` needs AVX alone.
        unsafe { saxpy_against_its_reference() }
    }

    /// The cpu's `saxpy` and `stride_saxpy`, safe functions that run on a grid, against a scalar loop, bit for bit: of
    /// no float, of one, of three and of thousands, on blocks of one thread and of as many as the test has;
    /// `stride_saxpy` by more threads than floats too, some of which take none, and by fewer. A launch whose `x` is
    /// shorter than `y`, and one of blocks along y, are each an error that says so, and no thread runs. In a function
    /// that has AVX, which `saxpy` needs: each is a call of a safe function.
    #[target_feature(enable = "avx")]
    fn saxpy_against_its_reference() -> Result {
        let a = 1.7;
        for n in [0, 1, 3, 1000, 4097] {
            let (x, y) = (floats(n, n as u32 + 5), floats(n, n as u32 + 6));
            let want: Vec<u32> = x.iter().zip(&y).map(|(x, y)| (a * x + y).to_bits()).collect();
            for threads in [1, threads()?] {
                let mut got = y.clone();
                super::kernels::saxpy(kernite_cpu::Grid::new(n.div_ceil(threads), threads), &x, &mut got, a)?;
                assert_eq!(bits(&got), want, "{n} floats, blocks of {threads}");
                for blocks in [1, 7] {
                    let mut got = y.clone();
                    super::kernels::stride_saxpy(kernite_cpu::Grid::new(blocks, threads), &x, &mut got, a)?;
                    assert_eq!(bits(&got), want, "{n} floats, {blocks} blocks of {threads}");
                }
            }
        }
        let (x, mut y) = (floats(3, 1), floats(4, 2));
        let before = bits(&y);
        let short = super::kernels::saxpy(kernite_cpu::Grid::new(4, 1), &x, &mut y, a).map_err(|e| e.message);
        let said = "`saxpy` is safe on this launch only if `x.len() >= y.len()`, so that each element it reaches of \
                    `x` is inside it, and that does not hold: `x.len()` is 3, `y.len()` is 4";
        assert_eq!(short, Err(said.to_string()));
        let mut along_y = kernite_cpu::Grid::new(1, 1);
        along_y.blocks = [1, 4, 1];
        let along = super::kernels::saxpy(along_y, &floats(4, 1), &mut y, a).map_err(|e| e.message);
        let said = "`saxpy` is safe on a grid that runs along x alone, for kernite proves that its threads reach \
                    memory apart by their index along x: the grid has 4 blocks along y";
        assert_eq!(along, Err(said.to_string()));
        assert_eq!(bits(&y), before);
        Ok(())
    }

    #[test]
    fn matrices_on_a_grid_are_their_references_bit_for_bit() -> Result {
        super::supported()?;
        // SAFETY: `supported` found AVX2, which is AVX and more, and `matrices_against_their_references` needs AVX
        // alone.
        unsafe { matrices_against_their_references() }
    }

    /// The cpu's `add_matrix` and `scale_volume`, safe functions on a grid that runs along x, y and z, against scalar
    /// loops, bit for bit: of no element, of one and of several, by grids that cover them, with threads past the last
    /// column and row, and by blocks of one thread and of more. A matrix shorter than its other, and a grid along z
    /// for the kernel that has none, are each an error that says so, and no thread runs.
    #[target_feature(enable = "avx")]
    fn matrices_against_their_references() -> Result {
        let a = 1.7;
        let block = threads()?.min(2);
        for (planes, rows, cols) in [(1, 0, 0), (1, 1, 1), (1, 5, 7), (3, 4, 9), (2, 11, 1)] {
            let n = planes * rows * cols;
            let (x, y) = (floats(n, n as u32 + 7), floats(n, n as u32 + 8));
            let sum: Vec<u32> = x.iter().zip(&y).map(|(x, y)| (x + y).to_bits()).collect();
            let scaled: Vec<u32> = y.iter().map(|y| (a * y).to_bits()).collect();
            for (across, down) in [(1, 1), (block, 1), (1, block)] {
                // A thread past the last column and row of each, which does nothing.
                let blocks = [cols.div_ceil(across) + 1, rows.div_ceil(down) + 1, planes];
                if planes == 1 {
                    let mut got = y.clone();
                    super::kernels::add_matrix(super::volume(blocks, [across, down, 1]), &x, &mut got, cols)?;
                    assert_eq!(bits(&got), sum, "{rows} rows of {cols}, blocks of {across} by {down}");
                }
                let mut got = y.clone();
                super::kernels::scale_volume(super::volume(blocks, [across, down, 1]), &mut got, rows, cols, a)?;
                assert_eq!(
                    bits(&got),
                    scaled,
                    "{planes} planes of {rows} rows of {cols}, blocks of {across} by {down}"
                );
            }
        }
        let (x, mut y) = (floats(3, 1), floats(4, 2));
        let before = bits(&y);
        let short = super::kernels::add_matrix(super::volume([2, 2, 1], [1, 1, 1]), &x, &mut y, 2);
        let said = "`add_matrix` is safe on this launch only if `x.len() >= y.len()`, so that each element it reaches \
                    of `x` is inside it, and that does not hold: `x.len()` is 3, `y.len()` is 4";
        assert_eq!(short.map_err(|e| e.message), Err(said.to_string()));
        let along = super::kernels::add_matrix(super::volume([1, 1, 3], [1, 1, 1]), &floats(4, 1), &mut y, 2);
        let said = "`add_matrix` is safe on a grid that runs along x and y alone, for kernite proves that its threads \
                    reach memory apart by their index along x and y: the grid has 3 blocks along z";
        assert_eq!(along.map_err(|e| e.message), Err(said.to_string()));
        assert_eq!(bits(&y), before);
        Ok(())
    }

    /// The numbers of threads in `counts` that the process runs at once.
    fn at_most(counts: &[usize]) -> Result<Vec<usize>> {
        let most = kernite_cpu::most()?;
        Ok(counts.iter().copied().filter(|&threads| threads <= most).collect())
    }

    /// The cpu's `sum_blocks` against a scalar loop that adds in its order, bit for bit, on blocks of 1, 2, 4 and 8
    /// threads: of no float, of one, of a block's floats and one more, and of a million, on a grid the system places
    /// and on one placed on the first CPUs the caller's thread may run on.
    #[test]
    fn sum_on_blocks_is_its_reference_bit_for_bit() -> Result {
        super::supported()?;
        let cpus = kernite_cpu::cpus()?;
        for threads in at_most(&[1, 2, 4, 8])? {
            for n in [0, 1, 1024, 1025, 1_000_000] {
                let x = floats(n, n as u32 + 23);
                let part = |block: &[f32], t| block.iter().skip(t).step_by(threads).fold(0.0, |s, v| s + v);
                let sum = |block| (0..threads).fold(0.0, |s, t| s + part(block, t));
                let want: Vec<f32> = x.chunks(1024).map(sum).collect();
                for on in [None, cpus.get(..threads)] {
                    let got = super::sum_on_blocks(&x, threads, on)?;
                    assert_eq!(bits(&got), bits(&want), "{n} floats, {threads} threads, on {on:?}");
                }
            }
        }
        Ok(())
    }

    /// The cpu's `block_sums` against [`tree`], the GPU's reference, and `reverse_runs` against Rust's `reverse`, bit
    /// for bit, on blocks of 1, 2, 4 and 8 threads, and of none, one, five and 10 000 of them.
    #[test]
    fn shared_memory_gives_the_gpus_results_bit_for_bit() -> Result {
        super::supported()?;
        for threads in at_most(&[1, 2, 4, 8])? {
            for blocks in [0, 1, 5, 10_000] {
                let x = floats(256 * blocks, blocks as u32 + 29);
                let want: Vec<f32> = x.chunks(256).map(tree).collect();
                let got = super::tree_on_blocks::<256>(&x, threads)?;
                assert_eq!(bits(&got), bits(&want), "{blocks} blocks of {threads}");
                if blocks < 10 {
                    let x = floats(1024 * blocks, blocks as u32 + 31);
                    let want: Vec<f32> = x.chunks(1024).map(tree).collect();
                    let got = super::tree_on_blocks::<1024>(&x, threads)?;
                    assert_eq!(bits(&got), bits(&want), "{blocks} blocks of {threads}, 1024 floats each");
                }
                let mut got = floats(threads * blocks, blocks as u32 + 37);
                let want: Vec<f32> = got.chunks(threads).flat_map(|run| run.iter().rev().copied()).collect();
                super::reverse_on_blocks(&mut got, threads)?;
                assert_eq!(bits(&got), bits(&want), "{blocks} blocks of {threads}");
            }
        }
        Ok(())
    }

    /// Barriers that a kernel makes of shared memory and `lock.xadd`, of a count, one it arrives at before it waits,
    /// and a `popc` of predicates, on blocks of 2, 4 and 8 threads: no thread reads a word that its thread has not
    /// written, and each count is the one that a scalar loop makes.
    #[test]
    fn a_kernel_makes_other_barriers_of_shared_memory() -> Result {
        super::supported()?;
        let rounds = 1000;
        let want = |blocks: usize, threads: usize| -> Vec<u64> {
            let count = |r: usize| (0..threads).filter(|t| ((t + 1) * (r + 1)) >> 2 & 1 == 1).count();
            vec![(0..rounds).map(|r| ((r + 1) * count(r)) as u64).sum(); blocks * threads]
        };
        let most = kernite_cpu::most()?;
        if most >= 2 {
            assert_eq!(super::on_own_barriers::<1>(3, rounds)?, Ok(want(3, 2)));
        }
        if most >= 4 {
            assert_eq!(super::on_own_barriers::<2>(2, rounds)?, Ok(want(2, 4)));
        }
        if most >= 8 {
            assert_eq!(super::on_own_barriers::<3>(1, rounds)?, Ok(want(1, 8)));
        }
        Ok(())
    }

    /// The cpu's `normalize` against [`normalized`], the GPU's reference, bit for bit, on one
    /// thread to four, each time of ten: of no float and of one, of a chunk and a float less and
    /// more, and of chunks enough that each thread has several, the last partial, so that a
    /// thread that went on before the others had written their sums would show; and a grid of
    /// more threads than the process runs at once is an error, and a grid of no block runs
    /// nothing.
    #[test]
    fn normalize_on_threads_is_the_gpus_reference_bit_for_bit() -> Result {
        super::supported()?;
        for threads in 1..=threads()? {
            for n in [0, 1, 1023, 1024, 1025, 10_000, 41_000] {
                // In [0.5, 1.5), so that the sum is far from 0.
                let x: Vec<f32> = floats(n, n as u32 + 11).iter().map(|x| x / 2.0 + 1.0).collect();
                let want: Vec<u32> = normalized(&x).iter().map(|v| v.to_bits()).collect();
                for _ in 0..10 {
                    let mut got = x.clone();
                    super::normalize_on_threads(&mut got, threads)?;
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want,
                        "{n} floats, {threads} threads"
                    );
                }
            }
        }
        too_many(
            super::normalize_on_threads(&mut [1.0], kernite_cpu::most()? + 1)
                .err()
                .ok_or("normalize_on_threads gave Ok")?,
        )?;
        let (mut x, mut sums, grid) = ([1.0f32], [0.0], kernite_cpu::Grid::new(0, 1));
        // SAFETY: a float behind `x` and one behind `sums`, which nothing else touches; a grid of no block runs no
        // thread.
        unsafe { super::kernels::normalize(grid, x.as_mut_ptr(), sums.as_mut_ptr(), 1) }?;
        assert_eq!((x, sums), ([1.0], [0.0]));
        Ok(())
    }

    /// The cpu's `normalize` on a grid placed on the first CPUs the caller's thread may run on, a thread on
    /// each, against [`normalized`], bit for bit, on one thread to four: the threads wait for each
    /// other at the barrier on CPUs of their own, as they do where the system puts them.
    #[test]
    fn normalize_on_a_placed_grid_is_the_gpus_reference_bit_for_bit() -> Result {
        super::supported()?;
        let cpus = kernite_cpu::cpus()?;
        for threads in 1..=threads()? {
            for n in [1, 1025, 41_000] {
                let x: Vec<f32> = floats(n, n as u32 + 11).iter().map(|x| x / 2.0 + 1.0).collect();
                let want: Vec<u32> = normalized(&x).iter().map(|v| v.to_bits()).collect();
                let (mut got, mut sums) = (x.clone(), vec![0.0; n.div_ceil(1024)]);
                let grid = kernite_cpu::Grid::new(1, threads).on(&cpus[..threads]);
                // SAFETY: `n` floats behind `got` and a float a chunk behind `sums`, which nothing
                // else touches while the threads run, and the cpu has what the kernel needs.
                unsafe { super::kernels::normalize(grid, got.as_mut_ptr(), sums.as_mut_ptr(), n) }?;
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want,
                    "{n} floats, {threads} threads placed"
                );
            }
        }
        Ok(())
    }

    /// A launch of one block whose threads wait and a launch of blocks each can follow the other on the same kept
    /// threads. The cpu's `normalize`, whose threads wait for each other at `bar.sync(0)`, is the GPU's reference bit
    /// for bit only if every thread comes to it, and does so after a launch of 0, 1, 2, 3 and 100 blocks, which leaves
    /// a thread late or not woken, and before one; each block of each launch runs once.
    #[test]
    fn a_launch_that_waits_follows_a_launch_of_blocks_on_the_same_threads_and_the_reverse() -> Result {
        super::supported()?;
        let threads = threads()?;
        // In [0.5, 1.5), so that the sum is far from 0.
        let x: Vec<f32> = floats(10_000, 21).iter().map(|x| x / 2.0 + 1.0).collect();
        let want: Vec<u32> = normalized(&x).iter().map(|v| v.to_bits()).collect();
        let normalize = || -> Result {
            let mut got = x.clone();
            super::normalize_on_threads(&mut got, threads)?;
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "{threads} threads");
            Ok(())
        };
        let blocks = |blocks: usize| -> Result {
            let ran = Arc::new(AtomicU64::new(0));
            let into = Arc::clone(&ran);
            kernite_cpu::launch(kernite_cpu::Grid::new(blocks, 1), move |_| {
                into.fetch_add(1, Ordering::Relaxed);
            })?;
            assert_eq!(ran.load(Ordering::Relaxed), blocks as u64, "blocks that ran");
            Ok(())
        };
        for count in [0, 1, 2, 3, 100] {
            blocks(count)?;
            normalize()?;
            normalize()?;
            blocks(count)?;
        }
        Ok(())
    }

    /// The cpu's `diffuse` against [`diffused`], the GPU's reference, bit for bit, on one thread
    /// to four: of floats fewer than a vector and its neighbours, of a chunk and one more, and
    /// of chunks enough that each thread has several, over a thousand steps, each a wait of the
    /// grid, so that a thread that read a neighbour of another step would show; and a grid of
    /// more threads than the process runs at once is an error.
    #[test]
    fn diffuse_on_threads_is_the_gpus_reference_bit_for_bit() -> Result {
        super::supported()?;
        for threads in 1..=threads()? {
            for (n, steps) in [(1, 3), (2, 1), (9, 2), (10, 3), (17, 4), (1000, 0), (1025, 1), (9000, 1000)] {
                let x = floats(n, n as u32 + 13);
                let want: Vec<u32> = diffused(&x, steps).iter().map(|v| v.to_bits()).collect();
                let mut got = x.clone();
                super::diffuse_on_threads(&mut got, steps as usize, threads)?;
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want,
                    "{n} floats, {steps} steps, {threads} threads"
                );
            }
        }
        too_many(
            super::diffuse_on_threads(&mut [1.0], 1, kernite_cpu::most()? + 1)
                .err()
                .ok_or("diffuse_on_threads gave Ok")?,
        )?;
        Ok(())
    }

    /// A frame of 192 KB is on the stack of the thread the kernel runs on, each of the grid's,
    /// whose own it is, launch after launch on the threads the launches before kept: each reads
    /// back what it wrote, though all wrote before any read.
    #[test]
    fn a_frame_of_192_kb_is_each_threads_own_launch_after_launch() -> Result {
        for threads in 1..=threads()? {
            let want: Vec<u64> = (0..threads as u64).map(|t| 2 * t + 3).collect();
            for launch in 0..50 {
                let mut out = vec![0u64; threads];
                // SAFETY: a word a thread behind `out`, which nothing else touches while the
                // threads run, and the kernel reaches nothing else.
                unsafe { framed::framed(kernite_cpu::Grid::new(1, threads), out.as_mut_ptr()) }?;
                assert_eq!(out, want, "{threads} threads, launch {launch}");
            }
        }
        Ok(())
    }

    /// Launches from two threads at once, one of `normalize` and one of `diffuse`, each wait at
    /// a barrier of their grid's own: each result is the reference's, bit for bit, as when
    /// they launch alone, a hundred times over.
    #[test]
    fn launches_from_two_threads_at_once_wait_at_barriers_of_their_own() -> Result {
        super::supported()?;
        let threads = threads()?.min(2);
        let x = floats(41_000, 17).iter().map(|x| x / 2.0 + 1.0).collect::<Vec<f32>>();
        let heat = floats(9000, 19);
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (normal, spread) = (bits(&normalized(&x)), bits(&diffused(&heat, 50)));
        std::thread::scope(|s| -> Result {
            let normalizing = s.spawn(|| -> Result {
                for _ in 0..100 {
                    let mut got = x.clone();
                    super::normalize_on_threads(&mut got, threads)?;
                    assert_eq!(bits(&got), normal);
                }
                Ok(())
            });
            let diffusing = s.spawn(|| -> Result {
                for _ in 0..100 {
                    let mut got = heat.clone();
                    super::diffuse_on_threads(&mut got, 50, threads)?;
                    assert_eq!(bits(&got), spread);
                }
                Ok(())
            });
            normalizing.join().map_err(|_| "a thread panicked")??;
            diffusing.join().map_err(|_| "a thread panicked")??;
            Ok(())
        })
    }

    /// `saxpy` on the GPU against `f32::mul_add`, which rounds once as `fma.rn.f32` does; on a
    /// machine with no GPU, skipped.
    #[test]
    fn saxpy_is_mul_add_bit_for_bit() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        let kernels = gpu::Kernels::load(&cuda)?;
        for n in [0, 1, 255, 256, 257, 10_000] {
            let (x, mut y) = (floats(n, 3 * n as u32 + 1), floats(n, 3 * n as u32 + 2));
            let want: Vec<u32> = x.iter().zip(&y).map(|(x, y)| 1.5f32.mul_add(*x, *y).to_bits()).collect();
            super::saxpy(&cuda, &kernels, 1.5, &x, &mut y)?;
            assert_eq!(y.iter().map(|y| y.to_bits()).collect::<Vec<_>>(), want, "{n} floats");
        }
        Ok(())
    }

    /// `add_matrices` on the GPU, rows along y, against a loop: of one element, of a row and of more rows and columns
    /// than a block has threads along either; on a machine with no GPU, skipped.
    #[test]
    fn add_matrices_is_its_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        for (rows, cols) in [(1, 1), (1, 100), (3, 64), (9, 130), (130, 5)] {
            let n = rows * cols;
            let (a, b) = (floats(n, 5 * n as u32 + 1), floats(n, 5 * n as u32 + 2));
            let want: Vec<u32> = a.iter().zip(&b).map(|(a, b)| (a + b).to_bits()).collect();
            let got = super::add_matrices(&cuda, &kernels, &a, &b, rows, cols)?;
            assert_eq!(bits(&got), want, "{rows} rows of {cols}");
        }
        // The launcher refuses a grid whose rows would take the index past 32 bits.
        let (a, mut c) = (cuda.upload(&[1.0f32])?, cuda.upload(&[0.0f32])?);
        let mut grid = kernite_cuda::Grid::new(1, 64);
        grid.blocks[1] = 8;
        let said = "cuLaunchKernel: `add_matrices` is safe on this launch only if `cols + 4294967296 >= \
                    grid.threads[0] * grid.blocks[0] + grid.threads[1] * grid.blocks[1] * cols`, so that no number it \
                    works out wraps, and that does not hold: `cols` is 1073741824, `grid.threads[0]` is 64, \
                    `grid.blocks[0]` is 1, `grid.threads[1]` is 1, `grid.blocks[1]` is 8";
        let wraps = kernels.add_matrices(grid, &a, &a, &mut c, 8, 1 << 30);
        assert_eq!(wraps.err().map(|e| e.to_string()), Some(said.to_string()));
        Ok(())
    }

    /// GPU kernels whose launches hold one bound or another.
    #[kernite_macros::kernels]
    mod either_gpu {
        /// `y[i] = i` for each thread `i` below `n`, by way of the word of the block's tile of 64 that is the thread's
        /// own: inside where the block has 64 threads at most, or where `n` is 64 at most.
        pub extern "ptx-kernel" fn tile_then_store(y: *mut u32, n: u32) {
            let tile: shared<[u32; 64]>;
            let (block, size, t, i): (u32, u32, u32, u32);
            mov.u32(block, ctaid.x);
            mov.u32(size, ntid.x);
            mov.u32(t, tid.x);
            mad.lo.u32(i, block, size, t);
            let past: pred;
            setp.ge.u32(past, i, n);
            if past {
                ret();
            }
            let (base, mine, v): (u32, u32, u32);
            mov.u32(base, tile);
            mad.lo.u32(mine, t, 4, base);
            st.shared.u32([mine], i);
            ld.shared.u32(v, [mine]);
            let at: u64;
            mad.wide.u32(at, i, 4, y);
            st.global.u32([at], v);
        }

        /// `y[tid.x] = i` for each thread `i` below `n`: inside where `y` has as many elements as the block has
        /// threads, or as `n` says.
        pub extern "ptx-kernel" fn mark_either(y: *mut u32, n: u32) {
            let (block, size, t, i): (u32, u32, u32, u32);
            mov.u32(block, ctaid.x);
            mov.u32(size, ntid.x);
            mov.u32(t, tid.x);
            mad.lo.u32(i, block, size, t);
            let past: pred;
            setp.ge.u32(past, i, n);
            if past {
                ret();
            }
            let at: u64;
            mad.wide.u32(at, t, 4, y);
            st.global.u32([at], i);
        }
    }

    /// The cpu's `mark_either`.
    #[kernite_macros::kernels]
    mod either_cpu {
        /// `y[tid.x] = 1` for each thread `i` below `n`.
        pub extern "sysv64" fn mark_either(y: &mut [u32], n: usize) {
            let (i, t): (gpr, gpr);
            mov(i, ctaid.x);
            imul(i, ntid.x);
            add(i, tid.x);
            cmp(i, n);
            jae(done);
            mov(t, tid.x);
            mov(dword[y + t * 4], 1);
            label(done);
        }
    }

    /// A launch of a safe kernel is refused only where no bound kernite proved it by holds: the tile's store where
    /// neither the block's threads nor `n` are 64 at most, and `y[tid.x]` where `y` has fewer elements than each. A
    /// launch that holds either runs, and writes what a scalar loop writes. On a machine with no GPU, the GPU's are
    /// skipped.
    #[test]
    fn a_launch_is_refused_only_where_no_bound_holds() -> Result {
        for (threads, n, want) in [(4, 100, [1, 1, 1, 1]), (8, 4, [1, 1, 1, 1]), (3, 2, [1, 1, 0, 0])] {
            let mut y = [0u32; 4];
            either_cpu::mark_either(kernite_cpu::Grid::new(1, threads), &mut y, n)?;
            assert_eq!(y, want, "{threads} threads, n = {n}");
        }
        let mut y = [7u32; 4];
        let refused = either_cpu::mark_either(kernite_cpu::Grid::new(1, 8), &mut y, 100).map_err(|e| e.message);
        let said = "`mark_either` is safe on this launch only if `y.len() >= grid.threads[0]` or `y.len() >= n`, so \
                    that each element it reaches of `y` is inside it, and that does not hold: `y.len()` is 4, \
                    `grid.threads[0]` is 8, `n` is 100";
        assert_eq!(refused, Err(said.to_string()));
        assert_eq!(y, [7; 4]);
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        let kernels = either_gpu::Kernels::load(&cuda)?;
        for (threads, blocks, n) in [(64, 16, 1000), (128, 1, 64), (16, 2, 20)] {
            let mut out = cuda.upload(&vec![u32::MAX; n])?;
            kernels.tile_then_store(Grid::new(blocks, threads), &mut out, n as u32)?;
            let covered = n.min((blocks * threads) as usize);
            let want: Vec<u32> = (0..n).map(|i| if i < covered { i as u32 } else { u32::MAX }).collect();
            assert_eq!(out.read()?, want, "{threads} threads of {blocks} blocks, n = {n}");
        }
        let mut out = cuda.upload(&vec![7; 1000])?;
        let refused = kernels.tile_then_store(Grid::new(1, 128), &mut out, 1000);
        let said = "cuLaunchKernel: `tile_then_store` is safe on this launch only if `64 >= grid.threads[0]` or `64 >= \
                    n`, so that each element it reaches of its shared memory is inside it, and that does not hold: \
                    `grid.threads[0]` is 128, `n` is 1000";
        assert_eq!(refused.err().map(|e| e.to_string()), Some(said.to_string()));
        assert_eq!(out.read()?, vec![7; 1000]);
        let mut out = cuda.upload(&[u32::MAX; 4])?;
        kernels.mark_either(Grid::new(1, 4), &mut out, 100)?;
        assert_eq!(out.read()?, [0, 1, 2, 3]);
        kernels.mark_either(Grid::new(1, 8), &mut out, 4)?;
        assert_eq!(out.read()?, [0, 1, 2, 3]);
        let refused = kernels.mark_either(Grid::new(1, 8), &mut out, 100);
        let said = "cuLaunchKernel: `mark_either` is safe on this launch only if `y.len() >= grid.threads[0]` or \
                    `y.len() >= n`, so that each element it reaches of `y` is inside it, and that does not hold: \
                    `y.len()` is 4, `grid.threads[0]` is 8, `n` is 100";
        assert_eq!(refused.err().map(|e| e.to_string()), Some(said.to_string()));
        Ok(())
    }

    /// `Kernels::load` on the `Cuda` of each GPU, all held at once on this thread, and `saxpy`
    /// launched on each in turn against `f32::mul_add`, twice around, so that each launch follows
    /// one on another GPU. On a machine with one GPU it runs on that one; with none, skipped.
    #[test]
    fn saxpy_is_mul_add_bit_for_bit_on_each_gpu() -> Result {
        let Some(first) = cuda()? else { return Ok(()) };
        let mut gpus = vec![first];
        for index in 1..Cuda::count()? {
            let cuda = Cuda::on(index)?;
            let kernels = gpu::Kernels::load(&cuda)?;
            gpus.push((cuda, kernels));
        }
        for round in 0..2 {
            for (index, (cuda, kernels)) in gpus.iter().enumerate() {
                let seed = 10 * round + index as u32;
                let (x, mut y) = (floats(10_000, 3 * seed + 1), floats(10_000, 3 * seed + 2));
                let want: Vec<u32> = x.iter().zip(&y).map(|(x, y)| 1.5f32.mul_add(*x, *y).to_bits()).collect();
                super::saxpy(cuda, kernels, 1.5, &x, &mut y)?;
                assert_eq!(y.iter().map(|y| y.to_bits()).collect::<Vec<_>>(), want, "GPU {index}, round {round}");
            }
        }
        Ok(())
    }

    /// GPU kernels for the tests alone, of nothing past `sm_20`.
    #[kernite_macros::kernels]
    mod oldest {
        /// `y[i] = a * x[i] + y[i]` for each `i < n`, rounded once.
        pub extern "ptx-kernel" fn saxpy(a: f32, x: *const f32, y: *mut f32, n: u32) {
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
            let (at_x, at_y): (u64, u64);
            mad.wide.u32(at_x, i, 4, x);
            mad.wide.u32(at_y, i, 4, y);
            let (xi, yi): (f32, f32);
            ld.global.f32(xi, [at_x]);
            ld.global.f32(yi, [at_y]);
            fma.rn.f32(yi, a, xi, yi);
            st.global.f32([at_y], yi);
        }

        /// Stores `ctaid.x` of the last block, the one whose number is one less than the blocks
        /// along x, in `out[0]`.
        pub unsafe extern "ptx-kernel" fn last(out: *mut u32) {
            let (block, blocks): (u32, u32);
            mov.u32(block, ctaid.x);
            mov.u32(blocks, nctaid.x);
            sub.u32(blocks, blocks, 1);
            let other: pred;
            setp.ne.u32(other, block, blocks);
            if other {
                ret();
            }
            st.global.u32([out], block);
        }
    }

    /// A module of nothing past `sm_20` is written for `sm_30`, as every module is: the driver
    /// starts 65535 blocks along x of one written for `sm_20`, whatever the GPU, and 2^31 - 1 of
    /// one written for `sm_30`. `saxpy` over 65536 blocks against `f32::mul_add`, and the last of
    /// 2^31 - 1 blocks of one thread; on a machine with no GPU, skipped.
    #[test]
    fn a_kernel_of_nothing_past_sm_20_starts_every_grid_the_gpu_takes() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        assert!(oldest::PTX.contains(".version 3.0\n.target sm_30\n"), "{}", oldest::PTX);
        let kernels = oldest::Kernels::load(&cuda)?;
        // 65536 blocks of 256 threads, the last with one float to its name.
        let n = 65535 * 256 + 1;
        let (x, y) = (floats(n, 7), floats(n, 8));
        let want: Vec<u32> = x.iter().zip(&y).map(|(x, y)| 1.5f32.mul_add(*x, *y).to_bits()).collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.upload(&y)?);
        kernels.saxpy(Grid::new(65536, 256), 1.5, &xs, &mut ys, n as u32)?;
        assert_eq!(ys.read()?.iter().map(|y| y.to_bits()).collect::<Vec<_>>(), want);
        let most = (1 << 31) - 1;
        let out = cuda.alloc::<u32>(1)?;
        // SAFETY: a word at `out`, which the last block writes.
        unsafe { kernels.last(Grid::new(most, 1), out.ptr()) }?;
        assert_eq!(out.read()?, [most - 1]);
        Ok(())
    }

    /// What `saxpy` is refused with where `names` do not hold, which `why` makes safe, and `values` are.
    fn refused_unless(names: &str, why: &str, values: &str) -> String {
        format!(
            "cuLaunchKernel: `saxpy` is safe on this launch only if `{names}`, so that {why}, and that does not \
             hold: {values}"
        )
    }

    /// A launch of a kernel that is no `unsafe fn` is checked before the kernel runs, and what does not hold is an
    /// error that says it in Rust, with the numbers: `saxpy` of `n` floats over an `x` or a `y` of fewer, over a grid
    /// that runs along y, and over one of 2^32 threads. No kernel runs, so `y` holds what it did; one that holds runs.
    /// On a machine with no GPU, skipped.
    #[test]
    fn a_launch_the_proof_does_not_hold_for_is_refused_before_the_kernel_runs() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        let kernels = gpu::Kernels::load(&cuda)?;
        let (x, y) = (floats(1000, 1), floats(1000, 2));
        let (long, short) = (cuda.upload(&x)?, cuda.upload(&x[..999])?);
        let mut ys = cuda.upload(&y)?;
        let mut few = cuda.upload(&y[..999])?;
        let refused = |e: kernite_cuda::Error| e.to_string();
        // The memory has fewer elements than `n`, of `x`, which the kernel reads, or of `y`, which it writes.
        let grid = Grid::new(4, 256);
        let got = kernels.saxpy(grid, 1.5, &short, &mut ys, 1000).err().map(refused);
        let want = refused_unless(
            "x.len() >= n",
            "each element it reaches of `x` is inside it",
            "`x.len()` is 999, `n` is 1000",
        );
        assert_eq!(got, Some(want));
        let got = kernels.saxpy(grid, 1.5, &long, &mut few, 1000).err().map(refused);
        let want = refused_unless(
            "y.len() >= n",
            "each element it reaches of `y` is inside it",
            "`y.len()` is 999, `n` is 1000",
        );
        assert_eq!(got, Some(want));
        // The grid has a block along y, or 2^32 threads.
        let mut along_y = grid;
        along_y.blocks[1] = 2;
        let got = kernels.saxpy(along_y, 1.5, &long, &mut ys, 1000).err().map(refused);
        let want = "cuLaunchKernel: `saxpy` is safe on a grid that runs along x alone, for kernite proves that its \
                    threads reach memory apart by their index along x: the grid has 2 blocks along y";
        assert_eq!(got.as_deref(), Some(want));
        let got = kernels.saxpy(Grid::new(1 << 24, 256), 1.5, &long, &mut ys, 1000).err().map(refused);
        let want = "cuLaunchKernel: `saxpy` numbers its threads in 32 bits, so its grid has fewer than 4294967296 of \
                    them: the grid has 16777216 blocks of 256 threads, 4294967296 in all";
        assert_eq!(got.as_deref(), Some(want));
        assert_eq!(ys.read()?, y, "no kernel ran");
        // The launch that holds runs.
        kernels.saxpy(grid, 1.5, &long, &mut ys, 1000)?;
        let want: Vec<u32> = x.iter().zip(&y).map(|(x, y)| 1.5f32.mul_add(*x, *y).to_bits()).collect();
        assert_eq!(ys.read()?.iter().map(|y| y.to_bits()).collect::<Vec<_>>(), want);
        Ok(())
    }

    /// A part of memory is lent to a kernel that is no `unsafe fn` as the memory is, from its first element and for as
    /// many elements as it has: `saxpy` over elements 3 to 9 of `x` and of `y`, and then over elements 3 to the last,
    /// of buffers, page-locked memory and managed memory, changes those elements of `y` and no other, bit for bit as
    /// `f32::mul_add` does. The launch checks that `x` and `y` have `n` floats of the part, and not of the memory it
    /// is of, and a launch that holds for the memory and not for the part is refused, with no kernel run. On a machine
    /// with no GPU, skipped.
    #[test]
    fn a_part_of_memory_is_lent_to_a_safe_kernel_for_its_own_elements_alone() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        let kernels = gpu::Kernels::load(&cuda)?;
        let (x, y) = (floats(16, 1), floats(16, 2));
        let grid = Grid::new(1, 256);
        let bits = |floats: &[f32]| floats.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        // What `y` holds after `saxpy` over elements `from` to `to` of `x` and of `y`.
        let after = |from: usize, to: usize| {
            let mut y = y.clone();
            for i in from..to {
                y[i] = 1.5f32.mul_add(x[i], y[i]);
            }
            bits(&y)
        };
        let (none, none_mut) = ("part gave None", "part_mut gave None");
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.upload(&y)?);
        for (from, to) in [(3, 10), (3, 16)] {
            ys.write(&y)?;
            let (read, written) = (xs.part(from..to).ok_or(none)?, &mut ys.part_mut(from..to).ok_or(none_mut)?);
            kernels.saxpy(grid, 1.5, &read, written, (to - from) as u32)?;
            assert_eq!(bits(&ys.read()?), after(from, to), "buffers, elements {from} to {}", to - 1);
        }
        // Page-locked and managed memory, where the GPU makes it.
        let mut unified = vec![("page-locked memory", cuda.pinned::<f32>(16)?, cuda.pinned::<f32>(16)?)];
        match (cuda.managed::<f32>(16), cuda.managed::<f32>(16)) {
            (Ok(xs), Ok(ys)) => unified.push(("managed memory", xs, ys)),
            (Err(e), _) | (_, Err(e)) => cannot(&e, "the rows of managed memory"),
        }
        for (what, mut xs, mut ys) in unified {
            xs.host_mut()?.copy_from_slice(&x);
            for (from, to) in [(3, 10), (3, 16)] {
                ys.host_mut()?.copy_from_slice(&y);
                let (read, written) = (xs.part(from..to).ok_or(none)?, &mut ys.part_mut(from..to).ok_or(none_mut)?);
                kernels.saxpy(grid, 1.5, &read, written, (to - from) as u32)?;
                assert_eq!(bits(ys.host()?), after(from, to), "{what}, elements {from} to {}", to - 1);
            }
        }
        // `n` is 10 and the memory has the 10 floats, but the part of `x` has 7 and the part of `y` has 7.
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.upload(&y)?);
        let (x_part, y_part) = (xs.part(3..10).ok_or(none)?, &mut ys.part_mut(3..10).ok_or(none_mut)?);
        let got = kernels.saxpy(grid, 1.5, &x_part, y_part, 10).err().map(|e| e.to_string());
        let want =
            refused_unless("x.len() >= n", "each element it reaches of `x` is inside it", "`x.len()` is 7, `n` is 10");
        assert_eq!(got, Some(want), "a part of `x` with fewer than `n`");
        let (x_part, y_part) = (xs.part(3..).ok_or(none)?, &mut ys.part_mut(3..10).ok_or(none_mut)?);
        let got = kernels.saxpy(grid, 1.5, &x_part, y_part, 10).err().map(|e| e.to_string());
        let want =
            refused_unless("y.len() >= n", "each element it reaches of `y` is inside it", "`y.len()` is 7, `n` is 10");
        assert_eq!(got, Some(want), "a part of `y` with fewer than `n`");
        assert_eq!(bits(&ys.read()?), bits(&y), "no kernel ran");
        Ok(())
    }

    /// `scale4` against `a * x`, which rounds once as `mul.rn.f32` does, on a buffer of no floats, of four, of eight
    /// and of a million: each float of it scaled, though it moves four at once. On a machine with no GPU, skipped.
    #[test]
    fn scale4_is_a_product_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        for n in [0, 4, 8, 1_000_000] {
            let x = floats(n, 5 * n as u32 + 1);
            let mut y = vec![7.0; n];
            super::scale4(&cuda, &kernels, -2.5, &x, &mut y)?;
            let want: Vec<u32> = x.iter().map(|x| (-2.5 * x).to_bits()).collect();
            assert_eq!(y.iter().map(|y| y.to_bits()).collect::<Vec<_>>(), want, "{n} floats");
        }
        let mut y = [0.0; 6];
        let got = super::scale4(&cuda, &kernels, 1.0, &[1.0; 6], &mut y).err().map(|e| e.to_string());
        assert_eq!(got.as_deref(), Some("6 floats are no whole number of fours"));
        Ok(())
    }

    /// A launch of a kernel that moves four floats at once is checked for where its memory is, as for how long it is.
    /// `scale4` over the floats of a buffer from the second on, which are 4 bytes past a multiple of 16, or over a
    /// slice the host lends at 4 bytes past one, is an error that says so, with the address, and no kernel runs; over
    /// those from the fifth on, 16 bytes on, it runs. `saxpy`, which moves one float at a time, runs over them all. On
    /// a machine with no GPU, skipped; and with no pageable memory, the slice the host lends is left out.
    #[test]
    fn a_launch_of_four_floats_at_once_is_refused_for_memory_not_at_a_multiple_of_16_bytes() -> Result {
        let Some((cuda, kernels)) = cuda()? else { return Ok(()) };
        let refused = |at: u64, past: u64| {
            format!(
                "cuLaunchKernel: `scale4` is safe on this launch only if `x` is at a multiple of 16 bytes, so that \
                 each load and store of `x` is at a multiple of the bytes it moves, and that does not hold: `x` is at \
                 {at:#x}, {past} bytes past a multiple of 16"
            )
        };
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let grid = Grid::new(1, 256);
        let (x, y) = (floats(1004, 1), floats(1000, 2));
        let xs = cuda.upload(&x)?;
        let mut ys = cuda.upload(&y)?;
        assert_eq!(xs.ptr().addr() % 256, 0, "a buffer is at a multiple of 256 bytes");
        // From the second float, 1003 of them, which hold the 250 fours: 4 bytes past a multiple of 16.
        let second = xs.part(1..).ok_or("a buffer of 1004 floats has a second")?;
        let got = kernels.scale4(grid, 3.0, &second, &mut ys, 250).err().map(|e| e.to_string());
        assert_eq!(got, Some(refused(xs.ptr().addr() + 4, 4)));
        assert_eq!(bits(&ys.read()?), bits(&y), "no kernel ran");
        // From the fifth, 16 bytes on: the fours are scaled.
        let fifth = xs.part(4..).ok_or("a buffer of 1004 floats has a fifth")?;
        kernels.scale4(grid, 3.0, &fifth, &mut ys, 250)?;
        let want: Vec<f32> = x[4..].iter().map(|x| 3.0 * x).collect();
        assert_eq!(bits(&ys.read()?), bits(&want));
        // `saxpy` moves one float at a time: from the second float it runs, and no address is checked.
        kernels.saxpy(grid, 1.5, &second, &mut ys, 250)?;
        let want: Vec<f32> = x[1..251].iter().zip(&want).map(|(x, y)| 1.5f32.mul_add(*x, *y)).collect();
        assert_eq!(bits(&ys.read()?[..250]), bits(&want));
        // A slice the host lends, which is at the address of its first float.
        let leaked: &'static mut [f32] = Vec::leak(floats(1008, 3));
        let past = (0..4).find(|k| (leaked.as_ptr() as usize + 4 * k) % 16 == 4).ok_or("no float is 4 bytes past")?;
        let host = &mut leaked[past..past + 1000];
        let at = host.as_ptr() as u64;
        let held = host.to_vec();
        let Ok(lent) = cuda.lend(host).inspect_err(|e| cannot(e, "the lent slice")) else { return Ok(()) };
        let mut zeros = cuda.upload(&[0.0f32; 1000])?;
        let got = kernels.scale4(grid, 3.0, &lent, &mut zeros, 250).err().map(|e| e.to_string());
        assert_eq!(got, Some(refused(at, 4)));
        assert_eq!(bits(&zeros.read()?), bits(&[0.0; 1000]), "no kernel ran");
        kernels.saxpy(Grid::new(4, 256), 1.5, &lent, &mut zeros, 1000)?;
        let want: Vec<f32> = held.iter().map(|x| 1.5f32.mul_add(*x, 0.0)).collect();
        assert_eq!(bits(&zeros.read()?), bits(&want));
        Ok(())
    }

    /// GPU kernels for the tests alone, of 20 KB of shared memory of their own and the launch's
    /// beside it, by a launch and by a cooperative one.
    #[kernite_macros::kernels]
    mod beside {
        /// The last word of its 20 KB of shared memory, `fixed`, and the last of the `bytes` the
        /// launch gives, `launched`, each written and read back, to `out[0]` and `out[1]`.
        pub unsafe extern "ptx-kernel" fn both(out: *mut u32, bytes: u32) {
            write_both(out, bytes);
        }

        /// As `both`, and then the grid waits.
        #[cooperative]
        pub unsafe extern "ptx-kernel" fn together(out: *mut u32, bytes: u32) {
            write_both(out, bytes);
            grid.sync();
        }

        /// Writes the last word of each memory, reads it back, and stores it at `out`.
        fn write_both(out: u64, bytes: u32) {
            let fixed: shared<[u32; 5120], 4>;
            let launched: shared<[u32]>;
            let (seven, nine, mine, theirs, at): (u32, u32, u32, u32, u32);
            mov.u32(seven, 7);
            st.shared.u32([fixed + 20476], seven);
            ld.shared.u32(mine, [fixed + 20476]);
            st.global.u32([out], mine);
            mov.u32(at, launched);
            add.u32(at, at, bytes);
            mov.u32(nine, 9);
            st.shared.u32([at - 4], nine);
            ld.shared.u32(theirs, [at - 4]);
            st.global.u32([out + 4], theirs);
        }
    }

    /// What a launch past the shared memory a block has says: the sizes, and what the GPU takes.
    fn said(bytes: u32, most: u32) -> String {
        format!(
            ": each block has {} bytes of shared memory, 20480 of the kernel's and {bytes} of the launch's, and the \
             GPU takes {most} at most",
            20480 + u64::from(bytes)
        )
    }

    /// A kernel of 20 KB of shared memory of its own is given the launch's beside it, up to all a
    /// block has: from 16 KB to 79 KB, 36 KB to 99 KB in all on an RTX 30, each launch runs and the
    /// kernel reads what it wrote, by a launch and by a cooperative one; and a launch past what a
    /// block has is an error that says how much it has and how much the GPU takes. On a machine
    /// with no GPU, with one older than Pascal, `sm_60`, or whose blocks have less than 99 KB,
    /// skipped.
    #[test]
    fn a_kernel_with_shared_memory_of_its_own_is_given_the_launchs_beside_it() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        let most = cuda.max_shared();
        if cuda.sm() < 60 || most < 99 << 10 {
            eprintln!("the {}, sm_{}, gives a block {most} bytes: skipped", cuda.name(), cuda.sm());
            return Ok(());
        }
        let kernels = beside::Kernels::load(&cuda)?;
        let out = cuda.alloc::<u32>(2)?;
        let all = most - 20480;
        // 28 KB is what a launch is given unasked beside the kernel's own 20 KB; the rest the
        // kernel must be let have.
        for bytes in [16 << 10, 28 << 10, 29 << 10, 40 << 10, 48 << 10, 49 << 10, 79 << 10, all] {
            let grid = Grid::new(1, 1).with_shared(bytes);
            // SAFETY: `both` and `together` write two words at `out`, which has them, and the last
            // word of the `bytes` of shared memory they are given.
            unsafe { kernels.both(grid, out.ptr(), bytes) }?;
            assert_eq!(out.read()?, [7, 9], "{bytes} bytes");
            // SAFETY: as above.
            unsafe { kernels.together(grid, out.ptr(), bytes) }?;
            assert_eq!(out.read()?, [7, 9], "{bytes} bytes, cooperatively");
            assert!(kernels.together_blocks(1, bytes)? >= 1, "{bytes} bytes");
        }
        // 80 KB, 100 KB in all.
        for bytes in [all + 1, all + 1024, u32::MAX] {
            let grid = Grid::new(1, 1).with_shared(bytes);
            // SAFETY: as above; the launches are refused.
            let launched =
                [unsafe { kernels.both(grid, out.ptr(), bytes) }, unsafe { kernels.together(grid, out.ptr(), bytes) }];
            let blocks = kernels.together_blocks(1, bytes).map(|_| ());
            for e in launched.into_iter().chain([blocks]).map(Result::unwrap_err) {
                assert_eq!(e.call, "cuFuncSetAttribute", "{e}");
                assert!(e.message.starts_with("CUDA_ERROR_INVALID_VALUE (1): "), "{e}");
                assert!(e.message.ends_with(&said(bytes, most)), "{e}");
            }
        }
        cuda.sync()?;
        Ok(())
    }

    /// The cpu's kernels for the test of one memory for a cpu kernel and a GPU kernel.
    #[kernite_macros::kernels]
    mod host {
        /// `x[i] = 1 + i * 0.000001` for each `i` below the last multiple of 8 of `x`'s length, each
        /// operation rounded once: eight floats at a time, from the indices as floats, which grow by
        /// eight. All the floats are between 1 and 2, so that each of them shows in a sum of the squares.
        pub extern "sysv64" fn fill(x: &mut [f32]) {
            let (i, j): (gpr, gpr);
            let (at, eight, step, one, v): (ymm, ymm, ymm, ymm, ymm);
            vmovups(at, [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]);
            vbroadcastss(eight, [8.0]);
            vbroadcastss(step, [0.000001]);
            vbroadcastss(one, [1.0]);
            zero(i);
            label(top);
            lea(j, [i + 8]);
            cmp(j, x.len);
            ja(done);
            vmulps(v, at, step);
            vaddps(v, v, one);
            vmovups([x + i * 4], v);
            vaddps(at, at, eight);
            add(i, 8);
            jmp(top);
            label(done);
        }

        /// The eight lanes of the sum of the floats of `x` below the last multiple of 8 of its length, to
        /// `out`: lane `j` is the floats at `j` of each eight, added in order.
        pub extern "sysv64" fn lanes(x: &[f32], out: &mut [f32; 8]) {
            let (i, j): (gpr, gpr);
            let acc: ymm;
            zero(acc);
            zero(i);
            label(top);
            lea(j, [i + 8]);
            cmp(j, x.len);
            ja(done);
            vaddps(acc, acc, [x + i * 4]);
            add(i, 8);
            jmp(top);
            label(done);
            vmovups([out], acc);
        }
    }

    /// The GPU's kernel for the same test.
    #[kernite_macros::kernels]
    mod device {
        /// `x[i] *= x[i]` for each `i < n`, rounded once.
        pub extern "ptx-kernel" fn square(x: *mut f32, n: u32) {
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
            let at: u64;
            mad.wide.u32(at, i, 4, x);
            let v: f32;
            ld.global.f32(v, [at]);
            mul.rn.f32(v, v, v);
            st.global.f32([at], v);
        }
    }

    /// One managed memory is the cpu's and the GPU's, at one address, with no copy: a cpu kernel
    /// fills it, a GPU kernel squares it, and a cpu kernel adds it up, each bit for bit as the
    /// scalar reference does, in the kernel's order; on a machine with no GPU, skipped.
    #[test]
    fn a_cpu_kernel_fills_managed_memory_a_gpu_kernel_squares_it_and_a_cpu_kernel_adds_it_up() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        let kernels = device::Kernels::load(&cuda)?;
        // A multiple of 8, and not of 256, so that the last block has threads past the end.
        let n = 1_000_008;
        // SAFETY: the cpu kernel `fill` writes each of the `n` floats before anything reads one.
        let managed = unsafe { cuda.managed_uninit::<f32>(n) };
        let Ok(mut memory) = managed.inspect_err(|e| cannot(e, "the test")) else { return Ok(()) };
        let address = memory.ptr().addr();
        let filled = memory.host_mut()?;
        assert_eq!(filled.as_ptr() as u64, address, "the cpu's address is the GPU's");
        // SAFETY: a cpu that runs the kernel: it has AVX, which `fill` needs.
        unsafe { host::fill(filled) };
        let want: Vec<f32> = Vec::from_fn(n, |i| 1.0 + i as f32 * 0.000001);
        assert_eq!(bits(filled), bits(&want), "the cpu kernel's floats");

        // The launcher lends the managed memory to the kernel. `managed_uninit` makes none where a GPU cannot reach
        // managed memory while the host does, and the test is skipped there.
        kernels.square(Grid::new(n.div_ceil(256) as u32, 256), &mut memory, n as u32)?;
        let squared = memory.host()?;
        assert_eq!(squared.as_ptr() as u64, address, "no copy");
        let want: Vec<f32> = want.iter().map(|x| x * x).collect();
        assert_eq!(bits(squared), bits(&want), "the GPU kernel's floats");

        let mut lanes = [0f32; 8];
        // SAFETY: a cpu that runs the kernel: it has AVX, which `lanes` needs.
        unsafe { host::lanes(squared, &mut lanes) };
        // SAFETY: a cpu that runs the kernels has AVX, which `sum8` needs.
        let sum = unsafe { kernels::sum8(&lanes) };
        let mut want_lanes = [0f32; 8];
        for eight in want.chunks(8) {
            for (lane, x) in want_lanes.iter_mut().zip(eight) {
                *lane += x;
            }
        }
        assert_eq!(lanes.map(f32::to_bits), want_lanes.map(f32::to_bits), "the cpu kernel's lanes");
        assert_eq!(sum.to_bits(), sum_lanes(want_lanes).to_bits(), "the sum of the squares");
        Ok(())
    }

    /// The sum that `hand_off::ask` makes of each of 1 000 jobs that it asks while it runs, whose dots the CPU makes,
    /// is the scalar reference's, bit for bit: each job was answered once, in order, and the kernel never gave up. On a
    /// machine with no GPU, or one older than `sm_70`, skipped.
    #[test]
    fn a_gpu_kernels_jobs_are_answered_on_the_cpu_while_it_waits() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        if cuda.sm() < 70 {
            eprintln!("{} is sm_{}, older than sm_70: skipped", cuda.name(), cuda.sm());
            return Ok(());
        }
        jobs_are_answered(&cuda)
    }

    /// The same, while another thread of the process allocates and frees memory of the GPU as fast as it can: each
    /// `cuMemFree` waits for every kernel of the GPU, the one that asks too, and holds a lock that the driver's other
    /// calls wait for, so a call of the thread that answers would wait for the kernel, which waits for the answer, till
    /// the kernel gave up. The jobs are answered whatever the other tests of the binary do. On a machine with no GPU,
    /// or one older than `sm_70`, skipped.
    #[test]
    fn a_gpu_kernels_jobs_are_answered_while_another_thread_calls_the_driver() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        if cuda.sm() < 70 {
            eprintln!("{} is sm_{}, older than sm_70: skipped", cuda.name(), cuda.sm());
            return Ok(());
        }
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| -> Result {
            let freeing = scope.spawn(|| -> Result {
                let cuda = Cuda::new()?;
                while !done.load(Ordering::Relaxed) {
                    drop(cuda.upload(&[0f32; 1024])?);
                }
                Ok(())
            });
            let answered = jobs_are_answered(&cuda);
            done.store(true, Ordering::Relaxed);
            freeing.join().map_err(|_| "the thread that frees memory panicked")??;
            answered
        })
    }

    /// 1 000 jobs of `hand_off::ask` on GPU 0, answered by `answer_asks`: each sum is the scalar reference's.
    fn jobs_are_answered(cuda: &Cuda) -> Result {
        let (width, rows, jobs, matrix_rows) = (256usize, 12, 1000, 64);
        let matrix = floats(matrix_rows * width, 1);
        let kernels = hand_off::Kernels::load(cuda)?;
        let sums = answer_asks(0, &kernels, &matrix, width, rows, jobs, &kernite_cpu::cpus()?)?;
        let reference: Vec<f32> = (1..=jobs)
            .map(|i| {
                let x: Vec<f32> = (0..width as u32).map(|k| ((31 * i + k) % 1024) as f32 / 1024.0).collect();
                let first = (5 * i) as usize % (matrix_rows - rows + 1);
                let asked = matrix.chunks_exact(width).skip(first).take(rows);
                asked.fold(0.0, |sum, row| sum + dot(row, &x, 4))
            })
            .collect();
        assert_eq!(bits(&sums), bits(&reference));
        Ok(())
    }

    /// Where the host never answers, `hand_off::ask` gives up at job 1 after its looks. On a machine with no GPU, or
    /// one older than `sm_70`, skipped.
    #[test]
    fn a_gpu_kernel_that_no_one_answers_gives_up_after_its_looks() -> Result {
        let Some(cuda) = first_gpu()? else { return Ok(()) };
        if cuda.sm() < 70 {
            eprintln!("{} is sm_{}, older than sm_70: skipped", cuda.name(), cuda.sm());
            return Ok(());
        }
        let kernels = hand_off::Kernels::load(&cuda)?;
        let job = cuda.pinned::<u32>(2 + 32)?;
        let ack = cuda.pinned::<u32>(1)?;
        let dots = cuda.pinned::<f32>(1)?;
        let sums = cuda.pinned::<f32>(2)?;
        let gave_up = cuda.pinned::<u32>(1)?;
        let (grid, jobs, width, rows, span, looks) = (Grid::new(1, 1), 2, 32, 1, 1, 100);
        // SAFETY: each pointer is to as many elements as the kernel reaches, which lasts until it is done, and the host
        // reads them after it.
        unsafe {
            let (job, ack, dots) = (job.ptr(), ack.ptr(), dots.ptr());
            kernels.ask(grid, job, ack, dots, sums.ptr(), gave_up.ptr(), jobs, width, rows, span, looks)
        }?;
        cuda.sync()?;
        assert_eq!(gave_up.host()?, [1]);
        assert_eq!(job.host()?.first(), Some(&1));
        Ok(())
    }

    /// The bits of `floats`.
    fn bits(floats: &[f32]) -> Vec<u32> {
        floats.iter().map(|x| x.to_bits()).collect()
    }

    /// `a + b`, numbers of 256 bits, four words each, the least first: the four words of the sum, and the carry out.
    fn add256(a: &[u64], b: &[u64]) -> Vec<u64> {
        let (mut sum, mut carry) = (vec![], false);
        for (a, b) in a.iter().zip(b) {
            let (word, out) = a.carrying_add(*b, carry);
            sum.push(word);
            carry = out;
        }
        sum.push(u64::from(carry));
        sum
    }

    /// `n` words, a quarter of them 0 and a quarter 2^64 - 1, so that a carry runs through many, and the rest any.
    fn carried(n: usize, seed: u32) -> Vec<u64> {
        words(2 * n, seed)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[a, b]| match a % 4 {
                0 => 0,
                1 => u64::MAX,
                _ => u64::from(a) << 32 | u64::from(b),
            })
            .collect()
    }

    /// `add_pairs` adds each pair of numbers of 256 bits as `carrying_add` does, word by word, carries out and all: of
    /// 100 000 cases of four numbers, a quarter of their words 0 and a quarter 2^64 - 1.
    #[test]
    fn add_pairs_is_its_reference_bit_for_bit() -> Result {
        if !is_x86_feature_detected!("adx") {
            eprintln!("this cpu lacks ADX: skipped");
            return Ok(());
        }
        let all = carried(16 * 100_000, 11);
        assert!(all.contains(&0) && all.contains(&u64::MAX));
        for case in all.as_chunks::<16>().0 {
            let [a, b, c, d] = <[[u64; 4]; 4]>::try_from(case.as_chunks::<4>().0)?;
            let got = super::add_pairs(&a, &b, &c, &d)?;
            assert_eq!(got.map(Vec::from), [add256(&a, &b), add256(&c, &d)], "{a:?} + {b:?} and {c:?} + {d:?}");
        }
        Ok(())
    }

    /// The product of `a` and `b`, the first and the last four words of `x`, a word of `b` at a time.
    fn product_of(x: &[u64; 8]) -> [u64; 8] {
        let (a, b) = x.split_at(4);
        let mut r = [0u64; 8];
        for (i, &b) in b.iter().enumerate() {
            let mut carry = 0u128;
            for (r, &a) in r.iter_mut().skip(i).zip(a) {
                let t = u128::from(a) * u128::from(b) + u128::from(*r) + carry;
                *r = t as u64;
                carry = t >> 64;
            }
            if let Some(r) = r.get_mut(i + 4) {
                *r = carry as u64;
            }
        }
        r
    }

    /// `product_by_mulx` and `product_by_mul` give the product that `u128`s give, word by word, of 200 000 pairs of
    /// numbers of 256 bits, a quarter of their words 0 and a quarter 2^64 - 1.
    #[test]
    fn products_are_their_reference_bit_for_bit() {
        let bmi2 = is_x86_feature_detected!("bmi2");
        if !bmi2 {
            eprintln!("this cpu lacks BMI2: `product_by_mulx` skipped");
        }
        let all = carried(8 * 200_000, 37);
        assert!(all.contains(&0) && all.contains(&u64::MAX));
        for x in all.as_chunks::<8>().0 {
            let want = product_of(x);
            let mut got = [9; 8];
            // SAFETY: eight words behind each pointer, which do not overlap.
            unsafe { kernels::product_by_mul(x, &mut got) };
            assert_eq!(got, want, "by mul, of {x:?}");
            if bmi2 {
                let mut got = [9; 8];
                // SAFETY: as above, on a cpu with BMI2.
                unsafe { kernels::product_by_mulx(x, &mut got) };
                assert_eq!(got, want, "by mulx, of {x:?}");
            }
        }
    }

    /// Kernels for the tests alone: what `adcx` and `adox` read and write of the flags, and chains of them that hold
    /// more words than there are registers.
    #[kernite_macros::kernels]
    mod carries {
        /// Sets the flags as `add` of the lowest bytes of `s` and `t` does; adds `b` to `a` by `adcx`; and writes the
        /// sum to `sum`, and to `flags` the carry, overflow, zero, sign and parity flags it leaves, a byte each.
        pub unsafe extern "sysv64" fn by_adcx(s: u64, t: u64, a: u64, b: u64, sum: *mut u64, flags: *mut [u8; 5]) {
            add(s.r8, t.r8);
            adcx(a, b);
            mov([sum], a);
            setc([flags]);
            seto([flags + 1]);
            setz([flags + 2]);
            sets([flags + 3]);
            setp([flags + 4]);
        }

        /// `by_adcx` by `adox`.
        pub unsafe extern "sysv64" fn by_adox(s: u64, t: u64, a: u64, b: u64, sum: *mut u64, flags: *mut [u8; 5]) {
            add(s.r8, t.r8);
            adox(a, b);
            mov([sum], a);
            setc([flags]);
            seto([flags + 1]);
            setz([flags + 2]);
            sets([flags + 3]);
            setp([flags + 4]);
        }

        /// 1 if `a + b` carries out, by `adcx` and then `jc`, plus 2 if `c + d` does, by `adox` and then `jo`, each
        /// from a flag clear.
        pub unsafe extern "sysv64" fn both(a: u64, b: u64, c: u64, d: u64) -> u64 {
            let carries: gpr;
            zero(carries);
            adcx(a, b);
            adox(c, d);
            jnc(second);
            lea(carries, [carries + 1]);
            label(second);
            jno(done);
            lea(carries, [carries + 2]);
            label(done);
            ret(carries);
        }

        /// `x + 1`, wrapping.
        pub unsafe extern "sysv64" fn next(x: u64) -> u64 {
            lea(x, [x + 1]);
            ret(x);
        }

        /// The sixteen words at `x` as four numbers of 256 bits, `a`, `b`, `c` and `d`, with `next` of the first word
        /// in its place: `a + b` by `adcx` and `c + d` by `adox`, a link of each at a time, and their carries out, five
        /// words each at `sums`. It holds every word at once, more than there are registers, and calls `next` before
        /// the chains and with the first carry out after them.
        pub unsafe extern "sysv64" fn held(x: *const u64, sums: *mut u64) {
            let w: [gpr; 16];
            for i in 0..16 {
                mov(w[i], [x + 8 * i]);
            }
            call(w[0], next, w[0]);
            let (carry, overflow): (gpr, gpr);
            zero(carry);
            zero(overflow);
            for i in 0..4 {
                adcx(w[i], w[4 + i]);
                adox(w[8 + i], w[12 + i]);
            }
            adcx(carry, carry);
            adox(overflow, overflow);
            for i in 0..4 {
                mov([sums + 8 * i], w[i]);
                mov([sums + 40 + 8 * i], w[8 + i]);
            }
            mov([sums + 72], overflow);
            call(carry, next, carry);
            mov([sums + 32], carry);
        }
    }

    /// `adcx` adds with the carry flag and writes it, and `adox` the overflow flag, and each keeps every other flag as
    /// it was: of the four states of those two, each with its zero, sign and parity flags, on words that carry and that
    /// do not.
    #[test]
    fn adcx_and_adox_each_read_and_write_one_flag() {
        if !is_x86_feature_detected!("adx") {
            eprintln!("this cpu lacks ADX: skipped");
            return;
        }
        let mut values = carried(40, 5);
        values.extend([0, 1, u64::MAX, 1 << 63]);
        // The flags `add` of two bytes leaves: with neither, the carry, the overflow and both.
        for (s, t) in [(0u8, 0u8), (255, 1), (127, 1), (128, 128), (1, 2), (200, 100)] {
            let (low, carry) = s.overflowing_add(t);
            let overflow = (s as i8).overflowing_add(t as i8).1;
            let flags = [carry, overflow, low == 0, low >= 128, low.count_ones().is_multiple_of(2)].map(u8::from);
            for (&a, &b) in values.iter().zip(values.iter().rev()).chain(values.iter().zip(&values)) {
                type By = unsafe extern "sysv64" fn(u64, u64, u64, u64, *mut u64, *mut [u8; 5]);
                for (kernel, flag, name) in [(carries::by_adcx as By, 0, "adcx"), (carries::by_adox as By, 1, "adox")] {
                    let mut want = flags;
                    let (sum, out) = a.carrying_add(b, flags.get(flag) == Some(&1));
                    if let Some(f) = want.get_mut(flag) {
                        *f = u8::from(out);
                    }
                    let (mut got, mut after) = (0, [9; 5]);
                    // SAFETY: the cpu has ADX, and each pointer is to what the kernel writes.
                    unsafe { kernel(s.into(), t.into(), a, b, &mut got, &mut after) };
                    assert_eq!((got, after), (sum, want), "{name} of {a} and {b} after add of {s} and {t}");
                }
            }
        }
        // `stc` and `adcx` of -1 and -1 leave -1 and the carry; `adox` of them with no flag, -2 and the overflow.
        let (mut got, mut after) = (0, [9; 5]);
        // SAFETY: as above.
        unsafe { carries::by_adcx(255, 1, u64::MAX, u64::MAX, &mut got, &mut after) };
        assert_eq!((got, after.first(), after.get(1)), (u64::MAX, Some(&1), Some(&0)));
        // SAFETY: as above.
        unsafe { carries::by_adox(0, 0, u64::MAX, u64::MAX, &mut got, &mut after) };
        assert_eq!((got, after.first(), after.get(1)), (u64::MAX - 1, Some(&0), Some(&1)));
        for a in [0, u64::MAX] {
            for c in [0, u64::MAX] {
                // SAFETY: the cpu has ADX.
                let carried = unsafe { carries::both(a, 1, c, 1) };
                assert_eq!(carried, u64::from(a == u64::MAX) + 2 * u64::from(c == u64::MAX), "{a} and {c}");
            }
        }
    }

    /// A chain of each runs through the spills and reloads of the words it adds, which kernite writes between its links
    /// with `mov`s, which change no flag; and the calls, which would, stand before the chains and after their carries.
    #[test]
    fn chains_of_adcx_and_adox_run_through_spills_and_reloads() -> Result {
        let (_, listing) = carries::LISTINGS.iter().find(|(name, _)| *name == "held").ok_or("no listing of `held`")?;
        let lines: Vec<&str> = listing.lines().map(str::trim).filter(|l| !l.starts_with('#')).collect();
        let first = lines.iter().position(|l| l.starts_with("adcx ")).ok_or("no adcx")?;
        let last = lines.iter().rposition(|l| l.starts_with("adox ")).ok_or("no adox")?;
        let chains = lines.get(first..=last).ok_or("the chains")?;
        assert!(chains.iter().any(|l| l.starts_with("mov qword ptr [rsp")), "no spill in the chains:\n{listing}");
        assert!(
            chains.iter().any(|l| l.starts_with("mov ") && l.contains(", qword ptr [rsp")),
            "no reload in the chains:\n{listing}"
        );
        let other: Vec<_> =
            chains.iter().filter(|l| !["mov ", "adcx ", "adox "].iter().any(|op| l.starts_with(op))).collect();
        assert!(other.is_empty(), "in the chains: {other:?}\n{listing}");
        if !is_x86_feature_detected!("adx") {
            eprintln!("this cpu lacks ADX: not run");
            return Ok(());
        }
        for case in carried(16 * 10_000, 23).as_chunks::<16>().0 {
            let mut x = *case;
            let mut got = [9; 10];
            // SAFETY: the cpu has ADX, `x` has sixteen words and `got` the ten the kernel writes.
            unsafe { carries::held(x.as_ptr(), got.as_mut_ptr()) };
            if let Some(first) = x.first_mut() {
                *first = first.wrapping_add(1);
            }
            let [a, b, c, d] = <[[u64; 4]; 4]>::try_from(x.as_chunks::<4>().0)?;
            let (mut want, second) = (add256(&a, &b), add256(&c, &d));
            if let Some(carry) = want.last_mut() {
                *carry += 1;
            }
            want.extend(second);
            assert_eq!(got.to_vec(), want, "{case:?}");
        }
        Ok(())
    }

    /// A module of one kernel that multiplies by `$op`, `mul` or `imul` of one operand, at 8, 16, 32 and 64 bits, from
    /// a register and then from memory: for each, the accumulator is `x[3 * w]`, `rdx` `x[3 * w + 1]` and the source
    /// `x[3 * w + 2]`, and the accumulator, `rdx` and the carry and overflow flags after it go to `out`, three words,
    /// the flags a byte of the third each.
    macro_rules! multiplying {
        ($module:ident, $op:ident) => {
            #[kernite_macros::kernels]
            mod $module {
                pub unsafe extern "sysv64" fn all(x: *const u64, out: *mut u64) {
                    for i in 0..8 {
                        let (a, d, b): (gpr, gpr, gpr);
                        mov(a, [x + 24 * (i / 2)]);
                        mov(d, [x + 24 * (i / 2) + 8]);
                        mov(b, [x + 24 * (i / 2) + 16]);
                        if i == 0 {
                            $op(b.r8, a.r16);
                        } else if i == 1 {
                            $op(byte[x + 16], a.r16);
                        } else if i == 2 {
                            $op(b.r16, d.r16, a.r16);
                        } else if i == 3 {
                            $op(word[x + 40], d.r16, a.r16);
                        } else if i == 4 {
                            $op(b.r32, d.r32, a.r32);
                        } else if i == 5 {
                            $op(dword[x + 64], d.r32, a.r32);
                        } else if i == 6 {
                            $op(b, d, a);
                        } else {
                            $op(qword[x + 88], d, a);
                        }
                        setc([out + 24 * i + 16]);
                        seto([out + 24 * i + 17]);
                        mov([out + 24 * i], a);
                        mov([out + 24 * i + 8], d);
                    }
                }
            }
        };
    }

    multiplying!(unsigned_products, mul);
    multiplying!(signed_products, imul);

    /// `multiplying` for `div` and `idiv`, whose flags are undefined: the accumulator and `rdx`, two words.
    macro_rules! dividing {
        ($module:ident, $op:ident) => {
            #[kernite_macros::kernels]
            mod $module {
                pub unsafe extern "sysv64" fn all(x: *const u64, out: *mut u64) {
                    for i in 0..8 {
                        let (a, d, b): (gpr, gpr, gpr);
                        mov(a, [x + 24 * (i / 2)]);
                        mov(d, [x + 24 * (i / 2) + 8]);
                        mov(b, [x + 24 * (i / 2) + 16]);
                        if i == 0 {
                            $op(b.r8, a.r16);
                        } else if i == 1 {
                            $op(byte[x + 16], a.r16);
                        } else if i == 2 {
                            $op(b.r16, d.r16, a.r16);
                        } else if i == 3 {
                            $op(word[x + 40], d.r16, a.r16);
                        } else if i == 4 {
                            $op(b.r32, d.r32, a.r32);
                        } else if i == 5 {
                            $op(dword[x + 64], d.r32, a.r32);
                        } else if i == 6 {
                            $op(b, d, a);
                        } else {
                            $op(qword[x + 88], d, a);
                        }
                        mov([out + 16 * i], a);
                        mov([out + 16 * i + 8], d);
                    }
                }
            }
        };
    }

    dividing!(unsigned_quotients, div);
    dividing!(signed_quotients, idiv);

    /// A module of one kernel that sets the flags by `cmp(p, q)`, runs `$op` on `x` at 8, 16, 32 and 64 bits by the
    /// count `n`, and writes what each leaves and the flags after it, two words at `out`: the carry, overflow, zero,
    /// sign and parity flags a byte each of the second.
    macro_rules! shifting {
        ($module:ident, $op:ident) => {
            #[kernite_macros::kernels]
            mod $module {
                pub unsafe extern "sysv64" fn all(x: u64, n: u64, p: u64, q: u64, out: *mut u64) {
                    for w in 0..4 {
                        let a: gpr;
                        mov(a, x);
                        cmp(p, q);
                        if w == 0 {
                            $op(a.r8, n.r8);
                        } else if w == 1 {
                            $op(a.r16, n.r8);
                        } else if w == 2 {
                            $op(a.r32, n.r8);
                        } else {
                            $op(a, n.r8);
                        }
                        setc([out + 16 * w + 8]);
                        seto([out + 16 * w + 9]);
                        setz([out + 16 * w + 10]);
                        sets([out + 16 * w + 11]);
                        setp([out + 16 * w + 12]);
                        mov([out + 16 * w], a);
                    }
                }
            }
        };
    }

    shifting!(by_shl, shl);
    shifting!(by_sal, sal);
    shifting!(by_shr, shr);
    shifting!(by_sar, sar);
    shifting!(by_rol, rol);
    shifting!(by_ror, ror);
    shifting!(by_rcl, rcl);
    shifting!(by_rcr, rcr);

    /// `shifting` for `shld` and `shrd`, which fill from `y`: of 16, 32 and 64 bits.
    macro_rules! shifting_two {
        ($module:ident, $op:ident) => {
            #[kernite_macros::kernels]
            mod $module {
                pub unsafe extern "sysv64" fn all(x: u64, y: u64, n: u64, p: u64, q: u64, out: *mut u64) {
                    for w in 0..3 {
                        let a: gpr;
                        mov(a, x);
                        cmp(p, q);
                        if w == 0 {
                            $op(a.r16, y.r16, n.r8);
                        } else if w == 1 {
                            $op(a.r32, y.r32, n.r8);
                        } else {
                            $op(a, y, n.r8);
                        }
                        setc([out + 16 * w + 8]);
                        seto([out + 16 * w + 9]);
                        setz([out + 16 * w + 10]);
                        sets([out + 16 * w + 11]);
                        setp([out + 16 * w + 12]);
                        mov([out + 16 * w], a);
                    }
                }
            }
        };
    }

    shifting_two!(by_shld, shld);
    shifting_two!(by_shrd, shrd);

    /// Kernels for the tests alone: the instructions that name registers of their own and take no count.
    #[kernite_macros::kernels]
    mod widening {
        /// Sets the flags by `cmp(p, q)` and runs each of `cbw` to `cqo` on the accumulator `x[0]` with `rdx` `x[1]`:
        /// the accumulator, `rdx` and the flags after each, three words at `out`.
        pub unsafe extern "sysv64" fn widened(x: *const u64, p: u64, q: u64, out: *mut u64) {
            for i in 0..6 {
                let (a, d): (gpr, gpr);
                mov(a, [x]);
                mov(d, [x + 8]);
                cmp(p, q);
                if i == 0 {
                    cbw(a.r16);
                } else if i == 1 {
                    cwde(a.r32);
                } else if i == 2 {
                    cdqe(a);
                } else if i == 3 {
                    cwd(d.r16, a.r16);
                } else if i == 4 {
                    cdq(d.r32, a.r32);
                } else {
                    cqo(d, a);
                }
                setc([out + 24 * i + 16]);
                seto([out + 24 * i + 17]);
                setz([out + 24 * i + 18]);
                sets([out + 24 * i + 19]);
                setp([out + 24 * i + 20]);
                mov([out + 24 * i], a);
                mov([out + 24 * i + 8], d);
            }
        }

        /// Sets the flags by `cmp(p, q)` and multiplies `x[0]` by `x[1]` by `mulx`, of 32 and then of 64 bits: by a
        /// gpr, by memory, and into one gpr; the high half, the low, the multiplier after it and the flags, four words
        /// at `out` each.
        pub unsafe extern "sysv64" fn extended(x: *const u64, p: u64, q: u64, out: *mut u64) {
            for i in 0..6 {
                let (b, m, h, l): (gpr, gpr, gpr, gpr);
                mov(b, [x]);
                mov(m, [x + 8]);
                mov(l, 0);
                cmp(p, q);
                if i == 0 {
                    mulx(h.r32, l.r32, b.r32, m.r32);
                } else if i == 1 {
                    mulx(h.r32, l.r32, dword[x], m.r32);
                } else if i == 2 {
                    mulx(h.r32, h.r32, b.r32, m.r32);
                } else if i == 3 {
                    mulx(h, l, b, m);
                } else if i == 4 {
                    mulx(h, l, qword[x], m);
                } else {
                    mulx(h, h, b, m);
                }
                setc([out + 32 * i + 24]);
                seto([out + 32 * i + 25]);
                setz([out + 32 * i + 26]);
                sets([out + 32 * i + 27]);
                setp([out + 32 * i + 28]);
                mov([out + 32 * i], h);
                mov([out + 32 * i + 8], l);
                mov([out + 32 * i + 16], m);
            }
        }

        /// What each instruction leaves with more values held across it than there are registers, a call among them:
        /// `c` and `d` came in `rdx` and `rcx`, `x` holds ten words, the second not 0, and `out` takes twenty-eight.
        pub unsafe extern "sysv64" fn held(x: *const u64, c: u64, d: u64, out: *mut u64) {
            let v: [gpr; 10];
            for i in 0..10 {
                mov(v[i], [x + 8 * i]);
            }
            call(v[0], next, v[0]);
            let (hi, lo, p): (gpr, gpr, gpr);
            // A product of two that came in `rdx` and `rcx`, and a square of one variable.
            mov(lo, d);
            mul(c, hi, lo);
            mov([out], hi);
            mov([out + 8], lo);
            mov(lo, v[2]);
            imul(lo, hi, lo);
            mov([out + 16], hi);
            mov([out + 24], lo);
            // Quotients, one of a variable by itself.
            mov(hi, 0);
            mov(lo, d);
            div(v[1], hi, lo);
            mov([out + 32], hi);
            mov([out + 40], lo);
            mov(hi, 0);
            mov(lo, v[1]);
            div(lo, hi, lo);
            mov([out + 48], hi);
            mov([out + 56], lo);
            mov(lo, c);
            cqo(hi, lo);
            idiv(v[1], hi, lo);
            mov([out + 64], hi);
            mov([out + 72], lo);
            // Counts: one that came in `rcx`, and one that is what it shifts.
            mov(lo, c);
            shl(lo, d.r8);
            mov([out + 80], lo);
            mov(lo, v[3]);
            shr(lo, lo.r8);
            mov([out + 88], lo);
            mov(lo, v[4]);
            shld(lo, lo, lo.r8);
            mov([out + 96], lo);
            mov(lo, v[5]);
            shrd(lo, c, d.r8);
            mov([out + 104], lo);
            mov(lo, v[6]);
            ror(lo, c.r8);
            mov([out + 112], lo);
            // Memory whose address is in a register the instruction writes.
            lea(p, [x + 56]);
            mov(lo, c);
            mul(qword[p], p, lo);
            mov([out + 120], p);
            mov([out + 128], lo);
            lea(p, [x + 64]);
            mov(lo, d);
            mul(qword[p], hi, lo);
            mov([out + 136], hi);
            mov([out + 144], lo);
            lea(p, [x + 72]);
            imul(qword[p], hi, p);
            mov([out + 152], hi);
            mov([out + 160], p);
            // `cbw` to `cqo`, and `mulx` of one variable twice.
            mov(lo, v[7]);
            cwde(lo.r32);
            cdq(hi.r32, lo.r32);
            mov([out + 168], hi);
            mov([out + 176], lo);
            mulx(hi, lo, v[8], v[8]);
            mov([out + 184], hi);
            mov([out + 192], lo);
            mulx(hi, hi, v[9], d);
            mov([out + 200], hi);
            // What the kernel held across them, after another call.
            call(v[0], next, v[0]);
            mov(lo, v[0]);
            for i in 1..10 {
                lea(lo, [lo + v[i] * 2]);
            }
            mov([out + 208], lo);
            add(c, d);
            mov([out + 216], c);
        }

        extern "sysv64" fn next(x: u64) -> u64 {
            add(x, 1);
            ret(x);
        }
    }

    /// Kernels that divide where x86 may fault, each safe.
    #[kernite_macros::kernels]
    mod faulting {
        /// The quotient of `high:low` by `by`.
        pub extern "sysv64" fn quotient(high: u64, low: u64, by: u64) -> u64 {
            let (h, q): (gpr, gpr);
            mov(h, high);
            mov(q, low);
            div(by, h, q);
            ret(q);
        }

        /// The quotient of `low`, signed, by `by`.
        pub extern "sysv64" fn signed_quotient(low: u64, by: u64) -> u64 {
            let (h, q): (gpr, gpr);
            mov(q, low);
            cqo(h, q);
            idiv(by, h, q);
            ret(q);
        }
    }

    /// The low `bits` of a word.
    fn low(x: u64, bits: u32) -> u64 {
        x & (u64::MAX >> (64 - bits))
    }

    /// The signed number the low `bits` of a word hold.
    fn signed(x: u64, bits: u32) -> i128 {
        i128::from(((x << (64 - bits)) as i64) >> (64 - bits))
    }

    /// What a gpr that held `old` holds after an instruction writes `new` to its low `bits`: 8 and 16 keep the rest of
    /// it, and 32 clear it.
    fn written(old: u64, new: u64, bits: u32) -> u64 {
        if bits < 32 { old & !low(u64::MAX, bits) | low(new, bits) } else { low(new, bits) }
    }

    /// Words with the bits of each width's edges set and clear, and `n` more.
    fn edges(n: usize, seed: u32) -> Vec<u64> {
        let mut words = vec![0, 1, 2, 3, u64::MAX];
        for bits in [8, 16, 32, 64] {
            let sign = 1u64 << (bits - 1);
            words.extend([sign, sign - 1, sign + 1, low(u64::MAX, bits), low(u64::MAX, bits) - 1]);
        }
        words.extend(carried(n, seed));
        words
    }

    /// The carry, overflow, zero, sign and parity flags, a byte each from the lowest, as the kernels store them.
    fn bytes(flags: [bool; 5]) -> u64 {
        let [c, o, z, s, p] = flags.map(u8::from);
        u64::from_le_bytes([c, o, z, s, p, 0, 0, 0])
    }

    /// The flags `cmp(p, q)` sets.
    fn compared(p: u64, q: u64) -> u64 {
        let difference = p.wrapping_sub(q);
        bytes([
            p < q,
            (p as i64).overflowing_sub(q as i64).1,
            difference == 0,
            (difference as i64) < 0,
            (difference as u8).count_ones().is_multiple_of(2),
        ])
    }

    /// `mul` and `imul` of one operand give, at each width and from a register or memory, the double-width product in
    /// the registers they name, with the carry and overflow flags set where the high half is not the low's.
    #[test]
    fn products_of_one_operand_are_as_the_manual_says() {
        let words = edges(60, 41);
        for (i, &seed) in words.iter().enumerate() {
            let x: Vec<u64> = (0..12).map(|j| words[(i * 7 + j * 11 + (seed % 13) as usize) % words.len()]).collect();
            for (kernel, is_signed) in
                [(unsigned_products::all as unsafe extern "sysv64" fn(_, _), false), (signed_products::all, true)]
            {
                let mut got = [0; 24];
                // SAFETY: `x` has the twelve words the kernel reads and `got` the twenty-four it writes.
                unsafe { kernel(x.as_ptr(), got.as_mut_ptr()) };
                for (case, got) in got.as_chunks::<3>().0.iter().enumerate() {
                    // Each width from a register and then from memory.
                    let (bits, width) = (8 << (case / 2), &x[case / 2 * 3..]);
                    let (a, d, b) = (width[0], width[1], width[2]);
                    let product = if is_signed {
                        (signed(a, bits) * signed(b, bits)) as u128
                    } else {
                        u128::from(low(a, bits)) * u128::from(low(b, bits))
                    };
                    let (lo, hi) = (low(product as u64, bits), low((product >> bits) as u64, bits));
                    let sign = if is_signed && signed(lo, bits) < 0 { low(u64::MAX, bits) } else { 0 };
                    let flags = bytes([hi != sign, hi != sign, false, false, false]);
                    let want = if bits == 8 {
                        [written(a, product as u64, 16), d, flags]
                    } else {
                        [written(a, lo, bits), written(d, hi, bits), flags]
                    };
                    assert_eq!(*got, want, "case {case} signed {is_signed} of {a:#x}, {d:#x} and {b:#x}");
                }
            }
        }
    }

    /// `div` and `idiv` give, at each width and from a register or memory, the quotient and the remainder of the pair
    /// in the registers they name, for dividends whose quotient fits.
    #[test]
    fn quotients_are_as_the_manual_says() {
        let words = edges(2000, 43);
        for is_signed in [false, true] {
            let kernel: unsafe extern "sysv64" fn(*const u64, *mut u64) =
                if is_signed { signed_quotients::all } else { unsigned_quotients::all };
            for case in words.as_chunks::<3>().0 {
                // For each width, a divisor, a quotient and a remainder, and the pair they make.
                let mut x = [0u64; 12];
                let mut want = [[0u64; 2]; 4];
                for (w, (x, want)) in x.as_chunks_mut::<3>().0.iter_mut().zip(&mut want).enumerate() {
                    let bits = 8 << w;
                    let (mut b, q) = (low(case[0], bits), low(case[1], bits));
                    if b == 0 {
                        b = 1;
                    }
                    let r = low(case[2], bits) % (if is_signed { signed(b, bits).unsigned_abs() as u64 } else { b });
                    let (n, r) = if is_signed {
                        let product = signed(q, bits) * signed(b, bits);
                        let r = if product < 0 { -i128::from(r) } else { i128::from(r) };
                        ((product + r) as u128, r as u64)
                    } else {
                        (u128::from(q) * u128::from(b) + u128::from(r), r)
                    };
                    let (lo, hi) = (low(n as u64, bits), low((n >> bits) as u64, bits));
                    // Bits past the width, which the instruction reads none of.
                    let junk = !low(u64::MAX, bits) & case[2].rotate_left(17);
                    let (a, d) = if bits == 8 {
                        (low(n as u64, 16) | !0xffff & case[1].rotate_left(23), case[0])
                    } else {
                        (lo | junk, hi | junk)
                    };
                    *x = [a, d, b | junk];
                    *want = if bits == 8 {
                        [written(a, low(q, 8) | low(r, 8) << 8, 16), d]
                    } else {
                        [written(a, q, bits), written(d, r, bits)]
                    };
                }
                let mut got = [9; 16];
                // SAFETY: `x` has the twelve words the kernel reads and `got` the sixteen it writes; each divisor is
                // not 0 and each quotient fits.
                unsafe { kernel(x.as_ptr(), got.as_mut_ptr()) };
                for (i, got) in got.as_chunks::<2>().0.iter().enumerate() {
                    assert_eq!(*got, want[i / 2], "case {i} signed {is_signed} of {x:x?}");
                }
            }
        }
    }

    /// `cbw` to `cqo` write the sign of the accumulator, of 8 and 16 bits keeping the rest of a gpr and of 32 clearing
    /// it, and change no flag.
    #[test]
    fn widenings_are_as_the_manual_says() {
        let words = edges(100, 47);
        for (i, &a) in words.iter().enumerate() {
            let x = [a, words[(i + 13) % words.len()]];
            let (p, q) = (words[(i + 5) % words.len()], words[(i + 7) % words.len()]);
            let mut got = [0; 18];
            // SAFETY: `x` has the two words the kernel reads and `got` the eighteen it writes.
            unsafe { widening::widened(x.as_ptr(), p, q, got.as_mut_ptr()) };
            let [a, d] = x;
            let negative = |bits| signed(a, bits) < 0;
            let all = |bits| if negative(bits) { u64::MAX } else { 0 };
            let want = [
                [written(a, signed(a, 8) as u64, 16), d],
                [written(a, signed(a, 16) as u64, 32), d],
                [signed(a, 32) as u64, d],
                [a, written(d, all(16), 16)],
                [a, written(d, all(32), 32)],
                [a, all(64)],
            ];
            for (got, [a_after, d_after]) in got.as_chunks::<3>().0.iter().zip(want) {
                assert_eq!(*got, [a_after, d_after, compared(p, q)], "of {a:#x} and {d:#x}");
            }
        }
    }

    /// `mulx` writes the high half of the product to its first operand and the low to its second, the high one where
    /// the two are one gpr, of 32 bits clearing the upper halves, and changes no flag.
    #[test]
    fn mulx_gives_both_halves_and_changes_no_flag() {
        if !is_x86_feature_detected!("bmi2") {
            eprintln!("this cpu lacks BMI2: skipped");
            return;
        }
        let words = edges(100, 53);
        for (i, &b) in words.iter().enumerate() {
            for &m in words.iter().skip(i % 5).step_by(7) {
                let x = [b, m];
                let (p, q) = (words[(i + 5) % words.len()], m);
                let mut got = [0; 24];
                // SAFETY: the cpu has BMI2, `x` has the two words the kernel reads and `got` the twenty-four it writes.
                unsafe { widening::extended(x.as_ptr(), p, q, got.as_mut_ptr()) };
                for (case, got) in got.as_chunks::<4>().0.iter().enumerate() {
                    let bits = if case < 3 { 32 } else { 64 };
                    let product = u128::from(low(b, bits)) * u128::from(low(m, bits));
                    let (lo, hi) = (low(product as u64, bits), low((product >> bits) as u64, bits));
                    let lo = if case % 3 == 2 { 0 } else { lo };
                    assert_eq!(*got, [hi, lo, m, compared(p, q)], "case {case} of {b:#x} and {m:#x}");
                }
            }
        }
    }

    /// What a shift or a rotation `op` of `bits` leaves of a gpr that held `x`, filled from `y` where it is `shld` or
    /// `shrd`, by the count in the low byte of `n`, after the flags `before`: the gpr, the flags, and which of them the
    /// manual defines. `None` where it leaves the result undefined.
    fn shifted(op: &str, bits: u32, x: u64, y: u64, n: u64, before: u64) -> Option<(u64, u64, u64)> {
        let count = (n & if bits == 64 { 63 } else { 31 }) as u32;
        let (a, b) = (low(x, bits), low(y, bits));
        if count == 0 {
            return Some((written(x, a, bits), before, bytes([true; 5]) * 0xff));
        }
        let top = |v: u64| v >> (bits - 1) & 1;
        let bit = |v: u64, i: u32| v >> i & 1;
        let carry = before & 1;
        // The zero, sign and parity flags of `before`.
        let kept = before & !0xffff;
        // The result, the carry and overflow flags, whether the manual defines the carry, and whether it sets the
        // other three.
        let (r, cf, of, defined, sets) = match op {
            "shl" | "sal" => {
                let r = if count >= bits { 0 } else { low(a << count, bits) };
                let cf = if count < bits { bit(a, bits - count) } else { 0 };
                (r, cf, top(r) ^ cf, count < bits, true)
            }
            "shr" => {
                let r = if count >= bits { 0 } else { a >> count };
                let cf = if count < bits { bit(a, count - 1) } else { 0 };
                (r, cf, top(a), count < bits, true)
            }
            "sar" => {
                let s = signed(a, bits);
                (low((s >> count) as u64, bits), (s >> (count - 1)) as u64 & 1, 0, true, true)
            }
            "rol" | "ror" => {
                let k = count % bits;
                let k = if op == "rol" || k == 0 { k } else { bits - k };
                let r = if k == 0 { a } else { low(a << k | a >> (bits - k), bits) };
                if op == "rol" {
                    (r, r & 1, top(r) ^ (r & 1), true, false)
                } else {
                    (r, top(r), top(r) ^ bit(r, bits - 2), true, false)
                }
            }
            "rcl" | "rcr" => {
                let (v, size) = (u128::from(carry) << bits | u128::from(a), bits + 1);
                let k = count % size;
                let k = if op == "rcl" { k } else { (size - k) % size };
                let v = (v << k | v >> (size - k)) & ((1 << size) - 1);
                let (r, cf) = (low(v as u64, bits), (v >> bits) as u64);
                (r, cf, if op == "rcl" { top(r) ^ cf } else { carry ^ top(a) }, true, false)
            }
            _ => {
                if count > bits {
                    return None;
                }
                let (r, cf) = if op == "shld" {
                    let joined = u128::from(a) << bits | u128::from(b);
                    (low((joined >> (bits - count)) as u64, bits), bit(a, bits - count))
                } else {
                    let joined = u128::from(b) << bits | u128::from(a);
                    (low((joined >> count) as u64, bits), bit(a, count - 1))
                };
                (r, cf, top(r) ^ top(a), true, true)
            }
        };
        let of_the_result = bytes([false, false, r == 0, top(r) == 1, (r as u8).count_ones().is_multiple_of(2)]);
        let rest = if sets { of_the_result } else { kept };
        let flags = cf | of << 8 | rest;
        let mask = bytes([defined, count == 1, true, true, true]) * 0xff;
        Some((written(x, r, bits), flags, mask))
    }

    /// Counts to shift by: each that cuts to a count at, before and past each width, with bits set past `cl`.
    fn counts() -> Vec<u64> {
        let near = [23, 31, 32, 33, 34, 47, 48, 63, 64, 65, 66, 127, 128, 255];
        let cut: Vec<u64> = (0..=18).chain(near).collect();
        let past = cut.iter().map(|n| n | 0xdead_beef_0000_5500);
        cut.iter().copied().chain(past).collect()
    }

    /// Each shift and rotation by `cl` leaves what the manual says at each width: its count cut to 5 bits, 6 at 64, one
    /// of 0 changing no flag, 8 and 16 bits keeping the rest of a gpr and 32 clearing it; with the flags it defines.
    #[test]
    fn shifts_by_cl_are_as_the_manual_says() -> Result {
        type By = unsafe extern "sysv64" fn(u64, u64, u64, u64, *mut u64);
        let ops: [(&str, By); 8] = [
            ("shl", by_shl::all),
            ("sal", by_sal::all),
            ("shr", by_shr::all),
            ("sar", by_sar::all),
            ("rol", by_rol::all),
            ("ror", by_ror::all),
            ("rcl", by_rcl::all),
            ("rcr", by_rcr::all),
        ];
        let words = edges(20, 59);
        for (op, kernel) in ops {
            for (i, &x) in words.iter().enumerate() {
                for n in counts() {
                    let (p, q) = (words[(i + 3) % words.len()], words[(i + n as usize) % words.len()]);
                    let mut got = [0; 8];
                    // SAFETY: `got` has the eight words the kernel writes.
                    unsafe { kernel(x, n, p, q, got.as_mut_ptr()) };
                    for (w, got) in got.as_chunks::<2>().0.iter().enumerate() {
                        let (r, flags, mask) = shifted(op, 8 << w, x, 0, n, compared(p, q)).ok_or("left undefined")?;
                        assert_eq!(
                            [got[0], got[1] & mask],
                            [r, flags & mask],
                            "{op} of {x:#x} by {n:#x} at {} bits after cmp of {p:#x} and {q:#x}",
                            8 << w
                        );
                    }
                }
            }
        }
        type Two = unsafe extern "sysv64" fn(u64, u64, u64, u64, u64, *mut u64);
        for (op, kernel) in [("shld", by_shld::all as Two), ("shrd", by_shrd::all)] {
            for (i, &x) in words.iter().enumerate() {
                for n in counts() {
                    let y = words[(i * 3 + 1) % words.len()];
                    let (p, q) = (words[(i + 3) % words.len()], words[(i + n as usize) % words.len()]);
                    let mut got = [0; 6];
                    // SAFETY: `got` has the six words the kernel writes.
                    unsafe { kernel(x, y, n, p, q, got.as_mut_ptr()) };
                    for (w, got) in got.as_chunks::<2>().0.iter().enumerate() {
                        let Some((r, flags, mask)) = shifted(op, 16 << w, x, y, n, compared(p, q)) else { continue };
                        assert_eq!(
                            [got[0], got[1] & mask],
                            [r, flags & mask],
                            "{op} of {x:#x} and {y:#x} by {n:#x} at {} bits after cmp of {p:#x} and {q:#x}",
                            16 << w
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Each instruction gives the same with more values held across it than there are registers, parameters that came
    /// in `rdx` and `rcx`, calls among them, one variable as two of its operands, and memory whose address is in a
    /// register it writes.
    #[test]
    fn what_stays_across_them_keeps_its_value() -> Result {
        if !is_x86_feature_detected!("bmi2") {
            eprintln!("this cpu lacks BMI2: skipped");
            return Ok(());
        }
        let (_, listing) = widening::LISTINGS.iter().find(|(name, _)| *name == "held").ok_or("no listing of `held`")?;
        assert!(listing.contains("mov qword ptr [rsp"), "no spill:\n{listing}");
        let words = edges(14 * 4000, 61);
        for case in words.as_chunks::<12>().0 {
            let mut x: [u64; 10] = case[..10].try_into()?;
            let (c, d) = (case[10], case[11]);
            if x[1] == 0 || x[1] == u64::MAX {
                x[1] = 7;
            }
            let mut got = [9; 28];
            // SAFETY: the cpu has BMI2, `x` has the ten words the kernel reads and `got` the twenty-eight it writes;
            // `x[1]` is not 0 and not -1.
            unsafe { widening::held(x.as_ptr(), c, d, got.as_mut_ptr()) };
            let mut v = x;
            v[0] = v[0].wrapping_add(1);
            let product = |a: u64, b: u64| u128::from(a) * u128::from(b);
            let signed_product = |a: u64, b: u64| (signed(a, 64) * signed(b, 64)) as u128;
            let halves = |p: u128| [(p >> 64) as u64, p as u64];
            let quotient = |n: u128, b: u64| [(n % u128::from(b)) as u64, (n / u128::from(b)) as u64];
            let (n, by) = (signed(c, 64), signed(v[1], 64));
            let cut = |count: u64| (count & 63) as u32;
            let moved = |op, x, y, count| shifted(op, 64, x, y, count, 0).map(|(r, ..)| r).unwrap_or_default();
            let mut want = Vec::new();
            want.extend(halves(product(c, d)));
            want.extend(halves(signed_product(v[2], v[2])));
            want.extend(quotient(u128::from(d), v[1]));
            want.extend(quotient(u128::from(v[1]), v[1]));
            want.extend([(n % by) as u64, (n / by) as u64]);
            want.push(c << cut(d));
            want.push(v[3] >> cut(v[3]));
            want.push(moved("shld", v[4], v[4], v[4]));
            want.push(moved("shrd", v[5], c, d));
            want.push(v[6].rotate_right(cut(c)));
            want.extend(halves(product(c, v[7])));
            want.extend(halves(product(d, v[8])));
            // The address of the tenth word, times it.
            want.extend(halves(signed_product(x.as_ptr().wrapping_add(9) as u64, v[9])));
            // `cdq` of what `cwde` leaves: the sign of its low 32 bits, in 32.
            let widened = written(v[7], signed(v[7], 16) as u64, 32);
            want.extend([if signed(widened, 32) < 0 { 0xffff_ffff } else { 0 }, widened]);
            want.extend(halves(product(v[8], v[8])));
            want.push(halves(product(v[9], d))[0]);
            v[0] = v[0].wrapping_add(1);
            want.push(v.iter().skip(1).fold(v[0], |sum, &v| sum.wrapping_add(v.wrapping_mul(2))));
            want.push(c.wrapping_add(d));
            assert_eq!(got.to_vec(), want, "{x:x?}, {c:#x}, {d:#x}");
        }
        Ok(())
    }

    /// What names the division a run of a test makes, in a process of its own.
    const DIVIDES: &str = "KERNITE_MY_APP_DIVIDES";

    /// `div` by 0, `div` whose quotient does not fit and `idiv` of the least number by -1 stop the process with SIGFPE,
    /// in kernels that are safe.
    #[test]
    fn a_division_that_faults_stops_the_process_with_sigfpe() -> Result {
        if let Ok(which) = std::env::var(DIVIDES) {
            let got = match which.as_str() {
                "zero" => faulting::quotient(0, 1, 0),
                "large" => faulting::quotient(1, 0, 1),
                _ => faulting::signed_quotient(1 << 63, u64::MAX),
            };
            return Err(format!("the division gave {got}").into());
        }
        assert_eq!(faulting::quotient(1, 0, 2), 1 << 63);
        assert_eq!(faulting::signed_quotient(7u64.wrapping_neg(), 2), 3u64.wrapping_neg());
        for which in ["zero", "large", "least"] {
            let out = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "tests::a_division_that_faults_stops_the_process_with_sigfpe", "--test-threads=1"])
                .env(DIVIDES, which)
                .output()?;
            let text = String::from_utf8_lossy(&out.stdout);
            assert_eq!(std::os::unix::process::ExitStatusExt::signal(&out.status), Some(8), "{which}: {text}");
        }
        Ok(())
    }

    /// Kernels for the tests alone: the instructions of x86-64-v3 that name registers of their own, but those of
    /// `mulx`, `mul`, `div`, `cmpxchg` and the shifts.
    #[kernite_macros::kernels]
    mod registers {
        /// What `cpuid` says of `leaf` and `subleaf`: `eax`, `ebx`, `ecx` and `edx`.
        pub extern "sysv64" fn identify(leaf: u64, subleaf: u64, out: &mut [u32; 4]) {
            let (a, b, c, d): (gpr, gpr, gpr, gpr);
            mov(a, leaf);
            mov(c, subleaf);
            cpuid(a.r32, b.r32, c.r32, d.r32);
            mov([out], a.r32);
            mov([out + 4], b.r32);
            mov([out + 8], c.r32);
            mov([out + 12], d.r32);
        }

        /// The time stamp, read once every instruction before it is done, and before any after it starts.
        pub extern "sysv64" fn stamp() -> u64 {
            let (high, low): (gpr, gpr);
            lfence();
            rdtsc(high.r32, low.r32);
            lfence();
            shl(high, 32);
            or(high, low);
            ret(high);
        }

        /// The extended control register `which`.
        pub extern "sysv64" fn control(which: u64) -> u64 {
            let (high, low): (gpr, gpr);
            xgetbv(high.r32, low.r32, which.r32);
            shl(high, 32);
            or(high, low);
            ret(high);
        }

        /// The flags of `a - b` as `lahf` gives them in `ah`, at `out[1]`; then, after `xor` has changed them, those
        /// that `sahf` gives back: SF, ZF, PF and CF each as 0 or 1 at `out[2..6]`, and all five by `lahf` at
        /// `out[7]`.
        pub unsafe extern "sysv64" fn flags(a: u64, b: u64, out: *mut [u8; 8]) {
            let (f, g): (gpr, gpr);
            zero(f);
            zero(g);
            cmp(a, b);
            lahf(f.r16);
            mov([out], f.r16);
            xor(a, a);
            sahf(f.r16);
            sets([out + 2]);
            setz([out + 3]);
            setp([out + 4]);
            setc([out + 5]);
            lahf(g.r16);
            mov([out + 6], g.r16);
        }

        /// Stores each byte of `v` whose byte of `mask` has its high bit set in `out`, and leaves the others.
        pub extern "sysv64" fn store_under(v: &[u8; 16], mask: &[u8; 16], out: &mut [u8; 16]) {
            let (x, m): (ymm, ymm);
            vmovdqu(x.xmm, [v]);
            vmovdqu(m.xmm, [mask]);
            vmaskmovdqu(x.xmm, m.xmm, [out]);
            sfence();
        }

        /// [`store_under`] of each 16 of the `n` bytes at `v` and `mask` to those at `out`, `n` a multiple of 16: the
        /// address in a register that is not `rdi`, with `n` and the index held across it.
        pub unsafe extern "sysv64" fn store_each_under(n: u64, v: *const u8, mask: *const u8, out: *mut u8) {
            let (x, m): (ymm, ymm);
            let i: gpr;
            zero(i);
            label(next);
            cmp(i, n);
            jae(done);
            vmovdqu(x.xmm, [v + i]);
            vmovdqu(m.xmm, [mask + i]);
            vmaskmovdqu(x.xmm, m.xmm, [out + i]);
            add(i, 16);
            jmp(next);
            label(done);
            sfence();
        }

        /// What the string compares make of `a` and `b`, of lengths `la` and `lb` where they take them, under the
        /// control byte `M`, into `out`: each index at 0, 8 and 48 and its flags CF, ZF, SF and OF after it, and each
        /// mask at 16 and 32. `keep`, which comes in `xmm0`, is held across them, and given back.
        #[instances(0x00, 0x0c, 0x1a, 0x39, 0x45, 0x72)]
        pub extern "sysv64" fn compare<const M: u8>(
            keep: f32,
            a: &[u8; 16],
            b: &[u8; 16],
            la: u64,
            lb: u64,
            out: &mut [u8; 56],
        ) -> f32 {
            let (x, y, implicit, explicit): (ymm, ymm, ymm, ymm);
            let (i, e): (gpr, gpr);
            vmovdqu(x.xmm, [a]);
            vmovdqu(y.xmm, [b]);
            vpcmpistri(x.xmm, y.xmm, M, i.r32);
            setc([out + 4]);
            setz([out + 5]);
            sets([out + 6]);
            seto([out + 7]);
            mov([out], i.r32);
            vpcmpistrm(x.xmm, y.xmm, M, implicit.xmm);
            vpcmpestri(x.xmm, y.xmm, M, e.r32, la.r32, lb.r32);
            setc([out + 12]);
            setz([out + 13]);
            sets([out + 14]);
            seto([out + 15]);
            mov([out + 8], e.r32);
            vpcmpestrm(x.xmm, y.xmm, M, explicit.xmm, la.r32, lb.r32);
            vmovdqu([out + 16], implicit.xmm);
            vmovdqu([out + 32], explicit.xmm);
            vpcmpistri(x.xmm, [b], M, i.r32);
            mov([out + 48], i.r32);
            mov(dword[out + 52], 0);
            ret(keep);
        }
    }

    /// `cpuid` gives what Rust's `__cpuid_count` does, of leaves that every core of the CPU answers alike: its vendor,
    /// its features, its brand and its XSAVE state, of subleaves 0 and 2.
    #[test]
    fn cpuid_gives_what_rusts_intrinsic_does() {
        let leaves = [(0, 0), (7, 0), (0xd, 0), (0xd, 2), (0x8000_0002, 0), (0x8000_0003, 0), (0x8000_0004, 0)];
        for (leaf, subleaf) in leaves {
            let mut got = [9; 4];
            registers::identify(u64::from(leaf), u64::from(subleaf), &mut got);
            let want = std::arch::x86_64::__cpuid_count(leaf, subleaf);
            assert_eq!(got, [want.eax, want.ebx, want.ecx, want.edx], "leaf {leaf:#x}, subleaf {subleaf}");
        }
    }

    /// `rdtsc` gives the time stamp Rust's `_rdtsc` does: one after the one read before it, and before the one after.
    #[test]
    fn rdtsc_gives_the_time_stamp() {
        let read = || {
            // SAFETY: every x86-64 CPU has `lfence` and `rdtsc`.
            unsafe {
                std::arch::x86_64::_mm_lfence();
                let t = std::arch::x86_64::_rdtsc();
                std::arch::x86_64::_mm_lfence();
                t
            }
        };
        let (before, got, after) = (read(), registers::stamp(), read());
        assert!(before < got && got < after, "{before} < {got} < {after}");
    }

    /// What names the extended control register a run of a test reads, in a process of its own.
    const READS: &str = "KERNITE_MY_APP_READS";

    /// `xgetbv` gives XCR0 as Rust's `_xgetbv` does, and one the CPU has not stops the process with SIGSEGV.
    #[test]
    fn xgetbv_gives_xcr0_and_faults_on_a_register_the_cpu_has_not() -> Result {
        if !is_x86_feature_detected!("xsave") {
            eprintln!("this cpu lacks XSAVE: skipped");
            return Ok(());
        }
        if std::env::var_os(READS).is_some() {
            // SAFETY: the cpu has XSAVE.
            let got = unsafe { registers::control(100) };
            return Err(format!("XCR100 is {got}").into());
        }
        // SAFETY: the cpu has XSAVE.
        let (got, want) = unsafe { (registers::control(0), std::arch::x86_64::_xgetbv(0)) };
        assert_eq!(got, want);
        let out = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "tests::xgetbv_gives_xcr0_and_faults_on_a_register_the_cpu_has_not", "--test-threads=1"])
            .env(READS, "100")
            .output()?;
        let text = String::from_utf8_lossy(&out.stdout);
        assert_eq!(std::os::unix::process::ExitStatusExt::signal(&out.status), Some(11), "{text}");
        Ok(())
    }

    /// `lahf` gives SF, ZF, AF, PF and CF as `a - b` sets them, and `sahf` gives them back: for each pair of edges.
    #[test]
    fn lahf_gives_the_flags_and_sahf_gives_them_back() {
        let edges = [0, 1, 7, 8, 0xf, 0x10, 0x7f, 0x80, 1 << 63, (1 << 63) - 1, u64::MAX];
        for a in edges {
            for b in edges {
                let mut got = [9; 8];
                // SAFETY: eight bytes behind the pointer; the cpu has LAHF-SAHF, as every x86-64-v2 one does.
                unsafe { registers::flags(a, b, &mut got) };
                let d = a.wrapping_sub(b);
                let (sf, zf) = (u8::from(d >> 63 == 1), u8::from(d == 0));
                let af = u8::from(a & 0xf < b & 0xf);
                let (pf, cf) = (u8::from((d as u8).count_ones().is_multiple_of(2)), u8::from(a < b));
                let ah = sf << 7 | zf << 6 | af << 4 | pf << 2 | 2 | cf;
                assert_eq!(got, [0, ah, sf, zf, pf, cf, 0, ah], "{a:#x} - {b:#x}");
            }
        }
    }

    /// `vmaskmovdqu` stores the bytes its mask says and leaves the others, of 1 000 cases and of 64 in one run.
    #[test]
    fn vmaskmovdqu_stores_under_its_mask() -> Result {
        if !is_x86_feature_detected!("avx") {
            eprintln!("this cpu lacks AVX: skipped");
            return Ok(());
        }
        let bytes: Vec<u8> = carried(2 * 2 * 16 * 1000 / 8, 5).iter().flat_map(|w| w.to_le_bytes()).collect();
        let under = |v: &[u8], m: &[u8], out: &mut [u8]| {
            for ((o, &v), &m) in out.iter_mut().zip(v).zip(m) {
                if m & 0x80 != 0 {
                    *o = v;
                }
            }
        };
        for case in bytes.as_chunks::<32>().0 {
            let [v, m] = <[[u8; 16]; 2]>::try_from(case.as_chunks::<16>().0)?;
            let (mut got, mut want) = ([0x5a; 16], [0x5a; 16]);
            // SAFETY: the cpu has AVX.
            unsafe { registers::store_under(&v, &m, &mut got) };
            under(&v, &m, &mut want);
            assert_eq!(got, want, "{v:x?} under {m:x?}");
        }
        let (v, m) = bytes.split_at(16 * 64);
        let (mut got, mut want) = (vec![0x5a; 16 * 64 + 16], vec![0x5a; 16 * 64 + 16]);
        // SAFETY: the cpu has AVX; `n` bytes behind each pointer, and `out`'s apart from the others.
        unsafe { registers::store_each_under(16 * 64, v.as_ptr(), m.as_ptr(), got.as_mut_ptr()) };
        under(&v[..16 * 64], &m[..16 * 64], &mut want);
        assert_eq!(got, want);
        Ok(())
    }

    /// What Rust's intrinsics make of `a` and `b` under the control byte `M`, as `registers::compare` lays it out.
    #[target_feature(enable = "sse4.2")]
    fn by_intrinsics<const M: i32>(a: &[u8; 16], b: &[u8; 16], la: i32, lb: i32) -> [u8; 56] {
        use std::arch::x86_64::*;
        // SAFETY: 16 bytes behind each pointer.
        let (x, y) = unsafe { (_mm_loadu_si128(a.as_ptr().cast()), _mm_loadu_si128(b.as_ptr().cast())) };
        let mut out = [0; 56];
        let flags = |c: i32, z: i32, s: i32, o: i32| [c as u8, z as u8, s as u8, o as u8];
        let mut put = |at: usize, bytes: &[u8]| {
            if let Some(to) = out.get_mut(at..at + bytes.len()) {
                to.copy_from_slice(bytes);
            }
        };
        put(0, &_mm_cmpistri::<M>(x, y).to_le_bytes());
        let (c, z) = (_mm_cmpistrc::<M>(x, y), _mm_cmpistrz::<M>(x, y));
        put(4, &flags(c, z, _mm_cmpistrs::<M>(x, y), _mm_cmpistro::<M>(x, y)));
        put(8, &_mm_cmpestri::<M>(x, la, y, lb).to_le_bytes());
        let (c, z) = (_mm_cmpestrc::<M>(x, la, y, lb), _mm_cmpestrz::<M>(x, la, y, lb));
        put(12, &flags(c, z, _mm_cmpestrs::<M>(x, la, y, lb), _mm_cmpestro::<M>(x, la, y, lb)));
        for (at, mask) in [(16, _mm_cmpistrm::<M>(x, y)), (32, _mm_cmpestrm::<M>(x, la, y, lb))] {
            let mut bytes = [0; 16];
            // SAFETY: 16 bytes behind the pointer.
            unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), mask) };
            put(at, &bytes);
        }
        put(48, &_mm_cmpistri::<M>(x, y).to_le_bytes());
        out
    }

    /// Each string compare gives what Rust's intrinsic does, its index, mask and flags, of 20 000 pairs of strings of
    /// a small alphabet that end at a zero or at a length of -20 to 20 or the least `i32`, under six control bytes,
    /// with a float held across them in `xmm0`. And each finds a substring where `windows` does.
    #[test]
    fn string_compares_give_what_rusts_intrinsics_do() -> Result {
        if !is_x86_feature_detected!("sse4.2") || !is_x86_feature_detected!("avx") {
            eprintln!("this cpu lacks SSE4.2 or AVX: skipped");
            return Ok(());
        }
        type Compare = unsafe extern "sysv64" fn(f32, &[u8; 16], &[u8; 16], u64, u64, &mut [u8; 56]) -> f32;
        type Reference = unsafe fn(&[u8; 16], &[u8; 16], i32, i32) -> [u8; 56];
        let all: [(Compare, Reference); 6] = [
            (registers::compare::<0x00>, by_intrinsics::<0x00>),
            (registers::compare::<0x0c>, by_intrinsics::<0x0c>),
            (registers::compare::<0x1a>, by_intrinsics::<0x1a>),
            (registers::compare::<0x39>, by_intrinsics::<0x39>),
            (registers::compare::<0x45>, by_intrinsics::<0x45>),
            (registers::compare::<0x72>, by_intrinsics::<0x72>),
        ];
        let words = carried(6 * 20_000, 23);
        for case in words.as_chunks::<6>().0 {
            let [p, q, r, s, la, lb] = *case;
            let byte = |w: u64| (w % 4) as u8;
            let a: [u8; 16] = std::array::from_fn(|i| byte((if i < 8 { p } else { q }) >> (3 * i % 8 * 8)));
            let b: [u8; 16] = std::array::from_fn(|i| byte((if i < 8 { r } else { s }) >> (3 * i % 8 * 8)));
            let length = |w: u64| if w % 41 == 40 { i32::MIN } else { (w % 41) as i32 - 20 };
            let (la, lb) = (length(la), length(lb));
            for (kernel, reference) in all {
                let mut got = [9; 56];
                // SAFETY: the cpu has AVX and SSE4.2.
                let (kept, want) = unsafe {
                    (
                        kernel(2.5, &a, &b, u64::from(la as u32), u64::from(lb as u32), &mut got),
                        reference(&a, &b, la, lb),
                    )
                };
                assert_eq!((kept, got), (2.5, want), "{a:?} and {b:?}, of {la} and {lb}");
            }
        }
        let haystack = *b"abracadabra lamp";
        for needle in [&b"cad"[..], b"abra l", b"lamp", b"zz", b"a"] {
            let mut a = [0; 16];
            a.iter_mut().zip(needle).for_each(|(to, &from)| *to = from);
            let want = haystack.windows(needle.len()).position(|w| w == needle).unwrap_or(16) as u32;
            let mut got = [9; 56];
            // SAFETY: the cpu has AVX and SSE4.2.
            unsafe { registers::compare::<0x0c>(0.0, &a, &haystack, needle.len() as u64, 16, &mut got) };
            let index = |at: usize| got.get(at..at + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
            assert_eq!([index(0), index(8), index(48)], [Some(want); 3], "{needle:?}");
            let first = |at: usize| u128::from_le_bytes(std::array::from_fn(|i| got[at + i])).trailing_zeros().min(16);
            assert_eq!([first(16), first(32)], [want; 2], "{needle:?}");
        }
        Ok(())
    }
}
