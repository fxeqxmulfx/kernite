//! A build that asks for AddressSanitizer's checks, `KERNITE_SANITIZE=address`, linked with LLVM's runtime, reports an
//! x86 kernel's access of memory that is no live block's, its kernel in frame #0, and keeps what the kernel holds
//! across each check. A build that does not ask writes no check.

#![deny(warnings)]

#[kernite_macros::kernels]
pub mod kernels {
    pub static TABLE: global<[u64; 4]> = [1, 2, 3, 4];

    /// Stores `x` at `p[i]`.
    pub unsafe extern "sysv64" fn put(p: *mut u64, i: u64, x: u64) {
        mov([p + i * 8], x);
    }

    /// Stores 1 at the byte `i` of `p`.
    pub unsafe extern "sysv64" fn put8(p: *mut u8, i: u64) {
        mov(byte[p + i], 1);
    }

    /// Stores 1 at the 2 bytes at `p + i`.
    pub unsafe extern "sysv64" fn put16(p: *mut u8, i: u64) {
        mov(word[p + i], 1);
    }

    /// Stores 1 at the 4 bytes at `p + i`.
    pub unsafe extern "sysv64" fn put32(p: *mut u8, i: u64) {
        mov(dword[p + i], 1);
    }

    /// `p[i]`.
    pub unsafe extern "sysv64" fn get(p: *const u64, i: u64) -> u64 {
        let x: gpr;
        mov(x, [p + i * 8]);
        ret(x);
    }

    /// Copies the 32 bytes at `p + i` to `out`.
    pub unsafe extern "sysv64" fn get256(p: *const u8, i: u64, out: *mut u8) {
        let y: ymm;
        vmovdqu(y, [p + i]);
        vmovdqu([out], y);
    }

    /// Adds 1 to `p[i]`, atomically.
    pub unsafe extern "sysv64" fn add_locked(p: *mut u64, i: u64) {
        lock.add(qword[p + i * 8], 1);
    }

    /// Adds 1 to `p[i]`, atomically, and gives what it held.
    pub unsafe extern "sysv64" fn xadd_locked(p: *mut u32, i: u64) -> u64 {
        let x: gpr;
        mov(x, 1);
        lock.xadd([p + i * 4], x.r32);
        ret(x);
    }

    /// Stores `new` at `p[i]` if it holds `old`, and gives what it held.
    pub unsafe extern "sysv64" fn swap_locked(p: *mut u64, i: u64, old: u64, new: u64) -> u64 {
        lock.cmpxchg([p + i * 8], new, old);
        ret(old);
    }

    /// Adds 1 to the 16 bytes at `p`, atomically.
    pub unsafe extern "sysv64" fn add16(p: *mut u128) {
        let (low, high, new_low, new_high): (gpr, gpr, gpr, gpr);
        mov(low, [p]);
        mov(high, [p + 8]);
        label(again);
        mov(new_low, low);
        mov(new_high, high);
        add(new_low, 1);
        adc(new_high, 0);
        lock.cmpxchg16b([p], new_high, new_low, high, low);
        jne(again);
    }

    /// Stores the 16 bytes of `new` at `p` where it holds those of `old`, each a low half and a high one, and gives 1
    /// where it did.
    pub unsafe extern "sysv64" fn swap16(p: *mut u128, low: u64, high: u64, new_low: u64, new_high: u64) -> u64 {
        let done: gpr;
        mov(done, 0);
        lock.cmpxchg16b([p], new_high, new_low, high, low);
        sete(done.r8);
        ret(done);
    }

    /// Sets bit `i` of those at `p`.
    pub unsafe extern "sysv64" fn set_bit(p: *mut u64, i: u64) {
        bts(qword[p], i);
    }

    /// Bit `i` of those at `p`, plus 2 where the flag that the kernel set before it read the bit is set still, plus 4
    /// times `i`: what is told of a load keeps the flags and the registers.
    pub unsafe extern "sysv64" fn test_bit(p: *const u64, i: u64) -> u64 {
        let (bit, still): (gpr, gpr);
        mov(bit, 0);
        mov(still, 0);
        cmp(i, i);
        bt(qword[p], i);
        sete(still.r8);
        adc(bit, 0);
        lea(bit, [bit + still * 2]);
        lea(bit, [bit + i * 4]);
        ret(bit);
    }

    /// The four `u32` at `p` that the sign bits of `m` say, and zeros for the others, to `out`.
    pub unsafe extern "sysv64" fn masked(p: *const u32, m: *const [u32; 4], out: *mut u32) {
        let (mask, x): (ymm, ymm);
        vmovdqu(mask.xmm, [m]);
        vpmaskmovd(x.xmm, mask.xmm, [p]);
        vmovdqu([out], x.xmm);
    }

    /// `p[idx[j]]` for each `j` whose sign bit of `m` is set, and zeros for the others, to `out`.
    pub unsafe extern "sysv64" fn gathered(p: *const u32, idx: *const [u32; 4], m: *const [u32; 4], out: *mut u32) {
        let (index, mask, x): (ymm, ymm, ymm);
        vmovdqu(index.xmm, [idx]);
        vmovdqu(mask.xmm, [m]);
        vpxor(x.xmm, x.xmm, x.xmm);
        vpgatherdd(x.xmm, [p + index.xmm * 4], mask.xmm);
        vmovdqu([out], x.xmm);
    }

    /// The bytes of `x` whose byte of `m` has its high bit set, stored at `p`.
    pub unsafe extern "sysv64" fn byte_masked(x: *const [u8; 16], m: *const [u8; 16], p: *mut u8) {
        let (v, mask): (ymm, ymm);
        vmovdqu(v.xmm, [x]);
        vmovdqu(mask.xmm, [m]);
        vmaskmovdqu(v.xmm, mask.xmm, [p]);
        sfence();
    }

    /// The numbers of three limbs at `p` and `q`, added into `out`, with a check between each add and the next.
    pub unsafe extern "sysv64" fn add3(p: *const u64, q: *const u64, out: *mut u64) {
        let (a, b, c): (gpr, gpr, gpr);
        mov(a, [p]);
        mov(b, [p + 8]);
        mov(c, [p + 16]);
        add(a, [q]);
        adc(b, [q + 8]);
        adc(c, [q + 16]);
        mov([out], a);
        mov([out + 8], b);
        mov([out + 16], c);
    }

    /// The numbers of two limbs at `p` and `q`, and at `p + 16` and `q + 16`, each pair added into `out`, one chain by
    /// the carry flag and one by the overflow flag, with a check between each add and the next.
    pub unsafe extern "sysv64" fn two_chains(p: *const u64, q: *const u64, out: *mut u64) {
        let (a, b, c, d, z): (gpr, gpr, gpr, gpr, gpr);
        mov(a, [p]);
        mov(b, [p + 8]);
        mov(c, [p + 16]);
        mov(d, [p + 24]);
        xor(z.r32, z.r32);
        adcx(a, [q]);
        adox(c, [q + 16]);
        adcx(b, [q + 8]);
        adox(d, [q + 24]);
        mov([out], a);
        mov([out + 8], b);
        mov([out + 16], c);
        mov([out + 24], d);
    }

    /// The sum of the `n` first of `p`, which reads the one past them: each load, and its check, between the compare
    /// and its jump.
    pub unsafe extern "sysv64" fn sum(p: *const u64, n: u64) -> u64 {
        let (i, s, x): (gpr, gpr, gpr);
        xor(i, i);
        xor(s, s);
        label(next);
        cmp(i, n);
        mov(x, [p + i * 8]);
        jae(done);
        add(s, x);
        inc(i);
        jmp(next);
        label(done);
        ret(s);
    }

    /// The sum of the first 18 of `p`, each a variable held while `out` is stored to: more than there are registers.
    pub unsafe extern "sysv64" fn many(p: *const u64, out: *mut u64) -> u64 {
        let (a, b, c, d, e, f, g, h, i): (gpr, gpr, gpr, gpr, gpr, gpr, gpr, gpr, gpr);
        let (j, k, l, m, n, o, q, r, s): (gpr, gpr, gpr, gpr, gpr, gpr, gpr, gpr, gpr);
        mov(a, [p]);
        mov(b, [p + 8]);
        mov(c, [p + 16]);
        mov(d, [p + 24]);
        mov(e, [p + 32]);
        mov(f, [p + 40]);
        mov(g, [p + 48]);
        mov(h, [p + 56]);
        mov(i, [p + 64]);
        mov(j, [p + 72]);
        mov(k, [p + 80]);
        mov(l, [p + 88]);
        mov(m, [p + 96]);
        mov(n, [p + 104]);
        mov(o, [p + 112]);
        mov(q, [p + 120]);
        mov(r, [p + 128]);
        mov(s, [p + 136]);
        mov(qword[out], 0);
        add(a, b);
        add(a, c);
        add(a, d);
        add(a, e);
        add(a, f);
        add(a, g);
        add(a, h);
        add(a, i);
        add(a, j);
        add(a, k);
        add(a, l);
        add(a, m);
        add(a, n);
        add(a, o);
        add(a, q);
        add(a, r);
        add(a, s);
        ret(a);
    }

    /// The four vectors of 8 floats at `p`, held across a store to `out`, added into `out`.
    pub unsafe extern "sysv64" fn vectors(p: *const f32, out: *mut f32) {
        let (a, b, c, d): (ymm, ymm, ymm, ymm);
        vmovups(a, [p]);
        vmovups(b, [p + 32]);
        vmovups(c, [p + 64]);
        vmovups(d, [p + 96]);
        vmovups([out], a);
        vaddps(a, a, b);
        vaddps(c, c, d);
        vaddps(a, a, c);
        vmovups([out], a);
    }

    /// `x`, held in the register it comes in across a store to `p`.
    pub unsafe extern "sysv64" fn keeps(x: f64, p: *mut u8) -> f64 {
        mov(byte[p], 1);
        ret(x);
    }

    /// A static and a word of the stack, which are proven: no check.
    pub unsafe extern "sysv64" fn proven(x: u64) -> u64 {
        let t: local<[u64; 2]>;
        let y: gpr;
        mov([t + 8], x);
        mov(y, [t + 8]);
        add(y, [TABLE + 8]);
        ret(y);
    }

    /// `xs[i]`, or 0 past its end, which is proven: no check.
    pub extern "sysv64" fn safe_get(xs: &[u64], i: usize) -> u64 {
        let x: gpr;
        mov(x, 0);
        cmp(i, xs.len);
        jae(past);
        mov(x, [xs + i * 8]);
        label(past);
        ret(x);
    }

    /// The sum of `xs`, which is proven: no check.
    pub extern "sysv64" fn safe_sum(xs: &[u64; 4]) -> u64 {
        let s: gpr;
        mov(s, [xs]);
        add(s, [xs + 8]);
        add(s, [xs + 16]);
        add(s, [xs + 24]);
        ret(s);
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::kernels::*;

    /// Whether the build asks for the checks.
    fn asked() -> bool {
        option_env!("KERNITE_SANITIZE") == Some("address")
    }

    /// The listing of kernel `name`.
    fn listing(name: &str) -> &'static str {
        LISTINGS.iter().find(|&&(n, _)| n == name).map(|&(_, text)| text).unwrap_or_else(|| panic!("no {name}"))
    }

    #[test]
    fn each_access_through_a_pointer_is_checked_and_none_that_is_proven() {
        for name in ["put", "put8", "put16", "put32", "get", "get256", "add_locked", "xadd_locked", "swap_locked"] {
            assert_eq!(listing(name).contains("call __asan_"), asked(), "{}", listing(name));
        }
        for name in ["proven", "safe_sum", "safe_get"] {
            assert!(!listing(name).contains("__asan"), "{}", listing(name));
        }
        // Where a kernel holds a vector, each check saves all 16 and restores them: the runtime may change any, as
        // ThreadSanitizer's may, which this fixture also runs its kernels with.
        let sanitized = matches!(option_env!("KERNITE_SANITIZE"), Some("address" | "thread"));
        for (name, i) in ["vectors", "keeps"].into_iter().flat_map(|name| (0..16).map(move |i| (name, i))) {
            let saved = format!("vmovups ymmword ptr [rsp + {}], ymm{i}", 32 * i);
            let restored = format!("vmovups ymm{i}, ymmword ptr [rsp + {}]", 32 * i);
            let text = listing(name);
            assert_eq!((text.contains(&saved), text.contains(&restored)), (sanitized, sanitized), "{name}: {text}");
        }
    }

    #[test]
    fn each_kernel_gives_what_it_does_unchecked() {
        let mut v = vec![0u64; 4];
        // SAFETY: each access is inside the block it is of, and each block lives across the calls.
        unsafe {
            put(v.as_mut_ptr(), 3, 7);
            put8(v.as_mut_ptr().cast(), 0);
            put16(v.as_mut_ptr().cast(), 2);
            put32(v.as_mut_ptr().cast(), 4);
            assert_eq!(v, [0x1_0001_0001, 0, 0, 7]);
            assert_eq!(get(v.as_ptr(), 3), 7);
            let bytes: Vec<u8> = (0..48).collect();
            let mut out = [0u8; 32];
            get256(bytes.as_ptr(), 16, out.as_mut_ptr());
            assert_eq!(out[..], bytes[16..]);
            add_locked(v.as_mut_ptr(), 3);
            let mut words = vec![5u32; 2];
            assert_eq!((v[3], xadd_locked(words.as_mut_ptr(), 1), words[1]), (8, 5, 6));
            assert_eq!((swap_locked(v.as_mut_ptr(), 3, 8, 9), v[3]), (8, 9));
            assert_eq!((swap_locked(v.as_mut_ptr(), 3, 8, 1), v[3]), (9, 9));
            let mut wide = vec![u128::from(u64::MAX); 1];
            add16(wide.as_mut_ptr());
            assert_eq!(wide[0], 1 << 64);
            assert_eq!((swap16(wide.as_mut_ptr(), 0, 1, 5, 6), swap16(wide.as_mut_ptr(), 0, 1, 7, 8)), (1, 0));
            assert_eq!(wide[0], 6 << 64 | 5);
            set_bit(v.as_mut_ptr(), 64 * 2 + 5);
            assert_eq!(v[2], 32);
            assert_eq!(test_bit(v.as_ptr(), 64 * 2 + 5), 1 + 2 + 4 * (64 * 2 + 5));
            assert_eq!(test_bit(v.as_ptr(), 64 * 2 + 4), 2 + 4 * (64 * 2 + 4));

            let three = [10u32, 11, 12];
            let mut got = [9u32; 4];
            masked(three.as_ptr(), &[!0, 0, !0, 0], got.as_mut_ptr());
            assert_eq!(got, [10, 0, 12, 0]);
            gathered(three.as_ptr(), &[2, 0, 1, 7], &[!0, !0, 0, 0], got.as_mut_ptr());
            assert_eq!(got, [12, 10, 0, 0]);

            // The bytes past the 8 of the block are not stored, nor checked.
            let (x, mut stored) = ([7u8; 16], vec![0u8; 8]);
            byte_masked(&x, &std::array::from_fn(|i| if i < 8 { 0x80 } else { 0x7f }), stored.as_mut_ptr());
            assert_eq!(stored, [7; 8]);

            let (p, q) = ([u64::MAX, 1 << 63, 3], [1u64, 1 << 63, 4]);
            let mut sum3 = [0u64; 3];
            add3(p.as_ptr(), q.as_ptr(), sum3.as_mut_ptr());
            assert_eq!(sum3, [0, 1, 8]);
            let (p, q) = ([u64::MAX, 5, u64::MAX, 6], [2u64, 7, 3, 8]);
            let mut two = [0u64; 4];
            two_chains(p.as_ptr(), q.as_ptr(), two.as_mut_ptr());
            assert_eq!(two, [1, 13, 2, 15]);
            let numbers: Vec<u64> = (1..=19).collect();
            assert_eq!((sum(numbers.as_ptr(), 18), many(numbers.as_ptr(), v.as_mut_ptr()), v[0]), (171, 171, 0));
            let floats: Vec<f32> = (0..32).map(|i| i as f32).collect();
            let mut summed = [0f32; 8];
            vectors(floats.as_ptr(), summed.as_mut_ptr());
            assert_eq!(summed, std::array::from_fn(|i| (4 * i + 48) as f32));
            let mut byte = 0u8;
            assert_eq!((keeps(2.5, &mut byte), byte), (2.5, 1));
            assert_eq!((proven(40), safe_sum(&[1, 2, 3, 4])), (42, 10));
            assert_eq!((safe_get(&[7, 8], 1), safe_get(&[7, 8], 2)), (8, 0));
        }
    }

    /// What names the bad access a run makes, in a process of its own.
    const CASE: &str = "KERNITE_ASAN_CASE";

    /// Each bad access: what names it, what AddressSanitizer says of it, and its kernel.
    const CASES: [(&str, &str, &str, &str); 14] = [
        ("put", "heap-buffer-overflow", "WRITE of size 8", "put"),
        ("put8", "heap-buffer-overflow", "WRITE of size 1", "put8"),
        ("put16", "heap-buffer-overflow", "WRITE of size 2", "put16"),
        ("put32", "heap-buffer-overflow", "WRITE of size 4", "put32"),
        ("freed", "heap-use-after-free", "READ of size 8", "get"),
        ("get256", "heap-buffer-overflow", "READ of size 32", "get256"),
        ("add_locked", "heap-buffer-overflow", "WRITE of size 8", "add_locked"),
        ("xadd_locked", "heap-buffer-overflow", "WRITE of size 4", "xadd_locked"),
        ("swap_locked", "heap-buffer-overflow", "WRITE of size 8", "swap_locked"),
        ("swap16", "heap-buffer-overflow", "WRITE of size 16", "swap16"),
        ("set_bit", "heap-buffer-overflow", "WRITE of size 8", "set_bit"),
        ("masked", "heap-buffer-overflow", "READ of size 4", "masked"),
        ("gathered", "heap-buffer-overflow", "READ of size 4", "gathered"),
        ("byte_masked", "heap-buffer-overflow", "WRITE of size 1", "byte_masked"),
    ];

    /// Makes the bad access `case` names.
    fn make(case: &str) {
        let mut v = vec![0u64; 4];
        let p = v.as_mut_ptr();
        let mut words = vec![0u32; 4];
        let mut got = [0u32; 4];
        // SAFETY: none: each reaches past a block, or one freed, on purpose, for the runtime to stop it.
        unsafe {
            match case {
                "put" => put(p, 4, 1),
                "put8" => put8(p.cast(), 32),
                "put16" => put16(p.cast(), 32),
                "put32" => put32(p.cast(), 32),
                "freed" => {
                    drop(v);
                    get(p, 0);
                }
                "get256" => {
                    let bytes = vec![0u8; 48];
                    get256(bytes.as_ptr(), 24, got.as_mut_ptr().cast::<u8>());
                }
                "add_locked" => add_locked(p, 4),
                "xadd_locked" => {
                    xadd_locked(words.as_mut_ptr(), 4);
                }
                "swap_locked" => {
                    swap_locked(p, 4, 0, 1);
                }
                "swap16" => {
                    let mut wide = vec![0u128; 1];
                    swap16(wide.as_mut_ptr().add(1), 0, 0, 1, 1);
                }
                "set_bit" => set_bit(p, 64 * 4),
                "masked" => masked(words.as_ptr().add(1), &[0, 0, 0, !0], got.as_mut_ptr()),
                "gathered" => gathered(words.as_ptr(), &[0, 4, 1, 2], &[!0; 4], got.as_mut_ptr()),
                "byte_masked" => {
                    let mut eight = vec![0u8; 8];
                    byte_masked(&[1; 16], &[0x80; 16], eight.as_mut_ptr());
                }
                other => panic!("no case {other}"),
            }
        }
    }

    #[test]
    fn each_bad_access_is_reported_with_its_kernel() {
        if !asked() {
            return;
        }
        if let Ok(case) = std::env::var(CASE) {
            make(&case);
            panic!("{case} was not reported");
        }
        let exe = std::env::current_exe().unwrap_or_else(|e| panic!("{e}"));
        for (case, kind, access, kernel) in CASES {
            let out = Command::new(&exe)
                .args(["--exact", "tests::each_bad_access_is_reported_with_its_kernel", "--test-threads=1"])
                .env(CASE, case)
                // Where it is set, the symbolizer asks that server for each library's debug info, over the network.
                .env_remove("DEBUGINFOD_URLS")
                .output()
                .unwrap_or_else(|e| panic!("{e}"));
            let said = String::from_utf8_lossy(&out.stderr);
            let frame = said.lines().find(|line| line.trim_start().starts_with("#0 ")).unwrap_or_default();
            assert!(!out.status.success(), "{case}: {said}");
            assert!(said.contains(&format!("AddressSanitizer: {kind}")) && said.contains(access), "{case}: {said}");
            assert!(frame.contains(&format!("asan::kernels::{kernel}")), "{case}: {frame}\n{said}");
        }
    }
}
