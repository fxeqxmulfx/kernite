//! What the listing of an x86 kernel says its memory moves, held by a program's own test, as GUIDE.md shows.

#[cfg(test)]
mod tests {
    /// Kernels that each read `q` and `s` and add what they read: `sums`, each byte once, in order, as a dot product of
    /// bytes reads; `twice`, `s` twice; and `apart`, 4 bytes of `q` each 64 bytes.
    #[kernite_macros::kernels]
    mod held {
        /// The sums, lane by lane, of `n` times 8 words of `q`, the word of `s` beside each 8 added to each lane.
        pub unsafe extern "sysv64" fn sums(q: *const u32, s: *const u32, n: usize, out: *mut u32) {
            let (i, j): (gpr, gpr);
            zero(i);
            zero(j);
            let (a, sum): (ymm, ymm);
            zero(sum);
            label(top);
            vpbroadcastd(a, [s + j]);
            vpaddd(a, a, [q + i]);
            vpaddd(sum, sum, a);
            add(i, 32);
            add(j, 4);
            dec(n);
            jnz(top);
            vmovdqu([out], sum);
        }

        /// `sums`, that loads each word of `s` twice, and adds it twice.
        pub unsafe extern "sysv64" fn twice(q: *const u32, s: *const u32, n: usize, out: *mut u32) {
            let (i, j): (gpr, gpr);
            zero(i);
            zero(j);
            let (a, sum): (ymm, ymm);
            zero(sum);
            label(top);
            vpbroadcastd(a, [s + j]);
            vpaddd(a, a, [q + i]);
            vpaddd(sum, sum, a);
            vpbroadcastd(a, [s + j]);
            vpaddd(sum, sum, a);
            add(i, 32);
            add(j, 4);
            dec(n);
            jnz(top);
            vmovdqu([out], sum);
        }

        /// The sum of the first word of each of `n` lines of `q` and of `n` words of `s`.
        pub unsafe extern "sysv64" fn apart(q: *const u32, s: *const u32, n: usize, out: *mut u32) {
            let (i, sum): (gpr, gpr);
            zero(i);
            zero(sum);
            label(top);
            add(sum.r32, [q]);
            add(sum.r32, [s + i * 4]);
            add(q, 64);
            inc(i);
            cmp(i, n);
            jb(top);
            mov([out], sum.r32);
        }
    }

    // `once`, as GUIDE.md shows it.
    include!("once_x86.rs");

    /// GUIDE.md shows `once` as it is tested, word for word.
    #[test]
    fn the_guide_shows_once_word_for_word() {
        let shown = format!("```rust\n{}```\n", include_str!("once_x86.rs"));
        assert!(include_str!("../../../GUIDE.md").contains(&shown), "GUIDE.md shows another `once`");
    }

    /// A program holds the pointers it names to the report its listing has, with `once`, which reads the module's
    /// `LISTINGS` alone: a kernel that moves more is refused with the line that says so, each pointer by itself.
    #[test]
    fn a_program_holds_a_pointer_to_use_all_of_each_line_and_read_no_byte_twice() {
        let once = |kernel, pointer| once(held::LISTINGS, kernel, pointer);
        let refused = |says: &str| Err(says.to_string());
        assert_eq!(once("sums", "q"), Ok(()));
        assert_eq!(once("sums", "s"), Ok(()));
        assert_eq!(once("twice", "q"), Ok(()));
        assert_eq!(once("twice", "s"), refused("each byte is read at most twice"));
        let sixteenth = "add sum, [q]: 4 bytes each time round, 64 on, a sixteenth of each line used";
        assert_eq!(once("apart", "q"), refused(sixteenth));
        assert_eq!(once("apart", "s"), Ok(()));
        assert_eq!(once("sums", "out"), refused("vmovdqu [out], sum: 32 bytes, may cross a line"));
        assert_eq!(once("sums", "t"), refused("the report says nothing of `t`"));
    }

    /// The kernels that `once` holds add what they read, on a CPU that has AVX2.
    #[test]
    fn the_held_kernels_add_what_they_read() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("no AVX2 here: skipped");
            return;
        }
        let (q, s): (Vec<u32>, [u32; 4]) = ((0..64).collect(), [0, 100, 200, 300]);
        let lanes = |times: u32| -> [u32; 8] {
            std::array::from_fn(|lane| s.iter().zip(q.chunks(8)).map(|(&s, q)| q[lane] + times * s).sum())
        };
        let mut got = [0; 8];
        // SAFETY: the CPU has AVX2, `q` has the 4 times 8 words that 4 turns read, `s` the 4 words, and `got` 8
        // to write.
        unsafe { held::sums(q.as_ptr(), s.as_ptr(), 4, got.as_mut_ptr()) };
        assert_eq!(got, lanes(1));
        // SAFETY: as above.
        unsafe { held::twice(q.as_ptr(), s.as_ptr(), 4, got.as_mut_ptr()) };
        assert_eq!(got, lanes(2));
        let mut one = 0;
        // SAFETY: `q` has the 4 lines of 16 words that 4 turns reach, `s` 4 words, and `one` is a word to write.
        unsafe { held::apart(q.as_ptr(), s.as_ptr(), 4, &mut one) };
        assert_eq!(one, s.iter().zip(q.chunks(16)).map(|(s, line)| s + line[0]).sum());
    }
}
