//! How a warp's load or store of shared memory passes through the 32 banks of 4 bytes that serve it, as Nsight Compute
//! counts it on an RTX 3050, `sm_86`: GUIDE.md says what is counted. The thread of lane `l` reaches its bytes `l` steps
//! from where the thread of lane 0 does.

use std::collections::BTreeSet;
use std::ops::Range;

/// The threads of a warp, which are consecutive in `tid.x` and run an access together.
pub(crate) const WARP: i64 = 32;

/// The banks of shared memory, and the bytes of a word, which a bank serves one of at a time.
pub(crate) const BANKS: i64 = 32;
pub(crate) const WORD: i64 = 4;

/// The words that some of a warp's threads reach, each by its number from where lane 0's access would start at 0.
type Words = BTreeSet<i64>;

/// What the banks do for an access of a warp.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Passes {
    /// The times it passes through them.
    pub(crate) times: i64,
    /// How many of those are for banks in conflict, as `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` counts them:
    /// the passes past the fewest that the words need.
    pub(crate) conflicts: i64,
}

/// The words that the threads of the lanes `lanes` reach, `size` bytes each, that of lane `l` from `start + step * l`.
fn words(lanes: Range<i64>, start: i64, step: i64, size: i64) -> Words {
    lanes
        .flat_map(|lane| {
            let from = start + step * lane;
            from.div_euclid(WORD)..=(from + size - 1).div_euclid(WORD)
        })
        .collect()
}

/// The passes that serve `words`, one word of each bank at a time: the most words that any bank has.
fn passes(words: &Words) -> i64 {
    let most = (0..BANKS).map(|bank| words.iter().filter(|w| w.rem_euclid(BANKS) == bank).count()).max();
    most.and_then(|n| i64::try_from(n).ok()).unwrap_or(i64::MAX)
}

/// What the banks do for a warp whose `parts` they serve each by itself.
fn served(parts: &[Words]) -> Passes {
    parts.iter().fold(Passes::default(), |all, words| {
        let times = passes(words);
        // A pass serves a word of each bank at most, and there are 32.
        let fewest = i64::try_from(words.len()).map_or(i64::MAX, |n| (n + BANKS - 1) / BANKS);
        Passes { times: all.times + times, conflicts: all.conflicts + times - fewest }
    })
}

/// What the banks do for a load, if `load`, or else a store, of `size` bytes a thread, a power of 2 up to 16, each lane
/// `step` bytes from the lane before. None where it depends on where in a word a warp starts, as it may for 1 or 2
/// bytes a thread.
pub(crate) fn access(load: bool, size: u64, step: i32) -> Option<Passes> {
    // A vector is 128 bits at most, so a thread reaches 1 to 16 bytes at once.
    let size = i64::try_from(size.clamp(1, 16)).ok()?;
    // A warp is served in parts of as many lanes as reach 128 bytes: all 32, 16 or 8.
    let lanes = WARP.min(128 / size);
    let at = |start| {
        let of = |part: i64| words(part * lanes..(part + 1) * lanes, start, i64::from(step), size);
        let parts: Vec<Words> = (0..WARP / lanes).map(of).collect();
        if !load || parts.len() == 1 {
            return served(&parts);
        }
        // A load serves two parts next to each other as one where each of them passes twice at most.
        let pairs = parts.chunks(2).flat_map(|pair| match pair.iter().all(|words| passes(words) <= 2) {
            true => vec![pair.iter().flatten().copied().collect()],
            false => pair.to_vec(),
        });
        served(&pairs.collect::<Vec<_>>())
    };
    // A warp starts at a multiple of the bytes of its access, anywhere in a word where they are fewer than 4.
    let first = at(0);
    (1..WORD / size.min(WORD)).all(|k| at(k * size) == first).then_some(first)
}

/// What the banks do for `ldmatrix` of `count` matrices, each lane's row of 16 bytes `step` bytes from the lane
/// before's: the 8 lanes of each matrix are served by themselves.
pub(crate) fn matrices(count: usize, step: i32) -> Passes {
    let of = |matrix: i64| words(8 * matrix..8 * (matrix + 1), 0, i64::from(step), 16);
    served(&(0..).take(count).map(of).collect::<Vec<_>>())
}
