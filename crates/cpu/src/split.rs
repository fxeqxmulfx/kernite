//! What each thread of a launch has of a slice: a part that is its own, so that it writes it, and rustc checks that it
//! writes no more.

use std::marker::PhantomData;
use std::ops::Range;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::{Error, Grid, Place, launch};

/// What a launch gives its threads parts of: one to each, by [`launch_parts`], or one with each of some items that they
/// take, by [`Items`]. [`Rows`] are split so, and so is a tuple of splits, whose part is a tuple of their parts, and
/// `()`.
///
/// # Safety
///
/// Parts of different numbers, of as many, have no element in common, and no other value has one that they have, a copy
/// of this one say: they are there at once, on several threads.
pub unsafe trait Split: Sync {
    /// A part.
    type Part;

    /// Part `i` of `of`.
    ///
    /// # Safety
    ///
    /// It is asked for once. `i` is less than `of`, which is the same for each part that is asked for.
    unsafe fn part(&self, i: usize, of: usize) -> Self::Part;
}

macro_rules! tuples {
    ($(($($s:ident $n:tt),*))*) => { $(
        // SAFETY: a part is one of each, and parts of different numbers have none of any in common.
        unsafe impl<$($s: Split),*> Split for ($($s,)*) {
            type Part = ($($s::Part,)*);

            #[inline]
            #[allow(clippy::unused_unit, reason = "of no split, the tuple is `()`")]
            unsafe fn part(&self, _i: usize, _of: usize) -> Self::Part {
                // SAFETY: the caller's.
                ($(unsafe { self.$n.part(_i, _of) },)*)
            }
        }
    )* };
}

tuples! {
    ()
    (A 0)
    (A 0, B 1)
    (A 0, B 1, C 2)
    (A 0, B 1, C 2, D 3)
    (A 0, B 1, C 2, D 3, E 4)
    (A 0, B 1, C 2, D 3, E 4, F 5)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7)
}

/// Runs `kernel` on each thread of each block of `grid`, as [`launch`] does, given its place there and its own part of
/// `of`, which it may write: of all the threads of all the blocks, part `block * threads + thread`.
///
/// ```
/// use kernite_cpu::{Grid, Rows, launch_parts, most};
///
/// // 3 rows of 100, of which each thread has some columns, in whole eights, and of as many sums as threads its own.
/// let (mut x, mut sums) = (vec![1.0; 300], vec![0.0; most()?]);
/// let of = (Rows::new(&mut x, 100).by_columns(8), Rows::new(&mut sums, 1).by_rows(1));
/// launch_parts(Grid::new(1, most()?), of, |place, (mut x, mut sums)| {
///     let mut sum = 0.0;
///     for row in x.rows() {
///         for x in x.row_mut(row).unwrap_or_default() {
///             *x += row as f64;
///             sum += *x;
///         }
///     }
///     sums.row_mut(place.tid()[0]).unwrap_or_default().fill(sum);
/// })?;
/// assert_eq!(x, [[1.0; 100], [2.0; 100], [3.0; 100]].concat());
/// assert_eq!(sums.iter().sum::<f64>(), 600.0);
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// rustc refuses a part of what one thread alone may reach, and what is split while its parts are there:
///
/// ```compile_fail,E0277
/// use std::rc::Rc;
///
/// use kernite_cpu::{Grid, Rows, launch_parts};
///
/// let mut x = [Rc::new(1), Rc::new(2)];
/// launch_parts(Grid::new(1, 1), Rows::new(&mut x, 1).by_rows(1), |_, _| ())?;
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// ```compile_fail,E0506
/// use kernite_cpu::{Grid, Rows, launch_parts};
///
/// let mut x = [1, 2];
/// let of = Rows::new(&mut x, 1).by_rows(1);
/// x[0] = 3;
/// launch_parts(Grid::new(1, 1), of, |_, _| ())?;
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
pub fn launch_parts<S: Split>(grid: Grid<'_>, of: S, kernel: impl Fn(&Place, S::Part) + Sync) -> Result<(), Error> {
    launch(grid, |place| {
        let number = |[x, y, z]: [usize; 3], [nx, ny, _]: [usize; 3]| x + nx * (y + ny * z);
        let (nctaid, ntid) = (place.nctaid(), place.ntid());
        let [blocks, threads] = [nctaid, ntid].map(|[x, y, z]| x * y * z);
        let (block, thread) = (number(place.ctaid(), nctaid), number(place.tid(), ntid));
        // SAFETY: the launch, which alone has the split, runs this once on each thread of each block, whose numbers are
        // less than how many they are, and which the launch counts in a `usize`.
        let part = unsafe { of.part(block * threads + thread, blocks * threads) };
        kernel(place, part);
    })
}

/// Items for the threads of a launch to take, each with its own part of a split, by which one thread has each item. A
/// thread takes the next when it has done with one, so that one which the system has put aside holds back what it has
/// alone. They are taken from a reference to them, which is an iterator:
///
/// ```
/// use kernite_cpu::{Grid, Items, Rows, launch, most};
///
/// // 6 items, each a tile of 2 rows of 4 columns, of 4 rows of 12.
/// let mut x = [0; 48];
/// let items = Items::new(6, Rows::new(&mut x, 12).by_tiles(2, 4));
/// launch(Grid::new(1, most()?), |_| {
///     for (item, mut tile) in &items {
///         for row in tile.rows() {
///             tile.row_mut(row).unwrap_or_default().fill(item);
///         }
///     }
/// })?;
/// assert_eq!(x[..12], [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
/// assert_eq!(x[36..], [3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5]);
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
pub struct Items<S> {
    of: S,
    count: usize,
    next: Next,
}

/// The number of the next item to take. Each thread that takes one writes it, so it has the two cache lines that the
/// CPU fetches at once to itself.
#[repr(align(128))]
struct Next(AtomicUsize);

impl<S: Split> Items<S> {
    /// `count` items, of which item `i` has part `i` of `count` of `of`. Of `()`, they are the numbers alone.
    pub fn new(count: usize, of: S) -> Items<S> {
        Items { of, count, next: Next(AtomicUsize::new(0)) }
    }
}

impl<S: Split> Iterator for &Items<S> {
    type Item = (usize, S::Part);

    /// The next item that no thread has taken, and its part; none when none is left.
    #[inline]
    fn next(&mut self) -> Option<(usize, S::Part)> {
        // A try that finds none counts too. There is no time for so many that the count comes round.
        let i = self.next.0.fetch_add(1, Relaxed);
        // SAFETY: the count gives each number once, this one is less than `self.count`, and the split is the items'
        // alone.
        (i < self.count).then(|| (i, unsafe { self.of.part(i, self.count) }))
    }
}

/// Elements in rows, one after another, each as long as another; or some of the rows and columns of such, a rectangle.
/// Its rows and columns have the numbers that they have in the whole.
///
/// ```
/// let mut x = [1, 2, 3, 4, 5, 6, 7];
/// let mut x = kernite_cpu::Rows::new(&mut x, 3);
/// assert_eq!((x.rows(), x.columns(), x.row(2)), (0..2, 0..3, None));
/// x.row_mut(1).unwrap_or_default().fill(0);
/// let (a, b) = x.split_at_column(1);
/// assert_eq!((a.row(0), b.row(0), b.columns()), (Some(&[1][..]), Some(&[2, 3][..]), 1..3));
/// assert_eq!((a.row(1), b.row(1)), (Some(&[0][..]), Some(&[0, 0][..])));
/// ```
pub struct Rows<'a, T> {
    /// The first element of row 0 of the whole.
    first: *mut T,
    /// How many elements it is from a row to the next.
    stride: usize,
    /// The rows and the columns that are here, none of which is past the whole's.
    rows: Range<usize>,
    columns: Range<usize>,
    of: PhantomData<&'a mut [T]>,
}

// SAFETY: it has the elements of its rectangle to itself, as a `&mut [T]` has its own.
unsafe impl<T: Send> Send for Rows<'_, T> {}

// SAFETY: by a reference to it they are read alone.
unsafe impl<T: Sync> Sync for Rows<'_, T> {}

impl<'a, T> Rows<'a, T> {
    /// `elements` in rows of `width`, as many as are whole.
    pub fn new(elements: &'a mut [T], width: usize) -> Rows<'a, T> {
        let rows = elements.len().checked_div(width).unwrap_or(0);
        Rows { first: elements.as_mut_ptr(), stride: width, rows: 0..rows, columns: 0..width, of: PhantomData }
    }

    /// The numbers of the rows that are here.
    #[inline]
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The numbers of the columns that are here.
    #[inline]
    pub fn columns(&self) -> Range<usize> {
        self.columns.clone()
    }

    /// The elements of row `row` in the columns that are here; none if the row is not here.
    #[inline]
    pub fn row(&self, row: usize) -> Option<&[T]> {
        // SAFETY: the elements are of this rectangle, which is borrowed.
        self.rows.contains(&row).then(|| unsafe { slice::from_raw_parts(self.at(row), self.columns.len()) })
    }

    /// The elements of row `row` in the columns that are here, to write; none if the row is not here.
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> Option<&mut [T]> {
        // SAFETY: the elements are of this rectangle, which is borrowed mutably, and has them to itself.
        self.rows.contains(&row).then(|| unsafe { slice::from_raw_parts_mut(self.at(row), self.columns.len()) })
    }

    /// Where the elements of row `row` are, which is here.
    #[inline]
    fn at(&self, row: usize) -> *mut T {
        self.first.wrapping_add(row * self.stride + self.columns.start)
    }

    /// What of it is in the columns before `column`, and what is in the others.
    pub fn split_at_column(self, column: usize) -> (Rows<'a, T>, Rows<'a, T>) {
        let column = column.clamp(self.columns.start, self.columns.end);
        // SAFETY: the two have no column in common, and this is gone.
        unsafe {
            (self.only(self.rows(), self.columns.start..column), self.only(self.rows(), column..self.columns.end))
        }
    }

    /// The rectangle of some of its rows and columns.
    ///
    /// # Safety
    ///
    /// They are here, and no other rectangle that is there has an element of it, nor is this used while it is there.
    #[inline]
    unsafe fn only(&self, rows: Range<usize>, columns: Range<usize>) -> Rows<'a, T> {
        Rows { first: self.first, stride: self.stride, rows, columns, of: PhantomData }
    }

    /// Its rows, split: part `i` of `of` has as many of them as another, but for `unit` at most, in whole units of
    /// `unit`, and all the columns.
    pub fn by_rows(self, unit: usize) -> Shares<'a, T> {
        Shares { share: Share::new(self.rows(), unit), of: self, columns: false }
    }

    /// Its columns, split: part `i` of `of` has as many of them as another, but for `unit` at most, in whole units of
    /// `unit`, and all the rows.
    pub fn by_columns(self, unit: usize) -> Shares<'a, T> {
        Shares { share: Share::new(self.columns(), unit), of: self, columns: true }
    }

    /// Its tiles of `rows` rows and `columns` columns, or fewer, where they are the last: part `i` is tile `i`, of
    /// those of the first rows, and then those of the next. A part past the last tile has no row.
    pub fn by_tiles(self, rows: usize, columns: usize) -> Tiles<'a, T> {
        Tiles { rows: Share::new(self.rows(), rows), columns: Share::new(self.columns(), columns), of: self }
    }
}

/// Numbers, in units to share.
struct Share {
    all: Range<usize>,
    /// How many numbers a unit is, and how many units they are, the last of which may be shorter.
    unit: usize,
    units: usize,
}

impl Share {
    /// The numbers `all`, in units of `unit`, and of 1 if that is 0.
    fn new(all: Range<usize>, unit: usize) -> Share {
        let unit = unit.max(1);
        Share { units: all.len().div_ceil(unit), all, unit }
    }

    /// Part `i` of `of`: each has as many units as another, or one more. Those of greater `i` are after it.
    #[inline]
    fn part(&self, i: usize, of: usize) -> Range<usize> {
        // A CPU divides slowly, and need not where there are parts enough for each to be a unit or none.
        let (each, more) = if of < self.units { (self.units / of, self.units % of) } else { (0, self.units) };
        let at = |i: usize| {
            let from_first = (i * each + i.min(more)).saturating_mul(self.unit);
            self.all.end.min(self.all.start.saturating_add(from_first))
        };
        at(i)..at(i + 1)
    }
}

/// The rows or the columns of some [`Rows`], split, as [`Rows::by_rows`] and [`Rows::by_columns`] give them.
pub struct Shares<'a, T> {
    of: Rows<'a, T>,
    share: Share,
    /// Whether it is the columns that are split.
    columns: bool,
}

// SAFETY: a thread that has a reference to it reaches no element of the rows but by a part, as `Split` says.
unsafe impl<T: Send> Sync for Shares<'_, T> {}

// SAFETY: parts of different numbers have no row in common, or no column, and these have the elements of the rows to
// themselves.
unsafe impl<'a, T: Send> Split for Shares<'a, T> {
    type Part = Rows<'a, T>;

    #[inline]
    unsafe fn part(&self, i: usize, of: usize) -> Rows<'a, T> {
        let mine = self.share.part(i, of);
        let (rows, columns) = if self.columns { (self.of.rows(), mine) } else { (mine, self.of.columns()) };
        // SAFETY: they are of the rows, and no other part has them, which is asked for once: the caller's.
        unsafe { self.of.only(rows, columns) }
    }
}

/// The tiles of some [`Rows`], as [`Rows::by_tiles`] gives them.
pub struct Tiles<'a, T> {
    of: Rows<'a, T>,
    rows: Share,
    columns: Share,
}

// SAFETY: as for `Shares`.
unsafe impl<T: Send> Sync for Tiles<'_, T> {}

// SAFETY: tiles of different numbers have no element in common, and these have the elements of the rows to themselves.
unsafe impl<'a, T: Send> Split for Tiles<'a, T> {
    type Part = Rows<'a, T>;

    #[inline]
    unsafe fn part(&self, i: usize, _of: usize) -> Rows<'a, T> {
        let (down, across) = (self.rows.units, self.columns.units);
        // Past the last, the row is, and its part has none.
        let (row, column) = (i.checked_div(across).unwrap_or(down), i.checked_rem(across).unwrap_or(0));
        // SAFETY: as in `Shares`.
        unsafe { self.of.only(self.rows.part(row, down), self.columns.part(column, across)) }
    }
}

#[cfg(test)]
mod tests {
    use super::{Rows, Share, Split};

    type Result<T = (), E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

    /// The parts of numbers are one after another, all of them together, and whole units, of which each has as many as
    /// another, or one more: of any numbers, also the greatest.
    #[test]
    fn shares_of_numbers_are_whole_units_of_which_each_has_as_many_as_another_or_one_more() {
        let mut seed = 1u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % n
        };
        let ends = [0..0, 7..7, 0..1, 0..usize::MAX, usize::MAX - 3..usize::MAX];
        let random = std::iter::repeat_with(|| {
            let start = below(100);
            (start..start + below(300), below(20), 1 + below(40))
        });
        let cases =
            random.take(2000).chain(ends.iter().flat_map(|all| [0, 1, 5, usize::MAX].map(|u| (all.clone(), u, 3))));
        for (all, unit, of) in cases.collect::<Vec<_>>() {
            let share = Share::new(all.clone(), unit);
            let shares: Vec<_> = (0..of).map(|i| share.part(i, of)).collect();
            let case = format!("{all:?} in units of {unit}, {of} parts: {shares:?}");
            assert_eq!((shares[0].start, shares[of - 1].end), (all.start, all.end), "{case}");
            assert!(shares.windows(2).all(|two| two[0].end == two[1].start), "{case}");
            let unit = unit.max(1);
            assert!(shares.iter().all(|s| s.end == all.end || (s.end - all.start).is_multiple_of(unit)), "{case}");
            let units = shares.iter().map(|s| s.len().div_ceil(unit));
            let (least, most) = (units.clone().min(), units.max());
            assert!(most.unwrap_or_default() - least.unwrap_or_default() <= 1, "{case}");
        }
    }

    /// What has element `i` of `len` in rows of `width`, if `of` parts of `split` have the elements that `part` gives.
    fn owners<'a, S: Split<Part = Rows<'a, usize>>>(split: &S, of: usize) -> Vec<(usize, Vec<usize>)> {
        let part = |i| {
            // SAFETY: each is asked for once, of as many, and dropped before the next is.
            let part = unsafe { split.part(i, of) };
            (i, part.rows().filter_map(|row| part.row(row)).flatten().copied().collect())
        };
        (0..of).map(part).collect()
    }

    /// The columns from 2 on of rows of 7.
    fn rest(x: &mut [usize]) -> Rows<'_, usize> {
        Rows::new(x, 7).split_at_column(2).1
    }

    /// Of 3 rows of 7, whose last two elements are no row, the parts by rows, by columns and by tiles, and those of a
    /// rectangle of them.
    #[test]
    fn rows_are_split_by_rows_by_columns_and_by_tiles() -> Result {
        let mut x: Vec<usize> = (0..23).collect();
        let x = &mut x[..];
        let parts = |of: &[&[usize]]| of.iter().enumerate().map(|(i, x)| (i, x.to_vec())).collect::<Vec<_>>();
        let by = owners(&Rows::new(x, 7).by_rows(2), 2);
        assert_eq!(by, parts(&[&(0..14).collect::<Vec<_>>(), &(14..21).collect::<Vec<_>>()]));
        let by = owners(&Rows::new(x, 7).by_columns(3), 3);
        assert_eq!(by, parts(&[&[0, 1, 2, 7, 8, 9, 14, 15, 16], &[3, 4, 5, 10, 11, 12, 17, 18, 19], &[6, 13, 20]]));
        let by = owners(&Rows::new(x, 7).by_columns(0), 10);
        assert_eq!(by[6..], parts(&[&[], &[], &[], &[], &[], &[], &[6, 13, 20], &[], &[], &[]])[6..]);
        let by = owners(&Rows::new(x, 7).by_tiles(2, 4), 6);
        let tiles: [&[usize]; 6] =
            [&[0, 1, 2, 3, 7, 8, 9, 10], &[4, 5, 6, 11, 12, 13], &[14, 15, 16, 17], &[18, 19, 20], &[], &[]];
        assert_eq!(by, parts(&tiles));
        assert_eq!(owners(&rest(x).by_columns(4), 2)[1], (1, vec![6, 13, 20]));
        assert_eq!(owners(&rest(x).by_tiles(1, 3), 4)[2..], parts(&[&[], &[], &[9, 10, 11], &[12, 13]])[2..]);
        // Of no row or no column there is no part that has an element.
        for width in [0, 24] {
            let mut all = owners(&Rows::new(x, width).by_rows(1), 4);
            all.extend(owners(&Rows::new(x, width).by_columns(1), 4));
            all.extend(owners(&Rows::new(x, width).by_tiles(1, 1), 4));
            assert!(all.iter().all(|(_, part)| part.is_empty()), "rows of {width}: {all:?}");
        }
        Ok(())
    }
}
