//! The parts of slices that a launch gives its threads, and those that the threads take: each element is of one thread,
//! which writes it. The threads are real, and no test holds which of them takes an item.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

use kernite_cpu::{Grid, Items, Rows, launch, launch_parts, most};

type Result<T = (), E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

/// A grid of all the threads that run at once, and how many they are.
fn grid() -> Result<(Grid<'static>, usize)> {
    Ok((Grid::new(1, most()?), most()?))
}

/// Each thread adds to the elements of its part, by rows of one slice and by columns of another, and each element is
/// added to once.
#[test]
fn each_thread_writes_its_own_part_of_each_slice() -> Result {
    let (grid, threads) = grid()?;
    for (rows, width, unit) in [(5, 64, 16), (1, 1000, 7), (3, 2, 16), (0, 8, 8), (100, 1, 1)] {
        let (mut x, mut y, mut who) = (vec![0; rows * width], vec![0; rows * width], vec![usize::MAX; threads]);
        let of = (
            Rows::new(&mut x, width).by_columns(unit),
            Rows::new(&mut y, width).by_rows(unit),
            Rows::new(&mut who, 1).by_rows(1),
        );
        launch_parts(grid, of, |place, (mut x, mut y, mut who)| {
            assert_eq!((x.rows(), y.columns()), (0..rows, 0..width));
            assert!(x.columns().end == width || x.columns().end.is_multiple_of(unit), "{:?}", x.columns());
            for part in [&mut x, &mut y] {
                for row in part.rows() {
                    part.row_mut(row).unwrap_or_default().iter_mut().for_each(|x| *x += 1);
                }
            }
            let thread = place.tid()[0];
            assert_eq!(who.rows(), thread..thread + 1, "the row of a thread, of as many rows as threads");
            who.row_mut(thread).unwrap_or_default().fill(thread);
        })?;
        assert_eq!((x, y), (vec![1; rows * width], vec![1; rows * width]), "{rows} rows of {width}");
        assert_eq!(who, (0..threads).collect::<Vec<_>>());
    }
    Ok(())
}

/// Of blocks of threads along each axis, thread `t` of block `b` has part `b * threads + t` of `blocks * threads`,
/// block and thread each counted along x first, then y, then z: its row of as many.
#[test]
fn each_thread_of_each_block_has_its_own_part() -> Result {
    let most = most()?;
    let shapes = [
        ([1, 1, 1], [12, 1, 1]),
        ([1000, 1, 1], [1, 1, 1]),
        ([1000, 1, 1], [3, 1, 1]),
        ([5, 4, 3], [2, 2, 1]),
        ([3, 1, 2], [2, 1, 2]),
    ];
    for (blocks, threads) in shapes {
        let each: usize = threads.iter().product();
        if each > most {
            eprintln!("blocks of {each} threads: skipped, the process runs {most} at once");
            continue;
        }
        let count = blocks.iter().product::<usize>();
        let mut grid = Grid::new(1, 1);
        (grid.blocks, grid.threads) = (blocks, threads);
        let mut who = vec![[usize::MAX; 2]; count * each];
        launch_parts(grid, Rows::new(&mut who, 1).by_rows(1), |place, mut who| {
            let ([x, y, z], [i, j, k]) = (place.ctaid(), place.tid());
            let block = x + blocks[0] * (y + blocks[1] * z);
            let thread = i + threads[0] * (j + threads[1] * k);
            for row in who.rows() {
                who.row_mut(row).unwrap_or_default().fill([block, thread]);
            }
        })?;
        let want: Vec<_> = (0..count).flat_map(|block| (0..each).map(move |thread| [block, thread])).collect();
        assert_eq!(who, want, "{blocks:?} blocks of {threads:?}");
    }
    Ok(())
}

/// What a thread has of some rows it reads and writes a row at a time, and is none of another's.
#[test]
fn a_thread_has_no_row_that_is_not_here() -> Result {
    let (grid, _) = grid()?;
    let mut x = vec![7; 40];
    launch_parts(grid, Rows::new(&mut x, 10).by_rows(1), |_, mut x| {
        for row in 0..6 {
            let is_here = x.rows().contains(&row);
            assert_eq!(x.row(row), is_here.then_some(&[7; 10][..]));
            assert_eq!(x.row_mut(row).is_some(), is_here);
        }
    })?;
    Ok(())
}

/// Each item is taken once, by one thread, with its part, and the numbers of items of no part are too.
#[test]
fn each_item_is_taken_once_with_its_part() -> Result {
    let (grid, _) = grid()?;
    for (rows, width, tile) in [(4, 12, (2, 4)), (7, 5, (3, 2)), (1, 100, (1, 1)), (0, 5, (1, 1))] {
        let mut x = vec![usize::MAX; rows * width];
        let across = width.div_ceil(tile.1);
        let count = rows.div_ceil(tile.0) * across;
        let (items, numbers) =
            (Items::new(count, Rows::new(&mut x, width).by_tiles(tile.0, tile.1)), Items::new(100, ()));
        let (taken, sum) = (AtomicUsize::new(0), AtomicUsize::new(0));
        launch(grid, |_| {
            for (item, mut part) in &items {
                taken.fetch_add(1, Relaxed);
                for row in part.rows() {
                    let part = part.row_mut(row).unwrap_or_default();
                    assert!(part.iter().all(|x| *x == usize::MAX), "item {item} is taken twice");
                    part.fill(item);
                }
            }
            for (number, ()) in &numbers {
                sum.fetch_add(number, Relaxed);
            }
        })?;
        assert_eq!((taken.into_inner(), sum.into_inner()), (count, 4950));
        let want = (0..rows * width).map(|i| i / width / tile.0 * across + i % width / tile.1);
        assert_eq!(x, want.collect::<Vec<_>>(), "{rows} rows of {width}");
    }
    Ok(())
}

/// Threads of one launch have parts of their own and take items as well, of several slices, one after another.
#[test]
fn threads_have_parts_and_take_items_of_several_slices() -> Result {
    let (grid, threads) = grid()?;
    let (mut a, mut b, mut sums) = (vec![0; 30], vec![0; 70], vec![0; threads]);
    let items = [Items::new(30, Rows::new(&mut a, 1).by_rows(1)), Items::new(7, Rows::new(&mut b, 10).by_rows(1))];
    launch_parts(grid, Rows::new(&mut sums, 1).by_rows(1), |place, mut sums| {
        let mut sum = 0;
        for items in &items {
            for (item, mut part) in items {
                let part = part.row_mut(item).unwrap_or_default();
                part.fill(item);
                sum += part.len() * item;
            }
        }
        sums.row_mut(place.tid()[0]).unwrap_or_default().fill(sum);
    })?;
    assert_eq!(sums.iter().sum::<usize>(), a.iter().sum::<usize>() + b.iter().sum::<usize>());
    assert_eq!((a, b), ((0..30).collect(), (0..70).map(|i| i / 10).collect::<Vec<_>>()));
    Ok(())
}

/// A part outlasts the launch, where a thread leaves it to its caller, and the slice is free when it is gone.
#[test]
fn a_part_that_is_left_to_the_caller_is_still_its_own() -> Result {
    let (grid, threads) = grid()?;
    let mut x = vec![0; threads];
    let parts = Mutex::new(vec![]);
    launch_parts(grid, Rows::new(&mut x, 1).by_rows(1), |_, part| {
        parts.lock().unwrap_or_else(PoisonError::into_inner).push(part);
    })?;
    for mut part in parts.into_inner().unwrap_or_else(PoisonError::into_inner) {
        for row in part.rows() {
            part.row_mut(row).unwrap_or_default().fill(row + 1);
        }
    }
    assert_eq!(x, (1..=threads).collect::<Vec<_>>());
    Ok(())
}
