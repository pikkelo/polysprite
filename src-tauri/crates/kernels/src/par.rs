//! Small scoped-thread helpers for CPU kernels whose work items are independent.
//!
//! Every helper keeps the result of each item identical to a serial run: items never share
//! mutable state, and results are returned in index order.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Worker count for CPU kernels: `POLYSPRITE_THREADS` if set, else the logical core count.
pub fn threads() -> usize {
    if let Ok(v) = std::env::var("POLYSPRITE_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n >= 1 {
                return n;
            }
        }
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Run `f(i)` for `i in 0..n` on up to `max_threads` threads; results come back in index order.
pub fn par_map<R, F>(n: usize, max_threads: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    let nt = max_threads.max(1).min(n);
    if nt <= 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..nt)
            .map(|_| {
                s.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        local.push((i, f(i)));
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(v) => v,
                Err(e) => std::panic::resume_unwind(e),
            })
            .collect()
    });
    for part in parts {
        for (i, r) in part {
            slots[i] = Some(r);
        }
    }
    slots.into_iter().map(|r| r.expect("par_map slot")).collect()
}

/// Split `data` (rows of `row_len` elements) into contiguous bands and run `f(first_row, band)`
/// on each band in parallel. `f` must only depend on its own band and on shared read-only data.
pub fn par_rows_mut<T, F>(data: &mut [T], row_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if row_len == 0 || data.is_empty() {
        return;
    }
    let rows = data.len() / row_len;
    let nt = threads().min(rows).max(1);
    if nt <= 1 {
        f(0, data);
        return;
    }
    let band_rows = rows.div_ceil(nt);
    std::thread::scope(|s| {
        for (bi, band) in data.chunks_mut(band_rows * row_len).enumerate() {
            let f = &f;
            s.spawn(move || f(bi * band_rows, band));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_map_keeps_index_order() {
        let out = par_map(37, 5, |i| i * i);
        assert_eq!(out, (0..37).map(|i| i * i).collect::<Vec<_>>());
        assert!(par_map(0, 4, |i| i).is_empty());
    }

    #[test]
    fn par_rows_mut_covers_every_row_once() {
        let (h, w) = (53usize, 7usize);
        let mut data = vec![0u32; h * w];
        par_rows_mut(&mut data, w, |y0, band| {
            for (ry, row) in band.chunks_mut(w).enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    *v += ((y0 + ry) * w + x) as u32 + 1;
                }
            }
        });
        assert!(data.iter().enumerate().all(|(i, &v)| v == i as u32 + 1));
    }
}
