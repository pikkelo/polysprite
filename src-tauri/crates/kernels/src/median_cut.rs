//! Median-cut RGB quantization for palette exports.
//!
//! The split weights, ordering and tie rules match Pillow's MEDIANCUT mode (Quant.c / QuantHeap.c).

use std::cmp::Reverse;
use std::collections::HashMap;

const MAX_GROUPS: usize = 65_536;
type Rgb = [u8; 3];

#[derive(Clone, Copy, Default)]
struct Sample {
    count: u32,
    sum: [u64; 3],
}

struct ColorBox {
    colors: Vec<Rgb>,
    count: u32,
}

impl ColorBox {
    fn split(self, samples: &HashMap<Rgb, Sample>) -> [Self; 2] {
        let mut lo = [u8::MAX; 3];
        let mut hi = [0; 3];
        for rgb in &self.colors {
            for channel in 0..3 {
                lo[channel] = lo[channel].min(rgb[channel]);
                hi[channel] = hi[channel].max(rgb[channel]);
            }
        }
        let weights = [77, 150, 29];
        let axis = (0..3)
            .max_by_key(|&channel| {
                (u32::from(hi[channel] - lo[channel]) * weights[channel], Reverse(channel))
            })
            .unwrap();
        let mut colors = self.colors;
        colors.sort_unstable_by_key(|rgb| Reverse(rgb[axis]));
        let mut left_count = 0;
        let mut split = 0;
        let mut cutoff = None;
        for rgb in &colors {
            if cutoff.is_some_and(|cutoff| cutoff != rgb[axis]) {
                break;
            }
            split += 1;
            left_count += samples[rgb].count;
            if left_count > self.count / 2 {
                cutoff = Some(rgb[axis]);
            }
        }
        // A dominant channel value can put every sample on the left. Keep the minimum group apart.
        if split == colors.len() {
            split = colors.partition_point(|rgb| rgb[axis] > lo[axis]);
            left_count = colors[..split].iter().map(|rgb| samples[rgb].count).sum();
        }
        let right = colors.split_off(split);
        [
            Self { colors, count: left_count },
            Self { colors: right, count: self.count - left_count },
        ]
    }
}

/// Max heap ordered by population. On removal an equal child moves up, with the left child winning
/// a tie between children. This order matters when equally populated boxes compete for a split.
fn push_box(heap: &mut Vec<(usize, u32)>, entry: (usize, u32)) {
    let mut slot = heap.len();
    heap.push(entry);
    while slot > 0 && heap[(slot - 1) / 2].1 < entry.1 {
        heap[slot] = heap[(slot - 1) / 2];
        slot = (slot - 1) / 2;
    }
    heap[slot] = entry;
}

fn pop_box(heap: &mut Vec<(usize, u32)>) -> Option<usize> {
    let (index, _) = *heap.first()?;
    let tail = heap.pop().unwrap();
    if heap.is_empty() {
        return Some(index);
    }
    let mut slot = 0;
    while 2 * slot + 1 < heap.len() {
        let left = 2 * slot + 1;
        let right = left + 1;
        let child = if right < heap.len() && heap[right].1 > heap[left].1 {
            right
        } else {
            left
        };
        if tail.1 > heap[child].1 {
            break;
        }
        heap[slot] = heap[child];
        slot = child;
    }
    heap[slot] = tail;
    Some(index)
}

fn squared_distance(a: Rgb, b: Rgb) -> u32 {
    (0..3).map(|i| u32::from(a[i].abs_diff(b[i])).pow(2)).sum()
}

/// Return palette and indices in input-pixel order for packed RGB bytes.
pub fn quantize(rgb: &[u8], colors: usize) -> Result<(Vec<Rgb>, Vec<u8>), &'static str> {
    if rgb.is_empty() || rgb.len() % 3 != 0 || rgb.len() / 3 > u32::MAX as usize
        || !(1..=256).contains(&colors)
    {
        return Err("Expected packed RGB pixels and a palette of 1 to 256 colors.");
    }
    let pixels = || rgb.chunks_exact(3).map(|p| [p[0], p[1], p[2]]);
    let (shift, samples) = (0..=7)
        .find_map(|shift| {
            let mut bins = HashMap::<Rgb, Sample>::new();
            for rgb in pixels() {
                let sample = bins.entry(rgb.map(|v| v >> shift)).or_default();
                sample.count += 1;
                for (sum, value) in sample.sum.iter_mut().zip(rgb) {
                    *sum += u64::from(value);
                }
                if bins.len() > MAX_GROUPS {
                    return None;
                }
            }
            Some((shift, bins))
        })
        .expect("at one bit per channel the histogram has at most eight entries");

    let root = ColorBox { colors: samples.keys().copied().collect(), count: (rgb.len() / 3) as u32 };
    let mut heap = vec![(0, root.count)];
    let mut boxes = vec![root];
    let mut leaves = vec![0];
    while leaves.len() < colors {
        let Some(index) = pop_box(&mut heap) else { break };
        if boxes[index].colors.len() == 1 {
            continue;
        }
        let current = ColorBox {
            colors: std::mem::take(&mut boxes[index].colors),
            count: boxes[index].count,
        };
        let children = current.split(&samples);
        let first = boxes.len();
        for new_box in children {
            push_box(&mut heap, (boxes.len(), new_box.count));
            boxes.push(new_box);
        }
        let slot = leaves.iter().position(|&leaf| leaf == index).unwrap();
        leaves.splice(slot..=slot, [first, first + 1]);
    }

    let mut palette = Vec::with_capacity(leaves.len());
    let mut home = HashMap::with_capacity(samples.len());
    for (index, leaf) in leaves.into_iter().enumerate() {
        let color_box = &boxes[leaf];
        let mut sum = [0; 3];
        for rgb in &color_box.colors {
            home.insert(*rgb, index);
            for (total, value) in sum.iter_mut().zip(samples[rgb].sum) {
                *total += value;
            }
        }
        let count = u64::from(color_box.count);
        palette.push(sum.map(|total| ((total + count / 2) / count) as u8));
    }

    // Visit nearest palette entries to the original box first. Strict improvement retains the
    // original entry on equal distances and makes reassignment between other ties deterministic.
    let neighbors: Vec<Vec<(u32, usize)>> = palette.iter().map(|&color| {
        let mut row: Vec<_> = palette.iter().enumerate()
            .map(|(index, &other)| (squared_distance(color, other), index)).collect();
        row.sort_unstable();
        row
    }).collect();
    let mut mapped = HashMap::new();
    let indices = pixels().map(|rgb| {
        *mapped.entry(rgb).or_insert_with(|| {
            let mut best = home[&rgb.map(|v| v >> shift)];
            let mut distance = squared_distance(rgb, palette[best]);
            let threshold = 4 * distance;
                for &(separation, index) in &neighbors[best] {
                if separation > threshold {
                    break;
                }
                let candidate = squared_distance(rgb, palette[index]);
                if candidate < distance {
                    (best, distance) = (index, candidate);
                }
            }
            best as u8
        })
    }).collect();
    Ok((palette, indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_and_pixel_indices_match_pillow_median_cut() {
        let rgb = [
            [10, 15, 20], [10, 15, 20], [15, 12, 35], [110, 120, 130],
            [130, 140, 110], [105, 100, 115], [14, 20, 25], [105, 140, 115],
            [90, 50, 30], [100, 60, 40], [20, 140, 36], [120, 14, 118],
        ];
        let (palette, indices) = quantize(rgb.as_flattened(), 4).unwrap();
        assert_eq!(palette, [[91, 135, 98], [98, 70, 62], [50, 15, 59], [10, 15, 20]]);
        assert_eq!(indices, [3, 3, 3, 0, 0, 0, 3, 0, 1, 1, 0, 1]);
    }
}
