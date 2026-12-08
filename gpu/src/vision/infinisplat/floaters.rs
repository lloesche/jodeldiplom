//! The floaters InfiniSplat's authors drop from a picture's Gaussians:
//! those whose 16 nearest neighbours are, on average, farther than the
//! mean of that over all of them by more than 2.5 times its spread.

use jodel_tensors::kernels::{par_chunks, threads};

/// The neighbours each point is measured by, and how many spreads past
/// the mean a floater starts.
const NEIGHBOURS: usize = 16;
const SPREADS: f64 = 2.5;
/// The points a leaf of the tree holds at most.
const LEAF: usize = 16;

/// A k-d tree over points: their indices, ordered so each node's points
/// are a run, split at the median along its widest axis.
struct Tree<'a> {
    points: &'a [[f64; 3]],
    order: Vec<u32>,
    nodes: Vec<Node>,
}

/// A node: its run of the order; a split's axis and value and its two
/// children, or a leaf.
struct Node {
    run: (usize, usize),
    split: Option<(usize, f64, usize, usize)>,
}

impl<'a> Tree<'a> {
    fn new(points: &'a [[f64; 3]]) -> Tree<'a> {
        let mut tree = Tree {
            points,
            order: (0..points.len() as u32).collect(),
            nodes: Vec::new(),
        };
        tree.build(0, points.len());
        tree
    }

    /// The node over `order[from..to]`, its index.
    fn build(&mut self, from: usize, to: usize) -> usize {
        let at = self.nodes.len();
        self.nodes.push(Node {
            run: (from, to),
            split: None,
        });
        if to - from <= LEAF {
            return at;
        }
        let points = self.points;
        let run = &mut self.order[from..to];
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &i in run.iter() {
            for a in 0..3 {
                low[a] = low[a].min(points[i as usize][a]);
                high[a] = high[a].max(points[i as usize][a]);
            }
        }
        let axis = (0..3)
            .max_by(|&a, &b| (high[a] - low[a]).total_cmp(&(high[b] - low[b])))
            .unwrap_or(0);
        let mid = run.len() / 2;
        run.select_nth_unstable_by(mid, |&i, &j| {
            points[i as usize][axis].total_cmp(&points[j as usize][axis])
        });
        let value = points[run[mid] as usize][axis];
        let left = self.build(from, from + mid);
        let right = self.build(from + mid, to);
        self.nodes[at].split = Some((axis, value, left, right));
        at
    }

    /// The squared distances from `q` to its `k` nearest points (itself
    /// among them where it is one), nearest first, into `best`.
    fn nearest(&self, q: [f64; 3], k: usize, best: &mut Vec<f64>) {
        best.clear();
        self.visit(0, q, k, best);
    }

    fn visit(&self, node: usize, q: [f64; 3], k: usize, best: &mut Vec<f64>) {
        let n = &self.nodes[node];
        match n.split {
            None => {
                for &i in &self.order[n.run.0..n.run.1] {
                    let p = self.points[i as usize];
                    let d = (0..3).map(|a| (p[a] - q[a]).powi(2)).sum::<f64>();
                    if best.len() < k || d < best[best.len() - 1] {
                        let at = best.partition_point(|&b| b <= d);
                        best.insert(at, d);
                        best.truncate(k);
                    }
                }
            }
            Some((axis, value, left, right)) => {
                let gap = q[axis] - value;
                let (near, far) = if gap < 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                self.visit(near, q, k, best);
                if best.len() < k || gap * gap < best[best.len() - 1] {
                    self.visit(far, q, k, best);
                }
            }
        }
    }
}

/// Which of the Gaussians at `means` are kept: every one not a floater
/// (any not finite are dropped); all of them where fewer than two are
/// finite or none would be kept.
pub fn kept(means: &[[f32; 3]]) -> Vec<bool> {
    let finite: Vec<usize> = (0..means.len())
        .filter(|&i| means[i].iter().all(|v| v.is_finite()))
        .collect();
    if finite.len() < 2 {
        return vec![true; means.len()];
    }
    let points: Vec<[f64; 3]> = finite.iter().map(|&i| means[i].map(f64::from)).collect();
    let tree = Tree::new(&points);
    let k = NEIGHBOURS.min(points.len() - 1) + 1;
    // Each point's mean distance to its neighbours (the nearest, itself,
    // not counted).
    const CHUNK: usize = 4096;
    let mut mean = vec![0.0f64; points.len()];
    par_chunks(&mut mean, CHUNK, threads(), |c, piece| {
        let mut best = Vec::with_capacity(k + 1);
        for (j, out) in piece.iter_mut().enumerate() {
            tree.nearest(points[c * CHUNK + j], k, &mut best);
            *out = best[1..].iter().map(|d| d.sqrt()).sum::<f64>() / (best.len() - 1) as f64;
        }
    });
    let average = mean.iter().sum::<f64>() / mean.len() as f64;
    let spread =
        (mean.iter().map(|m| (m - average).powi(2)).sum::<f64>() / mean.len() as f64).sqrt();
    let threshold = average + SPREADS * spread;
    let mut keep = vec![false; means.len()];
    for (&i, &m) in finite.iter().zip(&mean) {
        keep[i] = m <= threshold;
    }
    if keep.iter().any(|&k| k) {
        keep
    } else {
        vec![true; means.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_are_found_as_by_looking_at_all() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let points: Vec<[f64; 3]> = (0..2000).map(|_| [next(), next() * 3.0, next()]).collect();
        let tree = Tree::new(&points);
        let mut best = Vec::new();
        for q in points.iter().step_by(97) {
            tree.nearest(*q, 17, &mut best);
            let mut all: Vec<f64> = points
                .iter()
                .map(|p| (0..3).map(|a| (p[a] - q[a]).powi(2)).sum())
                .collect();
            all.sort_by(f64::total_cmp);
            assert_eq!(best, all[..17]);
        }
    }

    #[test]
    fn a_point_far_from_the_rest_is_dropped() {
        let mut means: Vec<[f32; 3]> = (0..400)
            .map(|i| [(i % 20) as f32, (i / 20) as f32, 5.0])
            .collect();
        means.push([200.0, 200.0, 5.0]);
        means.push([f32::NAN, 0.0, 0.0]);
        let keep = kept(&means);
        assert!(keep[..400].iter().all(|&k| k));
        assert!(!keep[400] && !keep[401]);
    }
}
