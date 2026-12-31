/*
 * // Copyright (c) Radzivon Bartoshyk 10/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

//! Visiting orders for point sets coded as one absolute position followed by
//! signed deltas (spline starts, patch occurrences): an open Hamiltonian path
//! priced by the hybrid-uint tokens it emits.

use crate::coder_scratch::CoderScratch;
use crate::entropy::{pack_signed, uint_encode};
use crate::shared_sort::SharedSort;
use crate::thread_pool::ThreadPool;
use std::cmp::Reverse;
use std::sync::Mutex;

const ALPHABET: usize = 128;
const HELD_KARP_MAX: usize = 9;
const NEIGHBORS: usize = 8;
const AXIS_STEPS: usize = 2;
// The nearest points plus predecessors and successors in both axis orders.
const MAX_NEIGHBORS: usize = NEIGHBORS + 4 * AXIS_STEPS;
const OR_OPT_SEGMENT: usize = 3;
const MAX_ROUNDS: usize = 8;
const MAX_POINTS: usize = 1 << 16;
const MIN_GAIN: f64 = 1e-3;
// A power of two for the combined bounds check in PathCost::step.
const STEP_RADIUS: i32 = 8192;

pub(crate) type Pos = (i32, i32);

/// Bits of a value in one context: the token's share of a histogram plus the
/// raw bits below it.
#[derive(Clone)]
pub(crate) struct Prices {
    tokens: [f32; ALPHABET],
    steps: Vec<f32>,
    exact_sums: bool,
}

impl Prices {
    pub(crate) fn learn(values: impl IntoIterator<Item = u32>) -> Self {
        let mut counts = [0u32; ALPHABET];
        let mut total = 0u32;
        let mut top = 0usize;
        for v in values {
            let t = (uint_encode(v).0 as usize).min(ALPHABET - 1);
            counts[t] += 1;
            total += 1;
            top = top.max(t);
        }
        // Half a count on every token up to just past the largest seen; each
        // token beyond that costs a bit more than the last.
        let span = (top + 3).min(ALPHABET);
        let denom = total as f32 + 0.5 * span as f32;
        let mut bits = [0f32; ALPHABET];
        for (t, b) in bits.iter_mut().enumerate() {
            *b = if t < span {
                (denom / (counts[t] as f32 + 0.5)).log2()
            } else {
                (denom / 0.5).log2() + (t + 1 - span) as f32
            };
        }
        Self {
            tokens: bits,
            steps: Vec::new(),
            exact_sums: false,
        }
    }

    #[inline]
    pub(crate) fn bits(&self, value: u32) -> f32 {
        let (token, nbits, _) = uint_encode(value);
        self.tokens[(token as usize).min(ALPHABET - 1)] + nbits as f32
    }

    // Only the local search reuses prices enough to warrant a table.
    // Index it by signed difference so neither axis needs zigzag encoding
    // in the inner loop, and share it across sets for this pricing round.
    fn cache_steps(&mut self) {
        self.steps = (-STEP_RADIUS..STEP_RADIUS)
            .map(|d| self.bits(pack_signed(d)))
            .collect();
        // Every f32 axis price in this range is a multiple of 2^-24.
        // Even 2 * MAX_POINTS of them fit exactly in 49 bits, so path
        // differences computed from suffixes and prefixes agree in f64.
        self.exact_sums = self.steps.iter().all(|v| (0.5..=256.0).contains(v));
    }
}

/// Prices of the first (absolute) position and of every later delta.
pub(crate) struct PathCost<'a> {
    pub(crate) first: &'a Prices,
    pub(crate) delta: &'a Prices,
}

impl PathCost<'_> {
    #[inline]
    fn first(&self, p: Pos) -> f32 {
        self.first.bits(p.0 as u32) + self.first.bits(p.1 as u32)
    }

    #[inline]
    fn step(&self, a: Pos, b: Pos) -> f32 {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let x = dx.wrapping_add(STEP_RADIUS) as u32 as usize;
        let y = dy.wrapping_add(STEP_RADIUS) as u32 as usize;
        // The table is empty or has power-of-two length, so a single
        // comparison checks both axes. Large steps use the same prices.
        let steps = &self.delta.steps;
        if (x | y) < steps.len() {
            steps[x] + steps[y]
        } else {
            self.delta.bits(pack_signed(dx)) + self.delta.bits(pack_signed(dy))
        }
    }

    #[inline]
    fn bounded_step(&self) -> impl Fn(Pos, Pos) -> f64 + '_ {
        const LEN: usize = 2 * STEP_RADIUS as usize;
        let steps = &self.delta.steps[..LEN];
        move |a: Pos, b: Pos| {
            // Coordinates are in 0..STEP_RADIUS. The masks only
            // expose the proven bounds to the compiler.
            let x = (b.0 - a.0 + STEP_RADIUS) as usize;
            let y = (b.1 - a.1 + STEP_RADIUS) as usize;
            (steps[x & (LEN - 1)] + steps[y & (LEN - 1)]) as f64
        }
    }

    fn of(&self, points: &[Pos], order: &[usize]) -> f64 {
        let Some(&head) = order.first() else {
            return 0.0;
        };
        self.first(points[head]) as f64
            + order
                .array_windows::<2>()
                .map(|&[a, b]| self.step(points[a], points[b]) as f64)
                .sum::<f64>()
    }
}

/// Visiting orders of point sets that share one context for first positions
/// and one for deltas (the same one when `one_context`). Sets not `movable`
/// keep `given`. The start is the given orders or serpentine sweeps, each
/// judged under prices learned from itself; then `PRICE_ROUNDS` times the
/// prices are relearned and every movable set is reordered under them.
pub(crate) fn order_sets(
    sets: &[Vec<Pos>],
    movable: &[bool],
    given: Vec<Vec<usize>>,
    one_context: bool,
    workers: Option<(&ThreadPool, &mut CoderScratch)>,
) -> Vec<Vec<usize>> {
    const PRICE_ROUNDS: usize = 2;
    const NEIGHBOR_CACHE_BYTES: usize = 6 * 1024 * 1024;
    // Large dot dictionaries have several expensive sets. Limit the number
    // of simultaneous searches over sets above `SMALL_SET_POINTS` to bound
    // their transient workspace.
    const MAX_SEARCH_THREADS: usize = 4;
    const PARALLEL_SET_POINTS: usize = 512;
    const SMALL_SET_POINTS: usize = 16_384;
    let mut workers = workers.filter(|(pool, _)| {
        if pool.num_threads() <= 1 {
            return false;
        }
        // Dot atlases spread thousands of positions across many small sets.
        // Charge the work available to other threads, excluding the largest
        // indivisible search. Two large sets still pass the same threshold.
        let (mut total, mut largest) = (0, 0);
        for (points, &can_move) in sets.iter().zip(movable) {
            if can_move && (2..=MAX_POINTS).contains(&points.len()) {
                total += points.len();
                largest = largest.max(points.len());
                if total - largest >= PARALLEL_SET_POINTS {
                    return true;
                }
            }
        }
        false
    });
    let sweeps_for = |i: usize| {
        if movable[i] && sets[i].len() > HELD_KARP_MAX {
            serpentine_sweeps(&sets[i])
        } else {
            Vec::new()
        }
    };
    let sweeps: Vec<_> = if let Some((pool, scratch)) = &mut workers {
        pool.steal_map(scratch, sets.len(), |i, _| sweeps_for(i))
    } else {
        (0..sets.len()).map(sweeps_for).collect()
    };
    let mut orders = given;
    let mut best = self_priced(sets, &orders, one_context);
    for k in 0..SWEEPS.len() {
        let candidate: Vec<Vec<usize>> = orders
            .iter()
            .zip(&sweeps)
            .map(|(order, sweeps)| sweeps.get(k).unwrap_or(order).clone())
            .collect();
        let bits = self_priced(sets, &candidate, one_context);
        if bits < best {
            (best, orders) = (bits, candidate);
        }
    }
    // Neighbor order depends only on the points. Retain it for repricing,
    // with a cap on storage across all sets in a dictionary.
    let mut neighbors_by_set: Vec<Option<NeighborLists>> = (0..sets.len()).map(|_| None).collect();
    let remaining_bytes = Mutex::new(NEIGHBOR_CACHE_BYTES);
    let has_local_search = sets
        .iter()
        .zip(movable)
        .any(|(points, &m)| m && points.len() > HELD_KARP_MAX && points.len() <= MAX_POINTS);
    for round in 0..PRICE_ROUNDS {
        let (first, mut delta) = learn(sets, &orders, one_context);
        if has_local_search {
            delta.cache_steps();
        }
        let cost = PathCost {
            first: &first,
            delta: &delta,
        };
        let search = |r: usize, path: &mut Vec<usize>, cached: &mut Option<NeighborLists>| {
            let mut neighbors = cached.take();
            *path = order(&sets[r], &cost, std::mem::take(path), &mut neighbors);
            if round + 1 < PRICE_ROUNDS
                && let Some(neighbors) = neighbors
            {
                let mut available = remaining_bytes.lock().unwrap();
                if let Some(remaining) = available.checked_sub(neighbors.capacity_bytes()) {
                    *available = remaining;
                    *cached = Some(neighbors);
                }
            }
        };
        let tasks = orders
            .iter_mut()
            .zip(&mut neighbors_by_set)
            .enumerate()
            .filter(|(r, _)| movable[*r]);
        if let Some((pool, scratch)) = &mut workers {
            // Prices are fixed for this round. Independent searches can start
            // with the largest sets and still update results in their own slots.
            let mut tasks: Vec<_> = tasks.collect();
            tasks.shared_sort_unstable_by_key(|(r, _)| Reverse(sets[*r].len()));
            // Only the large sets carry a workspace worth bounding; the many
            // small ones of a dot dictionary use every worker.
            let large = tasks.partition_point(|(r, _)| sets[*r].len() > SMALL_SET_POINTS);
            // If all large searches already fit the concurrency cap, the
            // smaller sets can occupy otherwise idle workers immediately.
            let large = if large <= MAX_SEARCH_THREADS || pool.num_threads() <= MAX_SEARCH_THREADS {
                0
            } else {
                large
            };
            let (large, small) = tasks.split_at_mut(large);
            for (tasks, threads) in [(large, MAX_SEARCH_THREADS), (small, pool.num_threads())] {
                pool.steal_for_each_mut_with_threads(
                    scratch,
                    tasks,
                    threads,
                    |_, (r, (path, cached)), _| search(*r, path, cached),
                );
            }
        } else {
            for (r, (path, cached)) in tasks {
                search(r, path, cached);
            }
        }
    }
    orders
}

fn learn(sets: &[Vec<Pos>], orders: &[Vec<usize>], one_context: bool) -> (Prices, Prices) {
    let firsts = || {
        orders
            .iter()
            .zip(sets)
            .filter(|(o, _)| !o.is_empty())
            .flat_map(|(o, p)| {
                let (x, y) = p[o[0]];
                [x as u32, y as u32]
            })
    };
    let deltas = || {
        orders.iter().zip(sets).flat_map(|(o, p)| {
            o.array_windows::<2>().flat_map(move |&[a, b]| {
                [pack_signed(p[b].0 - p[a].0), pack_signed(p[b].1 - p[a].1)]
            })
        })
    };
    if one_context {
        let prices = Prices::learn(firsts().chain(deltas()));
        (prices.clone(), prices)
    } else {
        (Prices::learn(firsts()), Prices::learn(deltas()))
    }
}

/// Bits of `orders` under prices learned from themselves.
fn self_priced(sets: &[Vec<Pos>], orders: &[Vec<usize>], one_context: bool) -> f64 {
    let (first, delta) = learn(sets, orders, one_context);
    let cost = PathCost {
        first: &first,
        delta: &delta,
    };
    sets.iter().zip(orders).map(|(p, o)| cost.of(p, o)).sum()
}

/// Cheapest open path through `points` under `cost`: exact for small sets,
/// otherwise 2-opt and Or-opt from `initial` over spatial neighbors.
fn order(
    points: &[Pos],
    cost: &PathCost,
    initial: Vec<usize>,
    neighbors: &mut Option<NeighborLists>,
) -> Vec<usize> {
    debug_assert_eq!(points.len(), initial.len());
    if points.len() <= 1 {
        initial
    } else if points.len() <= HELD_KARP_MAX {
        held_karp(points, cost)
    } else if points.len() <= MAX_POINTS {
        let neighbors = neighbors.get_or_insert_with(|| neighbor_lists(points));
        LocalSearch::new(points, cost, initial, neighbors).run()
    } else {
        initial
    }
}

/// Band heights of the serpentine sweeps, in mean point spacings.
static SWEEPS: [f64; 3] = [1.0, 2.0, 4.0];

/// Boustrophedon orders over horizontal bands: scattered points sorted by
/// row alone zigzag across the whole width, which local moves cannot undo.
fn serpentine_sweeps(points: &[Pos]) -> Vec<Vec<usize>> {
    let (min_x, max_x) = points
        .iter()
        .fold((i32::MAX, i32::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
    let (min_y, max_y) = points
        .iter()
        .fold((i32::MAX, i32::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
    let area = (max_x - min_x + 1) as f64 * (max_y - min_y + 1) as f64;
    let spacing = (area / points.len() as f64).sqrt().max(1.0);
    SWEEPS
        .iter()
        .map(|&k| {
            let band = (spacing * k).round().max(1.0) as i32;
            let mut path: Vec<usize> = (0..points.len()).collect();
            path.sort_unstable_by_key(|&i| {
                let (x, y) = points[i];
                let row = (y - min_y) / band;
                (row, if row & 1 == 0 { x } else { -x }, y)
            });
            path
        })
        .collect()
}

fn held_karp(points: &[Pos], cost: &PathCost) -> Vec<usize> {
    let n = points.len();
    let full = (1usize << n) - 1;
    let step: Vec<f32> = (0..n * n)
        .map(|k| cost.step(points[k / n], points[k % n]))
        .collect();
    let mut best = vec![f32::INFINITY; (full + 1) * n];
    let mut parent = vec![u8::MAX; (full + 1) * n];
    for i in 0..n {
        best[(1 << i) * n + i] = cost.first(points[i]);
    }
    for mask in 1..=full {
        for last in 0..n {
            let here = best[mask * n + last];
            if mask & (1 << last) == 0 || here == f32::INFINITY {
                continue;
            }
            for next in 0..n {
                if mask & (1 << next) != 0 {
                    continue;
                }
                let to = (mask | (1 << next)) * n + next;
                let c = here + step[last * n + next];
                if c < best[to] {
                    best[to] = c;
                    parent[to] = last as u8;
                }
            }
        }
    }
    let mut last = (0..n)
        .min_by(|&a, &b| best[full * n + a].total_cmp(&best[full * n + b]))
        .unwrap();
    let mut mask = full;
    let mut path = Vec::with_capacity(n);
    loop {
        path.push(last);
        let p = parent[mask * n + last];
        mask &= !(1 << last);
        if p == u8::MAX {
            break;
        }
        last = p as usize;
    }
    path.reverse();
    path
}

struct NeighborLists {
    offsets: Vec<u32>,
    indices: Vec<u16>,
}

impl NeighborLists {
    fn capacity_bytes(&self) -> usize {
        self.offsets.capacity() * size_of::<u32>() + self.indices.capacity() * size_of::<u16>()
    }
}

/// Up to `NEIGHBORS` nearest points (Chebyshev) of each point plus its
/// neighbors in row-major and column-major order, which keep long runs along
/// one row or column reachable.
fn neighbor_lists(points: &[Pos]) -> NeighborLists {
    // IDs are 0..n and each point contributes at most MAX_NEIGHBORS
    // entries. Narrow IDs keep the lists resident across pricing rounds.
    const {
        assert!(
            MAX_POINTS - 1 <= u16::MAX as usize && MAX_POINTS * MAX_NEIGHBORS <= u32::MAX as usize
        );
    }
    let n = points.len();
    assert!(n <= MAX_POINTS);
    let (min_x, max_x) = points
        .iter()
        .fold((i32::MAX, i32::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
    let (min_y, max_y) = points
        .iter()
        .fold((i32::MAX, i32::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
    let (w, h) = ((max_x - min_x + 1) as i64, (max_y - min_y + 1) as i64);
    let cell = (((w * h) as f64 / n as f64).sqrt().ceil() as i64).max(1);
    let divider = crate::fast_divide::DividerI64::new(cell);
    let (gw, gh) = (
        ((w + cell - 1) / cell) as usize,
        ((h + cell - 1) / cell) as usize,
    );
    let cell_of = |p: Pos| {
        (
            ((p.0 - min_x) as i64 / divider) as usize,
            ((p.1 - min_y) as i64 / divider) as usize,
        )
    };
    let cells: Vec<_> = points.iter().map(|&p| cell_of(p)).collect();
    let mut start = vec![0usize; gw * gh + 1];
    for &(cx, cy) in &cells {
        start[cy * gw + cx + 1] += 1;
    }
    for k in 0..gw * gh {
        start[k + 1] += start[k];
    }
    let mut fill = start.clone();
    let mut members = vec![0usize; n];
    for (i, &(cx, cy)) in cells.iter().enumerate() {
        members[fill[cy * gw + cx]] = i;
        fill[cy * gw + cx] += 1;
    }

    let mut by_row: Vec<usize> = (0..n).collect();
    by_row.shared_sort_unstable_by_key(|&i| (points[i].1, points[i].0));
    let mut by_col: Vec<usize> = (0..n).collect();
    by_col.shared_sort_unstable_by_key(|&i| (points[i].0, points[i].1));
    // Locate each point in both orders. Read the extra neighbors in place
    // below, avoiding a separate allocation per point.
    let mut ranks = vec![[0; 2]; n];
    for k in 0..n {
        ranks[by_row[k]][0] = k;
        ranks[by_col[k]][1] = k;
    }

    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0);
    let mut lists = Vec::with_capacity(n * MAX_NEIGHBORS);
    let mut near: Vec<(i32, usize)> = Vec::with_capacity(NEIGHBORS + 1);
    for (i, &p) in points.iter().enumerate() {
        near.clear();
        let (cx, cy) = cells[i];
        for ring in 0..gw.max(gh) {
            // Points in ring r are at least (r - 1) * cell + 1 away.
            if near.len() == NEIGHBORS && (ring as i64 - 1) * cell >= near[NEIGHBORS - 1].0 as i64 {
                break;
            }
            let (x0, x1) = (cx.saturating_sub(ring), (cx + ring).min(gw - 1));
            let (y0, y1) = (cy.saturating_sub(ring), (cy + ring).min(gh - 1));
            for gy in y0..=y1 {
                for gx in x0..=x1 {
                    if gx.abs_diff(cx).max(gy.abs_diff(cy)) != ring {
                        continue;
                    }
                    for &j in &members[start[gy * gw + gx]..start[gy * gw + gx + 1]] {
                        if j == i {
                            continue;
                        }
                        let d = (points[j].0 - p.0).abs().max((points[j].1 - p.1).abs());
                        if near.len() < NEIGHBORS || d < near[NEIGHBORS - 1].0 {
                            let at = near.partition_point(|&(e, _)| e <= d);
                            near.insert(at, (d, j));
                            near.truncate(NEIGHBORS);
                        }
                    }
                }
            }
        }
        let begin = lists.len();
        lists.extend(near.iter().map(|&(_, j)| j as u16));
        for (order, k) in [(&by_row, ranks[i][0]), (&by_col, ranks[i][1])] {
            for d in 1..=AXIS_STEPS {
                for j in [k.wrapping_sub(d), k + d] {
                    if let Some(&neighbor) = order.get(j)
                        && !lists[begin..].contains(&(neighbor as u16))
                    {
                        lists.push(neighbor as u16);
                    }
                }
            }
        }
        offsets.push(lists.len() as u32);
    }
    NeighborLists {
        offsets,
        indices: lists,
    }
}

/// Interior edge in a path whose coordinate differences all fit in the
/// step-price table. Every insertion scored at a cut shares this price.
#[derive(Clone, Copy, Default)]
struct Cut {
    left: Pos,
    right: Pos,
    price: f32,
}

struct LocalSearch<'a> {
    points: &'a [Pos],
    cost: &'a PathCost<'a>,
    path: Vec<usize>,
    pos: Vec<usize>,
    /// `forward[j] - forward[i]` prices the steps path[i] through path[j].
    /// With cached cuts the costs are relative to the end of the path.
    forward: Vec<f64>,
    /// `backward[k]`: the same steps walked the other way.
    backward: Vec<f64>,
    /// Cut before path[k], or empty for the general search. Slot zero
    /// has no incoming step and can temporarily hold the removal gap.
    cuts: Vec<Cut>,
    neighbors: &'a NeighborLists,
    /// Points next to a move of this round or the last; the others had no
    /// improving move and are skipped (don't-look bits).
    looking: Vec<bool>,
    touched: Vec<bool>,
}

impl<'a> LocalSearch<'a> {
    fn new(
        points: &'a [Pos],
        cost: &'a PathCost<'a>,
        path: Vec<usize>,
        neighbors: &'a NeighborLists,
    ) -> Self {
        let n = points.len();
        // Cache cuts when all possible steps fit the signed price table
        // and all sums are exact. Otherwise retain forward accumulation.
        let cuts = if cost.delta.exact_sums
            && points
                .iter()
                .all(|&(x, y)| (x as u32 | y as u32) < STEP_RADIUS as u32)
        {
            vec![Cut::default(); n]
        } else {
            Vec::new()
        };
        let mut search = Self {
            cuts,
            points,
            cost,
            path,
            pos: vec![0; n],
            forward: vec![0.0; n],
            backward: vec![0.0; n],
            neighbors,
            looking: vec![true; n],
            touched: vec![false; n],
        };
        search.reindex(0, n);
        search
    }

    /// Refresh positions, cuts and step sums after editing path[lo..hi].
    /// Both searches advance their starting index i monotonically. After
    /// an edit, every future range in this sweep starts after i. The cut
    /// at hi follows the edit, so we can work back from the unchanged
    /// suffix without shifting the whole tail on every accepted move.
    /// Sums before lo may then be stale until the next sweep starts.
    fn reindex(&mut self, lo: usize, hi: usize) {
        for k in lo..hi {
            self.pos[self.path[k]] = k;
        }
        let n = self.path.len();
        let stop = hi.min(n - 1);
        if !self.cuts.is_empty() {
            let step = self.cost.bounded_step();
            for k in (lo.max(1)..=stop).rev() {
                let (a, b) = (self.points[self.path[k - 1]], self.points[self.path[k]]);
                let price = step(a, b);
                self.cuts[k] = Cut {
                    left: a,
                    right: b,
                    price: price as f32,
                };
                self.forward[k - 1] = self.forward[k] - price;
                self.backward[k - 1] = self.backward[k] - step(b, a);
            }
            return;
        }
        let (forward, backward) = (self.forward[stop], self.backward[stop]);
        for k in lo.max(1)..=stop {
            let (a, b) = (self.points[self.path[k - 1]], self.points[self.path[k]]);
            let price = self.cost.step(a, b);
            self.forward[k] = self.forward[k - 1] + price as f64;
            self.backward[k] = self.backward[k - 1] + self.cost.step(b, a) as f64;
        }
        let (df, db) = (self.forward[stop] - forward, self.backward[stop] - backward);
        for k in stop + 1..n {
            self.forward[k] += df;
            self.backward[k] += db;
        }
    }

    /// Restore all suffixes before a sweep starts again at index zero.
    fn refresh_sums(&mut self) {
        if self.cuts.is_empty() {
            return;
        }
        let step = self.cost.bounded_step();
        for k in (1..self.cuts.len()).rev() {
            let cut = self.cuts[k];
            self.forward[k - 1] = self.forward[k] - cut.price as f64;
            self.backward[k - 1] = self.backward[k] - step(cut.right, cut.left);
        }
    }

    /// Cost of joining `a` to `b`: the absolute position when nothing comes
    /// before `b`, nothing when nothing follows `a`.
    #[inline]
    fn edge(&self, a: Option<usize>, b: Option<usize>) -> f64 {
        match (a, b) {
            (Some(a), Some(b)) => self.cost.step(self.points[a], self.points[b]) as f64,
            (None, Some(b)) => self.cost.first(self.points[b]) as f64,
            _ => 0.0,
        }
    }

    fn neighbors(&self, i: usize) -> &[u16] {
        let NeighborLists { offsets, indices } = self.neighbors;
        &indices[offsets[i] as usize..offsets[i + 1] as usize]
    }

    fn looks_at(&self, i: usize) -> bool {
        self.looking[i] || self.touched[i]
    }

    fn touch(&mut self, points: impl IntoIterator<Item = Option<usize>>) {
        for i in points.into_iter().flatten() {
            self.touched[i] = true;
        }
    }

    fn run(mut self) -> Vec<usize> {
        for _ in 0..MAX_ROUNDS {
            let reversed = self.two_opt();
            let moved = self.or_opt();
            if !reversed && !moved {
                break;
            }
            std::mem::swap(&mut self.looking, &mut self.touched);
            self.touched.fill(false);
        }
        self.path
    }

    /// Reversing [i..=j] joins i-1 with j, i with j+1 and walks the inside
    /// backwards.
    fn two_opt(&mut self) -> bool {
        let n = self.path.len();
        let mut improved = false;
        // One suffix and at most one cut per neighbor of either endpoint.
        let mut candidates = [0; 1 + 2 * MAX_NEIGHBORS];
        for i in 0..n - 1 {
            if !self.looks_at(self.path[i]) && (i == 0 || !self.looks_at(self.path[i - 1])) {
                continue;
            }
            // Compact valid cuts in visit order without branching on each one.
            candidates[0] = n - 1;
            let mut count = 1;
            if i > 0 {
                for &c in self.neighbors(self.path[i - 1]) {
                    let j = self.pos[c as usize];
                    candidates[count] = j;
                    count += usize::from(j > i);
                }
            }
            for &c in self.neighbors(self.path[i]) {
                let j = self.pos[c as usize].saturating_sub(1);
                candidates[count] = j;
                count += usize::from(j > i);
            }
            let prev = i.checked_sub(1).map(|k| self.path[k]);
            let prev_cost = self.edge(prev, Some(self.path[i]));
            let mut best = (MIN_GAIN, 0usize);
            if let Some(p) = prev
                && !self.cuts.is_empty()
            {
                let step = self.cost.bounded_step();
                let (left, right) = (self.points[p], self.points[self.path[i]]);
                let (fi, bi) = (self.forward[i], self.backward[i]);
                // Price the suffix first, as in the general loop. Each
                // remaining interior candidate has a cached outgoing edge.
                let j = n - 1;
                let before = prev_cost + (self.forward[j] - fi);
                let after = step(left, self.points[self.path[j]]) + (self.backward[j] - bi);
                if before - after > best.0 {
                    best = (before - after, j);
                }
                for &j in &candidates[1..count] {
                    if j == n - 1 {
                        continue;
                    }
                    let cut = self.cuts[j + 1];
                    let before = prev_cost + (self.forward[j] - fi) + cut.price as f64;
                    let after =
                        step(left, cut.left) + (self.backward[j] - bi) + step(right, cut.right);
                    if before - after > best.0 {
                        best = (before - after, j);
                    }
                }
            } else {
                for &j in &candidates[..count] {
                    let next = self.path.get(j + 1).copied();
                    let (head, tail) = (self.path[i], self.path[j]);
                    let before = prev_cost
                        + (self.forward[j] - self.forward[i])
                        + self.edge(Some(tail), next);
                    let after = self.edge(prev, Some(tail))
                        + (self.backward[j] - self.backward[i])
                        + self.edge(Some(head), next);
                    if before - after > best.0 {
                        best = (before - after, j);
                    }
                }
            }
            if best.0 > MIN_GAIN {
                let j = best.1;
                self.touch([
                    prev,
                    Some(self.path[i]),
                    Some(self.path[j]),
                    self.path.get(j + 1).copied(),
                ]);
                self.path[i..=j].reverse();
                self.reindex(i, j + 1);
                improved = true;
            }
        }
        if improved {
            self.refresh_sums();
        }
        improved
    }

    /// Moves [i, i + len) between two points of the remaining path, next to a
    /// neighbor of either end or at either end of the path, keeping or
    /// reversing its direction.
    fn or_opt(&mut self) -> bool {
        let n = self.path.len();
        let mut improved = false;
        let mut seen = vec![usize::MAX; n + 1];
        // Each neighbor of either endpoint proposes two insertion slots.
        let mut slots = [0; 4 * MAX_NEIGHBORS];
        for len in 1..=OR_OPT_SEGMENT.min(n - 1) {
            let mut moved = false;
            let mut i = 0;
            while i + len <= n {
                let end = i + len;
                let (first, last) = (self.path[i], self.path[end - 1]);
                if !self.looks_at(first) && !self.looks_at(last) {
                    i += 1;
                    continue;
                }
                let prev = i.checked_sub(1).map(|k| self.path[k]);
                let next = self.path.get(end).copied();
                let inside = [
                    self.forward[end - 1] - self.forward[i],
                    self.backward[end - 1] - self.backward[i],
                ];
                let bridge = self.edge(prev, next);
                let removed =
                    self.edge(prev, Some(first)) + inside[0] + self.edge(Some(last), next) - bridge;
                // (gain, insertion index in the reduced path, reversed)
                let mut best = (MIN_GAIN, 0usize, false);
                let mut consider = |left: Option<usize>, right: Option<usize>, at: usize| {
                    let cut = self.edge(left, right);
                    for reversed in [false, true] {
                        if reversed && len == 1 {
                            break;
                        }
                        let (head, tail) = if reversed {
                            (last, first)
                        } else {
                            (first, last)
                        };
                        let added = self.edge(left, Some(head))
                            + inside[reversed as usize]
                            + self.edge(Some(tail), right)
                            - cut;
                        if removed - added > best.0 {
                            best = (removed - added, at, reversed);
                        }
                    }
                };
                let front = if i == 0 { next } else { Some(self.path[0]) };
                let back = if end == n {
                    prev
                } else {
                    Some(self.path[n - 1])
                };
                consider(None, front, 0);
                consider(back, None, n - len);
                let ends: &[u16] = if len == 1 {
                    &self.neighbors(first)[..0]
                } else {
                    self.neighbors(last)
                };
                // Adjacent neighbors and the two endpoint lists often propose
                // the same cut. A slot uniquely identifies both adjacent points
                // in the reduced path. Score it once, retaining first-visit
                // order for ties. The two ends were already scored above.
                let stamp = (len - 1) * n + i;
                seen[0] = stamp;
                seen[n - len] = stamp;
                // Map neighbors within the removed segment to this pair of
                // already-marked slots, avoiding a skip branch per neighbor.
                seen[n - len + 1] = stamp;
                let mut count = 0;
                for &c in self.neighbors(first).iter().chain(ends) {
                    let k = self.pos[c as usize];
                    let reduced = if k < i {
                        k
                    } else if k >= end {
                        k - len
                    } else {
                        n - len
                    };
                    for at in [reduced + 1, reduced] {
                        slots[count] = at;
                        count += usize::from(seen[at] != stamp);
                        seen[at] = stamp;
                    }
                }
                let point_at = |k: usize| self.path[if k < i { k } else { k + len }];
                if self.cuts.is_empty() {
                    for &at in &slots[..count] {
                        consider(Some(point_at(at - 1)), Some(point_at(at)), at);
                    }
                } else {
                    // All interior edges survive removal except the new
                    // bridge over [i, end). For an end removal its insertion
                    // was already scored at the front or back.
                    if let (Some(a), Some(b)) = (prev, next) {
                        self.cuts[0] = Cut {
                            left: self.points[a],
                            right: self.points[b],
                            price: bridge as f32,
                        };
                    }
                    let (start, finish) = (self.points[first], self.points[last]);
                    let step = self.cost.bounded_step();
                    for &at in &slots[..count] {
                        let k = if at < i {
                            at
                        } else if at == i {
                            0
                        } else {
                            at + len
                        };
                        let Cut { left, right, price } = self.cuts[k];
                        let fwd =
                            step(left, start) + inside[0] + step(finish, right) - price as f64;
                        if removed - fwd > best.0 {
                            best = (removed - fwd, at, false);
                        }
                        if len > 1 {
                            let rev =
                                step(left, finish) + inside[1] + step(start, right) - price as f64;
                            if removed - rev > best.0 {
                                best = (removed - rev, at, true);
                            }
                        }
                    }
                }
                if best.0 > MIN_GAIN {
                    let (_, at, reversed) = best;
                    let left = at.checked_sub(1).map(point_at);
                    let right = (at < n - len).then(|| point_at(at));
                    self.touch([prev, next, Some(first), Some(last), left, right]);
                    // Remove [i, end) and reinsert it at `at` of the reduced
                    // path: only the points in between move.
                    if at >= i {
                        self.path[i..at + len].rotate_left(len);
                    } else {
                        self.path[at..end].rotate_right(len);
                    }
                    if reversed {
                        self.path[at..at + len].reverse();
                    }
                    self.reindex(i.min(at), end.max(at + len));
                    moved = true;
                }
                i += 1;
            }
            if moved {
                self.refresh_sums();
                improved = true;
            }
        }
        improved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> Prices {
        Prices::learn(0..64)
    }

    fn brute_force(points: &[Pos], cost: &PathCost) -> f64 {
        fn go(points: &[Pos], cost: &PathCost, path: &mut Vec<usize>, best: &mut f64) {
            if path.len() == points.len() {
                *best = best.min(cost.of(points, path));
                return;
            }
            for i in 0..points.len() {
                if !path.contains(&i) {
                    path.push(i);
                    go(points, cost, path, best);
                    path.pop();
                }
            }
        }
        let mut best = f64::INFINITY;
        go(points, cost, &mut Vec::new(), &mut best);
        best
    }

    fn scatter(n: usize, seed: u32) -> Vec<Pos> {
        let mut s = seed;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        (0..n)
            .map(|_| ((next() % 400) as i32, (next() % 300) as i32))
            .collect()
    }

    #[test]
    fn many_small_position_sets_match_serial_order() {
        let sets: Vec<_> = (1..=32).map(|seed| scatter(32, seed)).collect();
        let movable: Vec<_> = (0..sets.len()).map(|i| i % 5 != 0).collect();
        let given = || sets.iter().map(|p| (0..p.len()).rev().collect()).collect();
        let pool = ThreadPool::new(4);
        let mut scratch = CoderScratch::lossless();
        for shared in [false, true] {
            let serial = order_sets(&sets, &movable, given(), shared, None);
            let parallel = order_sets(
                &sets,
                &movable,
                given(),
                shared,
                Some((&pool, &mut scratch)),
            );
            assert_eq!(parallel, serial);
        }
    }

    #[test]
    fn cached_step_prices_match_direct_encoding() {
        let first = flat();
        let mut delta = Prices::learn((0..10_000).chain(0..31));
        delta.cache_steps();
        let cost = PathCost {
            first: &first,
            delta: &delta,
        };
        for dx in -STEP_RADIUS - 1..=STEP_RADIUS {
            for dy in [
                i32::MIN,
                -STEP_RADIUS - 1,
                -STEP_RADIUS,
                -1,
                0,
                STEP_RADIUS - 1,
                STEP_RADIUS,
                i32::MAX,
            ] {
                let expected = delta.bits(pack_signed(dx)) + delta.bits(pack_signed(dy));
                assert_eq!(cost.step((0, 0), (dx, dy)).to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn held_karp_matches_brute_force() {
        let prices = flat();
        let cost = PathCost {
            first: &prices,
            delta: &prices,
        };
        for seed in 1..6 {
            let points = scatter(7, seed);
            let path = held_karp(&points, &cost);
            let mut sorted = path.clone();
            sorted.shared_sort();
            assert_eq!(sorted, (0..7).collect::<Vec<_>>());
            assert!((cost.of(&points, &path) - brute_force(&points, &cost)).abs() < 1e-3);
        }
    }

    #[test]
    fn cached_cuts_match_direct_scoring_through_path_edits() {
        let points = scatter(137, 42);
        let initial: Vec<_> = (0..points.len()).map(|i| (i * 47) % points.len()).collect();
        let neighbors = neighbor_lists(&points);
        let mut prices = Prices::learn((0..800).chain(0..31));
        prices.cache_steps();
        let cost = PathCost {
            first: &prices,
            delta: &prices,
        };
        let mut cached = LocalSearch::new(&points, &cost, initial.clone(), &neighbors);
        let mut direct_prices = prices.clone();
        direct_prices.exact_sums = false;
        let direct_cost = PathCost {
            first: &prices,
            delta: &direct_prices,
        };
        let mut direct = LocalSearch::new(&points, &direct_cost, initial, &neighbors);
        assert_eq!(cached.cuts.len(), points.len());
        assert!(direct.cuts.is_empty());
        for _ in 0..MAX_ROUNDS {
            assert_eq!(cached.two_opt(), direct.two_opt());
            assert_eq!(cached.or_opt(), direct.or_opt());
            assert_eq!(cached.path, direct.path);
            for i in 1..points.len() {
                assert_eq!(cached.forward[i] - cached.forward[0], direct.forward[i]);
                assert_eq!(cached.backward[i] - cached.backward[0], direct.backward[i]);
            }
        }
    }

    #[test]
    fn suffix_search_requires_bounded_coordinates_and_exact_prices() {
        let mut prices = flat();
        prices.cache_steps();
        let mut skewed = Prices::learn(std::iter::repeat_n(0, 1024));
        skewed.cache_steps();
        assert!(!skewed.exact_sums);
        for (x, delta, cached) in [
            (STEP_RADIUS - 1, &prices, true),
            (STEP_RADIUS, &prices, false),
            (-1, &prices, false),
            (0, &skewed, false),
        ] {
            let mut points = scatter(57, 45);
            points[0].0 = x;
            let path = (0..points.len()).collect();
            let neighbors = neighbor_lists(&points);
            let cost = PathCost {
                first: &prices,
                delta,
            };
            let search = LocalSearch::new(&points, &cost, path, &neighbors);
            assert_eq!(!search.cuts.is_empty(), cached);
        }
    }

    #[test]
    fn overlapping_neighbors_preserve_cut_order_on_ties() {
        // Integer prices give many exact ties on this grid. Check the first
        // sweep against the path from visiting every cut, including repeats.
        let mut prices = Prices {
            tokens: [1.0; ALPHABET],
            steps: Vec::new(),
            exact_sums: false,
        };
        prices.cache_steps();
        let cost = PathCost {
            first: &prices,
            delta: &prices,
        };
        let points: Vec<_> = (0..20).map(|i| (8 * (i % 4), 8 * (i / 4))).collect();
        let initial = (0..20).map(|i| (7 * i + 3) % 20).collect();
        let neighbors = neighbor_lists(&points);
        let mut search = LocalSearch::new(&points, &cost, initial, &neighbors);
        search.two_opt();
        search.or_opt();
        assert_eq!(
            search.path,
            [
                17, 16, 12, 8, 11, 10, 6, 7, 3, 2, 1, 0, 19, 15, 14, 18, 13, 9, 5, 4
            ]
        );
    }

    #[test]
    fn local_search_never_worsens_and_stays_a_permutation() {
        let prices = flat();
        let cost = PathCost {
            first: &prices,
            delta: &prices,
        };
        for seed in 1..4 {
            let points = scatter(300, seed);
            let initial: Vec<usize> = (0..points.len()).collect();
            let path = order(&points, &cost, initial.clone(), &mut None);
            let mut sorted = path.clone();
            sorted.shared_sort();
            assert_eq!(sorted, initial);
            assert!(cost.of(&points, &path) < cost.of(&points, &initial));
        }
    }
}
