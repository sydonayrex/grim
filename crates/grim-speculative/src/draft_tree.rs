//! Tree drafting from one-pass block logits (CAST-style top-product tree).
//!
//! Pure CPU data structure + greedy verification oracle. Production tree
//! attention is a backend concern; this module owns only the candidate tree
//! and the lossless-for-greedy acceptance rule. Fixed fanout schedules are
//! deliberately not implemented (CAST reports they lose to a chain).

use std::cmp::Ordering;
use std::cell::RefCell;
use std::collections::BinaryHeap;

use grim_tensor::Tensor;

// ── Row-wise logits access (device-resident verify seam) ────────────────────
//
// Tree build and verification read the logits ROW BY ROW. The old code
// flat-copied the whole draft and target logits tensors to the host
// (`to_vec_f32`) before verifying; on a device-resident verify pass that is a
// whole-tensor D2H per step. `LogitRows` is the seam: an implementation reads
// exactly the rows the tree touches. The host cache below reads once and
// serves rows from memory (the CPU reference path); a backend that can serve
// a single row device-side (a gathered D2H of one row, or a device argmax)
// implements `row` with no whole-tensor copy and the verify becomes
// device-resident with no caller change.

/// Row-wise access to a `[rows, vocab]` block of logits.
pub trait LogitRows {
    fn n_rows(&self) -> usize;
    fn vocab(&self) -> usize;
    /// Row `i` as raw logits (host materialisation of ONE row).
    fn row(&self, i: usize) -> Option<Vec<f32>>;
}

/// Host rows: a flat row-major buffer already on the host (the CPU/test path;
/// not a decision-path host read because nothing is device-resident).
pub struct HostRows<'a> {
    flat: &'a [f32],
    vocab: usize,
}

impl<'a> HostRows<'a> {
    pub fn new(flat: &'a [f32], vocab: usize) -> Self {
        Self { flat, vocab }
    }
}

impl LogitRows for HostRows<'_> {
    fn n_rows(&self) -> usize {
        if self.vocab == 0 {
            0
        } else {
            self.flat.len() / self.vocab
        }
    }
    fn vocab(&self) -> usize {
        self.vocab
    }
    fn row(&self, i: usize) -> Option<Vec<f32>> {
        let start = i * self.vocab;
        self.flat.get(start..start + self.vocab).map(|r| r.to_vec())
    }
}

/// Tensor rows: rows are read lazily and cached, so only the rows the tree
/// build/verify touches are materialised. One D2H for the first touch (the
/// current tensor API has no per-row device read); a backend row-gather
/// replaces the cache without touching callers.
pub struct TensorRows<'a> {
    t: &'a Tensor,
    vocab: usize,
    cache: RefCell<Vec<Option<Vec<f32>>>>,
}

impl<'a> TensorRows<'a> {
    pub fn new(t: &'a Tensor) -> Self {
        let vocab = *t.shape().dims().last().unwrap_or(&0) as usize;
        let rows = if vocab == 0 {
            0
        } else {
            t.shape().elem_count() / vocab
        };
        Self {
            t,
            vocab,
            cache: RefCell::new(vec![None; rows]),
        }
    }
}

impl LogitRows for TensorRows<'_> {
    fn n_rows(&self) -> usize {
        self.cache.borrow().len()
    }
    fn vocab(&self) -> usize {
        self.vocab
    }
    fn row(&self, i: usize) -> Option<Vec<f32>> {
        let mut cache = self.cache.borrow_mut();
        if let Some(r) = cache.get(i) {
            if let Some(r) = r {
                return Some(r.clone());
            }
        }
        let rows = self.t.to_vec_f32().ok()?;
        let start = i * self.vocab;
        let r = rows.get(start..start + self.vocab)?.to_vec();
        if let Some(slot) = cache.get_mut(i) {
            *slot = Some(r.clone());
        }
        Some(r)
    }
}

/// The rank transform a tree is ranked under. `Greedy` ranks by raw-logit
/// mass (the historical behaviour). `Sampled` ranks by path mass under the
/// sampler's transform - the per-row log-softmax at the window temperature -
/// so a sampled window proposes the highest-probability path, not the
/// highest-logit one (log-softmax subtracts the per-row log-partition, which
/// reorders paths across depths).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TreeRankTransform {
    Greedy,
    Sampled { temperature: f32 },
}

fn log_sum_exp(xs: &[f64]) -> f64 {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max.is_infinite() {
        return max;
    }
    max + xs.iter().map(|&x| (x - max).exp()).sum::<f64>().ln()
}

/// A drafted candidate node. `parent` indexes into the owning tree's `nodes`.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftTreeNode {
    pub token: u32,
    pub parent: Option<usize>,
    pub depth: usize,
    /// Cumulative log product of the proposer's marginals along this path.
    pub log_mass: f64,
}

/// Build configuration for a best-first prefix-closed tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeBuildConfig {
    /// Per-position rank cap retained from the proposer's marginals.
    pub rank_cap: usize,
    /// Non-root node budget.
    pub max_nodes: usize,
    /// Maximum path depth.
    pub max_depth: usize,
}

impl Default for TreeBuildConfig {
    fn default() -> Self {
        Self {
            rank_cap: 8,
            max_nodes: 32,
            max_depth: 8,
        }
    }
}

/// A prefix-closed candidate tree in BFS insertion order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftTree {
    pub nodes: Vec<DraftTreeNode>,
}

#[derive(Clone, Copy)]
struct HeapItem {
    score: f64,
    parent: Option<usize>,
    token: u32,
    /// Next token depth to emit; -1 is the virtual root.
    depth: isize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.total_cmp(&other.score) == Ordering::Equal
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score)
    }
}

impl DraftTree {
    /// Grow a tree from a `[positions, vocab]` block of proposer logits.
    ///
    /// Ties are resolved deterministically by smaller token id (the heap's
    /// insertion order), so the same logits always produce the same tree.
    pub fn from_block_logits(
        logits: &[f32],
        vocab: usize,
        config: TreeBuildConfig,
    ) -> Self {
        Self::from_block_rows(&HostRows::new(logits, vocab), config, TreeRankTransform::Greedy)
    }

    /// Grow a tree from a row source under a rank transform. Greedy keeps the
    /// raw-logit ranking (bit-identical to `from_block_logits`); a sampled
    /// window ranks by path mass under the sampling transform: per-row
    /// log-softmax at the window temperature, so the selected path maximises
    /// the sampled probability product, not the raw-logit sum.
    pub fn from_block_rows(
        rows: &dyn LogitRows,
        config: TreeBuildConfig,
        transform: TreeRankTransform,
    ) -> Self {
        let vocab = rows.vocab();
        if vocab == 0 || rows.n_rows() == 0 {
            return Self::default();
        }
        let positions = rows.n_rows();
        let rank_cap = config.rank_cap.max(1);
        let max_depth = config.max_depth.min(positions);
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
        heap.push(HeapItem {
            score: 0.0,
            parent: None,
            token: 0,
            depth: -1,
        });
        let mut nodes: Vec<DraftTreeNode> = Vec::with_capacity(config.max_nodes);

        while let Some(item) = heap.pop() {
            if item.depth >= max_depth as isize {
                continue;
            }
            let child_depth = item.depth + 1;
            // The virtual root has no node; every other item becomes a node
            // before its children are enqueued, keeping the tree prefix-closed.
            let parent = if item.depth < 0 {
                None
            } else {
                if nodes.len() >= config.max_nodes {
                    break;
                }
                let idx = nodes.len();
                nodes.push(DraftTreeNode {
                    token: item.token,
                    parent: item.parent,
                    depth: item.depth as usize,
                    log_mass: item.score,
                });
                Some(idx)
            };
            if child_depth >= max_depth as isize {
                // Node was inserted above; it is a leaf.
                continue;
            }
            // Proposer row `child_depth` predicts a token at that depth.
            let Some(row) = rows.row(child_depth as usize) else {
                continue;
            };
            // Collect the rank_cap largest scores; tie-break by token id.
            let scores: Vec<f64> = match transform {
                // Score is a product of marginals; unnormalised logits still
                // give the same ranking, which is all the builder needs.
                TreeRankTransform::Greedy => row.iter().map(|&l| l as f64).collect(),
                TreeRankTransform::Sampled { temperature } => {
                    let t = temperature.max(1e-6) as f64;
                    let scaled: Vec<f64> = row.iter().map(|&l| l as f64 / t).collect();
                    let lse = log_sum_exp(&scaled);
                    scaled.iter().map(|&x| x - lse).collect()
                }
            };
            let mut top: Vec<(f64, u32)> = scores
                .into_iter()
                .enumerate()
                .map(|(v, l)| (l, v as u32))
                .collect();
            top.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (logit, token) in top.into_iter().take(rank_cap) {
                heap.push(HeapItem {
                    score: item.score + logit,
                    parent,
                    token,
                    depth: child_depth,
                });
            }
        }
        Self { nodes }
    }

    /// Packed token ids in node order (for a tree-attention query tensor).
    pub fn tokens(&self) -> Vec<u32> {
        self.nodes.iter().map(|n| n.token).collect()
    }

    /// Parent indices in node order (`None` for depth-0 candidates).
    pub fn parents(&self) -> Vec<Option<usize>> {
        self.nodes.iter().map(|n| n.parent).collect()
    }

    /// Parent array in node order for the tree-attention kernel: depth-0
    /// candidates use 0 as their own parent (the kernel's root sentinel).
    pub fn parents_u32(&self) -> Vec<u32> {
        self.nodes
            .iter()
            .map(|n| n.parent.unwrap_or(0) as u32)
            .collect()
    }

    /// Token path from the root to `node` inclusive.
    pub fn path_to(&self, node: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = Some(node);
        while let Some(i) = cur {
            out.push(self.nodes[i].token);
            cur = self.nodes[i].parent;
        }
        out.reverse();
        out
    }

    pub fn is_prefix_closed(&self) -> bool {
        self.nodes
            .iter()
            .enumerate()
            .all(|(i, n)| match n.parent {
                None => n.depth == 0,
                Some(p) => p < i && self.nodes[p].depth + 1 == n.depth,
            })
    }

    /// True when the path from the root to `leaf` is exactly `0, 1, .., len-1`.
    ///
    /// The tree commit keeps the first `emitted-1` BFS rows, which is only the
    /// accepted path when that path is a BFS prefix.
    pub fn path_is_bfs_prefix(&self, leaf: Option<usize>) -> bool {
        let Some(mut node) = leaf else {
            return true;
        };
        let mut path = Vec::new();
        loop {
            path.push(node);
            match self.nodes[node].parent {
                Some(p) => node = p,
                None => break,
            }
        }
        path.reverse();
        path.iter().enumerate().all(|(i, &n)| n == i)
    }
}

/// Result of a greedy tree verification pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerification {
    /// Deepest accepted node index (`None` when no candidate matched).
    pub best_node: Option<usize>,
    /// Accepted path tokens followed by the target's bonus token.
    pub emitted_tokens: Vec<u32>,
}

fn argmax_row(row: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best as u32
}

/// Greedy tree verification oracle. `target_logits` has one `[vocab]` row per
/// tree node in node order; `base_row` supplies the root's bonus distribution
/// when no candidate is accepted. A rejected node invalidates its whole
/// subtree, which is the ancestor-mask rule tree attention must enforce.
pub fn verify_tree_greedy(
    tree: &DraftTree,
    target_logits: &[f32],
    base_row: &[f32],
    vocab: usize,
) -> TreeVerification {
    verify_tree_greedy_rows(
        tree,
        &HostRows::new(target_logits, vocab),
        base_row,
    )
}

/// Greedy oracle over a row source: the device-resident call path. Only the
/// rows the verification touches are materialised (one row per node, plus the
/// base row); the whole-tensor host copy of the slice API stays test-only.
pub fn verify_tree_greedy_rows(
    tree: &DraftTree,
    target_rows: &dyn LogitRows,
    base_row: &[f32],
) -> TreeVerification {
    let vocab = target_rows.vocab();
    if vocab == 0 || base_row.is_empty() {
        return TreeVerification {
            best_node: None,
            emitted_tokens: vec![0],
        };
    }
    let mut accepted = vec![false; tree.nodes.len()];
    let mut best: Option<usize> = None;
    for (i, node) in tree.nodes.iter().enumerate() {
        let ancestor_ok = match node.parent {
            None => true,
            Some(p) => accepted.get(p).copied().unwrap_or(false),
        };
        let row_ok = target_rows
            .row(i)
            .map(|row| argmax_row(&row) == node.token)
            .unwrap_or(false);
        accepted[i] = ancestor_ok && row_ok;
        if accepted[i]
            && best.map_or(true, |b| node.depth > tree.nodes[b].depth)
        {
            best = Some(i);
        }
    }
    match best {
        Some(i) => {
            let mut emitted = tree.path_to(i);
            let row = target_rows.row(i).unwrap_or_else(|| base_row.to_vec());
            emitted.push(argmax_row(&row));
            TreeVerification {
                best_node: Some(i),
                emitted_tokens: emitted,
            }
        }
        None => TreeVerification {
            best_node: None,
            emitted_tokens: vec![argmax_row(base_row)],
        },
    }
}

fn softmax_vec(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum.is_finite() && sum > 0.0 {
        exps.into_iter().map(|v| v / sum).collect()
    } else {
        vec![1.0 / logits.len() as f32; logits.len()]
    }
}

/// Proposal probability of one tree path, computed from the one-pass
/// per-position draft marginals. Used by stochastic tree verification;
/// `DraftTreeNode::log_mass` is raw-logit ranking only and must not be used
/// as a probability.
pub fn path_q(
    tree: &DraftTree,
    node: usize,
    draft_logits: &[f32],
    vocab: usize,
) -> f64 {
    let path = tree.path_to(node);
    let mut q = 1.0f64;
    for (depth, &tok) in path.iter().enumerate() {
        let start = depth * vocab;
        let Some(row) = draft_logits.get(start..start + vocab) else {
            return 0.0;
        };
        let p = softmax_vec(row);
        q *= p.get(tok as usize).copied().unwrap_or(0.0) as f64;
    }
    q
}

/// Lossless stochastic tree verification using per-step modified rejection.
///
/// `target_logits` has one row per node in BFS order; `draft_logits` has one
/// row per tree depth. At a rejected node the residual `max(0, p - q)` is
/// sampled and every descendant is invalidated. When the whole path survives,
/// the bonus token is drawn from the target row of the deepest node.
pub fn verify_tree_stochastic(
    tree: &DraftTree,
    target_logits: &[f32],
    base_row: &[f32],
    draft_logits: &[f32],
    vocab: usize,
    uniforms: &[f32],
) -> TreeVerification {
    verify_tree_stochastic_with_mode(
        tree,
        &HostRows::new(target_logits, vocab),
        base_row,
        &HostRows::new(draft_logits, vocab),
        uniforms,
        false,
    )
}

/// Stochastic oracle over row sources: the device-resident call path (see
/// `verify_tree_greedy_rows`). `base_row` is target row 0's materialisation.
pub fn verify_tree_stochastic_rows(
    tree: &DraftTree,
    target_rows: &dyn LogitRows,
    base_row: &[f32],
    draft_rows: &dyn LogitRows,
    uniforms: &[f32],
) -> TreeVerification {
    verify_tree_stochastic_with_mode(tree, target_rows, base_row, draft_rows, uniforms, false)
}

/// Lossless stochastic tree verification for argmax / point-mass draft proposals (`q = delta_d`).
pub fn verify_tree_stochastic_point_mass(
    tree: &DraftTree,
    target_logits: &[f32],
    base_row: &[f32],
    vocab: usize,
    uniforms: &[f32],
) -> TreeVerification {
    verify_tree_stochastic_with_mode(
        tree,
        &HostRows::new(target_logits, vocab),
        base_row,
        &HostRows::new(&[], vocab),
        uniforms,
        true,
    )
}

fn verify_tree_stochastic_with_mode(
    tree: &DraftTree,
    target_rows: &dyn LogitRows,
    base_row: &[f32],
    draft_rows: &dyn LogitRows,
    uniforms: &[f32],
    point_mass: bool,
) -> TreeVerification {
    let vocab = target_rows.vocab();
    if vocab == 0 || tree.nodes.is_empty() {
        return TreeVerification {
            best_node: None,
            emitted_tokens: vec![0],
        };
    }
    let mut accepted = vec![false; tree.nodes.len()];
    let mut best: Option<usize> = None;
    let mut rejected_at: Option<usize> = None;
    for (i, node) in tree.nodes.iter().enumerate() {
        let ancestor_ok = match node.parent {
            None => true,
            Some(p) => accepted.get(p).copied().unwrap_or(false),
        };
        if !ancestor_ok || rejected_at.is_some() {
            continue;
        }
        let Some(target_row) = target_rows.row(i) else {
            rejected_at = Some(i);
            break;
        };
        let p = softmax_vec(&target_row);
        let p_tok = p.get(node.token as usize).copied().unwrap_or(0.0);
        let accept_prob = if point_mass {
            p_tok.clamp(0.0, 1.0)
        } else {
            let q_row = draft_rows
                .row(node.depth)
                .map(|r| softmax_vec(&r))
                .unwrap_or_default();
            let q = q_row.get(node.token as usize).copied().unwrap_or(0.0);
            if q > 0.0 {
                (p_tok / q).min(1.0)
            } else {
                1.0
            }
        };
        let u = uniforms.get(i).copied().unwrap_or(1.0);
        if u <= accept_prob {
            accepted[i] = true;
            if best.map_or(true, |b| node.depth > tree.nodes[b].depth) {
                best = Some(i);
            }
            continue;
        }
        rejected_at = Some(i);
        break;
    }

    if let Some(i) = rejected_at {
        let node = &tree.nodes[i];
        let target_row = target_rows.row(i).unwrap_or_else(|| base_row.to_vec());
        let p = softmax_vec(&target_row);
        let q = if point_mass {
            Vec::new()
        } else {
            draft_rows
                .row(node.depth)
                .map(|r| softmax_vec(&r))
                .unwrap_or_default()
        };
        let residual_total: f32 = if point_mass {
            p.iter()
                .enumerate()
                .map(|(v, &pv)| if v == node.token as usize { 0.0 } else { pv })
                .sum()
        } else {
            p.iter()
                .zip(q.iter())
                .map(|(&pv, &qv)| (pv - qv).max(0.0))
                .sum()
        };
        let threshold = uniforms.get(tree.nodes.len()).copied().unwrap_or(0.5)
            * residual_total;
        let mut cum = 0.0f32;
        let mut sampled = 0usize;
        for v in 0..vocab {
            let pv = p.get(v).copied().unwrap_or(0.0);
            let rv = if point_mass {
                if v == node.token as usize { 0.0 } else { pv }
            } else {
                let qv = q.get(v).copied().unwrap_or(0.0);
                (pv - qv).max(0.0)
            };
            cum += rv;
            if cum >= threshold {
                sampled = v;
                break;
            }
            sampled = v;
        }
        let mut emitted = match best {
            Some(b) => tree.path_to(b),
            None => Vec::new(),
        };
        emitted.push(sampled as u32);
        return TreeVerification {
            best_node: best,
            emitted_tokens: emitted,
        };
    }

    let mut emitted = match best {
        Some(b) => tree.path_to(b),
        None => Vec::new(),
    };
    let bonus_row = best
        .and_then(|b| target_rows.row(b))
        .unwrap_or_else(|| base_row.to_vec());
    let p = softmax_vec(&bonus_row);
    let threshold = uniforms
        .get(tree.nodes.len())
        .copied()
        .unwrap_or(0.5);
    let mut cum = 0.0f32;
    let mut bonus = p.len().saturating_sub(1);
    for (v, &pv) in p.iter().enumerate() {
        cum += pv;
        if cum >= threshold {
            bonus = v;
            break;
        }
    }
    emitted.push(bonus as u32);
    TreeVerification {
        best_node: best,
        emitted_tokens: emitted,
    }
}

/// Per-node recurrent state for a tree, keyed by parent. This is the host-side
/// representation a true packed-tree trunk needs for KDA/short-conv branching;
/// the model-side branch that consumes it is still a follow-up.
#[derive(Debug, Clone)]
pub struct TreeState<T> {
    states: Vec<T>,
    parents: Vec<Option<usize>>,
}

impl<T: Clone> TreeState<T> {
    pub fn new(parents: Vec<Option<usize>>, root: T) -> Self {
        let states = vec![root; parents.len().max(1)];
        Self { states, parents }
    }

    pub fn parent(&self, node: usize) -> Option<usize> {
        self.parents.get(node).copied().flatten()
    }

    pub fn set(&mut self, node: usize, state: T) {
        if let Some(slot) = self.states.get_mut(node) {
            *slot = state;
        }
    }

    pub fn get(&self, node: usize) -> Option<&T> {
        self.states.get(node)
    }
}

impl DraftTree {
    /// Phase 3B: Validate tree topology by strictly increasing depths
    /// (`depth[0] == 0`, `parent < node`, `depth[node] == depth[parent] + 1`).
    /// Eliminates ambiguity in `parents_u32` root sentinels.
    pub fn validate_depths(&self) -> Result<(), String> {
        if self.nodes.is_empty() {
            return Ok(());
        }
        for (i, n) in self.nodes.iter().enumerate() {
            match n.parent {
                None => {
                    if i != 0 || n.depth != 0 {
                        return Err(format!("non-root node {i} has parent=None or depth={}", n.depth));
                    }
                }
                Some(p) => {
                    if p >= i {
                        return Err(format!("node {i} has non-topological parent {p}"));
                    }
                    let pd = self.nodes[p].depth;
                    if n.depth != pd + 1 {
                        return Err(format!("node {i} depth {} != parent {p} depth {} + 1", n.depth, pd));
                    }
                }
            }
        }
        Ok(())
    }

    /// Phase 3B: Return BFS row indices from root to `leaf` (inclusive) so
    /// accepted-path KV compaction can pack non-contiguous BFS rows into
    /// contiguous `[base_pos .. base_pos + accepted_len]`.
    pub fn accepted_path_indices(&self, leaf: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = Some(leaf);
        while let Some(idx) = cur {
            if idx >= self.nodes.len() {
                break;
            }
            path.push(idx);
            cur = self.nodes[idx].parent;
        }
        path.reverse();
        path
    }
}

/// True iff the accepted path to `leaf` is exactly the BFS rows `0..len`.
///
/// KV commit keeps the first `emitted-1` rows, which is only correct when the
/// accepted path rows are that prefix. `None` (nothing accepted) is the empty
/// prefix and always true.
pub fn path_is_bfs_prefix(tree: &DraftTree, leaf: Option<usize>) -> bool {
    let Some(leaf) = leaf else { return true };
    if leaf >= tree.nodes.len() {
        return false;
    }
    tree.accepted_path_indices(leaf)
        .iter()
        .enumerate()
        .all(|(expected, &idx)| idx == expected)
}

/// Phase 3B: Bounded-memory WY pseudo-value tree scan (`O(1)` recurrent state
/// planes; never mutates `s0` during verification). For every node `u` in a
/// topological BFS tree, computes the exact GDN output `o[u] = S_u @ q[u]`
/// without cloning the `[D, D]` recurrent state per tree node.
pub fn tree_wy_scan_cpu(
    parents: &[Option<usize>],
    s0: &[f32],   // [D, D] row-major initial state (read-only!)
    q: &[Vec<f32>],
    k: &[Vec<f32>],
    v: &[Vec<f32>],
    beta: &[f32],
    g: &[f32],    // log-decay <= 0
    d: usize,
) -> Vec<Vec<f32>> {
    let n = parents.len();
    // Precompute cumulative log-decay G[u] from root and ancestor chains.
    let mut g_cum = vec![0.0f32; n];
    let mut ancestors: Vec<Vec<usize>> = Vec::with_capacity(n);
    for u in 0..n {
        if let Some(p) = parents[u] {
            g_cum[u] = g_cum[p] + g[u];
            let mut chain = ancestors[p].clone();
            chain.push(u);
            ancestors.push(chain);
        } else {
            g_cum[u] = g[u];
            ancestors.push(vec![u]);
        }
    }

    // Solve WY pseudo-vectors w[u], u_vec[u] along each node's ancestor path,
    // then delta[u] = u_vec[u] - S_0 @ w[u] using read-only S_0.
    let mut w_all = vec![vec![0.0f32; d]; n];
    let mut u_all = vec![vec![0.0f32; d]; n];
    let mut delta_all = vec![vec![0.0f32; d]; n];
    let mut out = vec![vec![0.0f32; d]; n];

    for node in 0..n {
        let chain = &ancestors[node];
        let mut wt = vec![0.0f32; d];
        let mut ut = vec![0.0f32; d];
        let exp_g = g_cum[node].exp();
        for i in 0..d {
            wt[i] = beta[node] * exp_g * k[node][i];
            ut[i] = beta[node] * v[node][i];
        }
        // Subtract strictly preceding ancestors in the path
        for &anc in &chain[..chain.len() - 1] {
            let dot_kk: f32 = (0..d).map(|i| k[node][i] * k[anc][i]).sum();
            let l_na = beta[node] * (g_cum[node] - g_cum[anc]).exp() * dot_kk;
            for i in 0..d {
                wt[i] -= l_na * w_all[anc][i];
                ut[i] -= l_na * u_all[anc][i];
            }
        }
        // delta[node] = ut - S_0 @ wt
        let mut dt = vec![0.0f32; d];
        for r in 0..d {
            let mut sw = 0.0f32;
            let row = &s0[r * d..(r + 1) * d];
            for c in 0..d {
                sw += row[c] * wt[c];
            }
            dt[r] = ut[r] - sw;
        }
        w_all[node] = wt;
        u_all[node] = ut;
        delta_all[node] = dt;

        // Output o[node] = exp(G[node]) * (S_0 @ q[node]) + sum_{anc in chain} exp(G[node] - G[anc]) * (q[node] . k[anc]) * delta[anc]
        let mut o = vec![0.0f32; d];
        for r in 0..d {
            let row = &s0[r * d..(r + 1) * d];
            let mut sq = 0.0f32;
            for c in 0..d {
                sq += row[c] * q[node][c];
            }
            o[r] = exp_g * sq;
        }
        for &anc in chain {
            let dot_qk: f32 = (0..d).map(|i| q[node][i] * k[anc][i]).sum();
            let coeff = (g_cum[node] - g_cum[anc]).exp() * dot_qk;
            for r in 0..d {
                o[r] += coeff * delta_all[anc][r];
            }
        }
        out[node] = o;
    }
    out
}

/// Phase 3C: HybridSpec Dinkelbach optimal speculative depth rule.
/// Maximizes expected tokens/ms: `E[accepted(k)] / (t_verify(k) + k * t_draft)`
/// where `E[accepted(k)] = (1 - p^(k+1)) / (1 - p)` (or `k + 1` when `p >= 1`).
pub fn dinkelbach_optimal_depth(
    p_accept: f64,
    t_draft_ms: f64,
    t_verify_ms_by_k: &[f64], // index k = speculative depth (0..max_k)
) -> (usize, f64) {
    let mut best_k = 0usize;
    let mut best_tps = 0.0f64;
    for (k, &t_ver) in t_verify_ms_by_k.iter().enumerate() {
        let e_acc = if (1.0 - p_accept).abs() < 1e-9 {
            (k + 1) as f64
        } else {
            (1.0 - p_accept.powi((k + 1) as i32)) / (1.0 - p_accept)
        };
        let t_total = t_ver + (k as f64) * t_draft_ms;
        let tps = if t_total > 0.0 { e_acc * 1000.0 / t_total } else { 0.0 };
        if tps > best_tps {
            best_tps = tps;
            best_k = k;
        }
    }
    (best_k, best_tps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(rows: &[Vec<f32>], _vocab: usize) -> Vec<f32> {
        rows.iter().flat_map(|r| r.iter().copied()).collect()
    }

    #[test]
    fn tree_state_tracks_parent_lineage() {
        let mut state = TreeState::new(vec![None, Some(0), Some(0)], 0u32);
        assert_eq!(state.parent(0), None);
        assert_eq!(state.parent(1), Some(0));
        state.set(1, 11);
        state.set(2, *state.get(1).unwrap());
        assert_eq!(state.get(2), Some(&11));
    }

    #[test]
    fn tree_is_prefix_closed_and_bounded() {
        let mut row = vec![0.0f32; 8];
        row[3] = 4.0;
        row[5] = 3.0;
        let flat: Vec<f32> = (0..4).flat_map(|_| row.iter().copied()).collect();
        let tree = DraftTree::from_block_logits(
            &flat,
            8,
            TreeBuildConfig {
                rank_cap: 2,
                max_nodes: 6,
                max_depth: 4,
            },
        );
        assert!(!tree.nodes.is_empty());
        assert!(tree.nodes.len() <= 6);
        assert!(tree.is_prefix_closed());
        assert!(tree.nodes.iter().all(|n| n.depth <= 4));
    }

    #[test]
    fn rejected_node_invalidates_descendants() {
        let tree = DraftTree {
            nodes: vec![
                DraftTreeNode { token: 1, parent: None, depth: 0, log_mass: 0.0 },
                DraftTreeNode { token: 2, parent: Some(0), depth: 1, log_mass: 0.0 },
            ],
        };
        let base = [0.0f32, 9.0, 0.0, 0.0];
        // Node 0 accepts (argmax 1), node 1 also accepts.
        let good = logits(&[vec![0.0, 9.0, 0.0, 0.0], vec![0.0, 0.0, 9.0, 0.0]], 4);
        let r = verify_tree_greedy(&tree, &good, &base, 4);
        assert_eq!(r.best_node, Some(1));
        assert_eq!(r.emitted_tokens, vec![1, 2, 2]);
        // Node 0 rejects: the descendant must not be considered.
        let bad = logits(&[vec![9.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 9.0, 0.0]], 4);
        let r = verify_tree_greedy(&tree, &bad, &base, 4);
        assert_eq!(r.best_node, None);
        assert_eq!(r.emitted_tokens, vec![1]); // argmax of base row
    }

    #[test]
    fn parents_u32_uses_root_sentinel() {
        let tree = DraftTree {
            nodes: vec![
                DraftTreeNode { token: 1, parent: None, depth: 0, log_mass: 0.0 },
                DraftTreeNode { token: 2, parent: Some(0), depth: 1, log_mass: 0.0 },
            ],
        };
        assert_eq!(tree.parents_u32(), vec![0, 0]);
    }

    #[test]
    fn path_q_uses_normalised_draft_marginals() {
        let tree = DraftTree {
            nodes: vec![DraftTreeNode {
                token: 1, parent: None, depth: 0, log_mass: 999.0,
            }],
        };
        let draft = logits(&[vec![0.0, 2.0, 0.0, 0.0]], 4);
        let q = path_q(&tree, 0, &draft, 4);
        let expected = 2.0f64.exp() / (1.0 + 2.0f64.exp() + 1.0 + 1.0);
        assert!((q - expected).abs() < 1e-6, "q={q}, expected={expected}");
    }

    #[test]
    fn stochastic_tree_residual_and_bonus() {
        let tree = DraftTree {
            nodes: vec![
                DraftTreeNode { token: 1, parent: None, depth: 0, log_mass: 0.0 },
                DraftTreeNode { token: 2, parent: Some(0), depth: 1, log_mass: 0.0 },
            ],
        };
        let base = [0.0f32, 9.0, 0.0, 0.0];
        // Draft marginals: depth 0 mostly token 1, depth 1 mostly token 2.
        let draft = logits(&[vec![0.0, 4.0, 0.0, 0.0], vec![0.0, 0.0, 4.0, 0.0]], 4);
        // Target rows strongly favour both drafted tokens; u=0 accepts both.
        let target = logits(&[vec![0.0, 9.0, 0.0, 0.0], vec![0.0, 0.0, 9.0, 0.0]], 4);
        let r = verify_tree_stochastic(&tree, &target, &base, &draft, 4, &[0.0, 0.0, 0.0]);
        assert_eq!(r.best_node, Some(1));
        assert_eq!(r.emitted_tokens.len(), 3);
        // A target row favouring another token at node 0 rejects; residual
        // draw picks from max(0, p - q).
        let reject_target =
            logits(&[vec![9.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 9.0, 0.0]], 4);
        let r = verify_tree_stochastic(
            &tree, &reject_target, &base, &draft, 4, &[0.999, 0.0, 0.0],
        );
        assert_eq!(r.best_node, None);
        assert_eq!(r.emitted_tokens.len(), 1);
    }

    #[test]
    fn tree_wy_scan_matches_path_replay_to_1e6() {
        // 7-node branching tree: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6}
        let parents = vec![None, Some(0), Some(0), Some(1), Some(1), Some(2), Some(2)];
        let d = 16usize;
        let mut rng = 0x1357_2468_ace0_bdf1u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3
        };
        let s0: Vec<f32> = (0..d * d).map(|_| next_f()).collect();
        let n = parents.len();
        let q: Vec<Vec<f32>> = (0..n).map(|_| (0..d).map(|_| next_f()).collect()).collect();
        let k: Vec<Vec<f32>> = (0..n).map(|_| (0..d).map(|_| next_f()).collect()).collect();
        let v: Vec<Vec<f32>> = (0..n).map(|_| (0..d).map(|_| next_f()).collect()).collect();
        let beta: Vec<f32> = (0..n).map(|_| 0.2 + next_f().abs()).collect();
        let g: Vec<f32> = (0..n).map(|_| -0.05 - next_f().abs() * 0.2).collect();

        let wy_out = tree_wy_scan_cpu(&parents, &s0, &q, &k, &v, &beta, &g, d);

        // Oracle: independent sequential GDN replay from s0 along each node's root->node path
        let mut max_abs = 0.0f32;
        for target_node in 0..n {
            let mut chain = Vec::new();
            let mut cur = Some(target_node);
            while let Some(c) = cur {
                chain.push(c);
                cur = parents[c];
            }
            chain.reverse();

            let mut s = s0.clone();
            let mut o_ref = vec![0.0f32; d];
            for &u in &chain {
                let decay = g[u].exp();
                for r in 0..d {
                    let row = &mut s[r * d..(r + 1) * d];
                    let mut pred = 0.0f32;
                    for c in 0..d {
                        row[c] *= decay;
                        pred += row[c] * k[u][c];
                    }
                    let delta = beta[u] * (v[u][r] - pred);
                    let mut acc = 0.0f32;
                    for c in 0..d {
                        row[c] += delta * k[u][c];
                        acc += row[c] * q[u][c];
                    }
                    o_ref[r] = acc;
                }
            }
            for r in 0..d {
                max_abs = max_abs.max((wy_out[target_node][r] - o_ref[r]).abs());
            }
        }
        assert!(max_abs < 1e-6, "TreeWY vs path replay mismatch: max_abs={max_abs}");
    }

    #[test]
    fn dinkelbach_selects_optimal_depth_on_28k_timings() {
        // Measured Qwen3.8-27B 28k timings: M=1 60.49 ms, M=2 75.68 ms (p=0.885),
        // hypothetical M=3 91 ms, M=4 107 ms; draft ~2.5 ms/step.
        let (best_k, best_tps) = dinkelbach_optimal_depth(0.885, 2.5, &[60.49, 75.68, 91.0, 107.0]);
        assert!(best_k >= 1, "Dinkelbach should enable speculation at p=0.885");
        assert!(best_tps > 23.0, "expected >23 tok/s, got {best_tps:.2}");
        // At low acceptance p=0.10, Dinkelbach must select k=0 (no speculation).
        let (low_k, _) = dinkelbach_optimal_depth(0.10, 2.5, &[60.49, 75.68, 91.0]);
        assert_eq!(low_k, 0);
    }
}
