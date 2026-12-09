//! Tree verify seam: RNG draws and KV commit for `decode_tree`.

use grim_core::error::Result;
use grim_core::rng::SimpleRng;
use grim_core::session::SessionT;

use crate::draft_tree::{DraftTree, TreeVerification};

/// `n` uniforms for the tree verify.
///
/// Task 0 body = the pre-seam expression in `decode_tree`: the request RNG is
/// CLONED for every draw, so all values are identical (known bug, kept here;
/// Lane C replaces it with one advancing RNG).
pub fn tree_uniforms(session: &mut dyn SessionT, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            session
                .request_rng()
                .cloned()
                .unwrap_or_else(|| SimpleRng::new(0x9E37_79B9_7F4A_7C15))
                .next_f32()
        })
        .collect()
}

/// Tentatively append one KV slot per tree node, then keep the accepted
/// prefix.
///
/// Task 0 body = the pre-seam sequence (`tentative_append(nodes)` +
/// `commit(emitted-1)`). Lane C adds the BFS-prefix refusal here.
pub fn commit_tree(
    session: &mut dyn SessionT,
    tree: &DraftTree,
    v: &TreeVerification,
) -> Result<()> {
    if let Some(kv) = session.kv_mut() {
        kv.tentative_append(tree.nodes.len())?;
        kv.commit(v.emitted_tokens.len().saturating_sub(1))?;
    }
    Ok(())
}
