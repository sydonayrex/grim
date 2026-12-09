//! Tree verify seam: RNG draws and KV commit for `decode_tree`.

use grim_core::error::{Error, Result};
use grim_core::rng::SimpleRng;
use grim_core::session::SessionT;

use crate::draft_tree::{path_is_bfs_prefix, DraftTree, TreeVerification};

/// `n` uniforms for the tree verify from ONE advancing RNG.
///
/// Draws advance the session's request RNG, so seeded requests stay
/// reproducible and each uniform is distinct. The pre-seam body cloned the
/// request RNG per draw, which made every uniform identical (known bug).
pub fn tree_uniforms(session: &mut dyn SessionT, n: usize) -> Vec<f32> {
    let mut fallback = SimpleRng::new(0x9E37_79B9_7F4A_7C15);
    let Some(rng) = session.request_rng_mut() else {
        return (0..n).map(|_| fallback.next_f32()).collect();
    };
    (0..n).map(|_| rng.next_f32()).collect()
}

/// Tentatively append one KV slot per tree node, then keep the accepted
/// prefix.
///
/// The accepted path must be the BFS prefix `0..len`: the commit keeps the
/// first `emitted-1` rows, so a non-prefix path would keep the wrong KV
/// entries. Compaction of a non-contiguous path is deferred (item D4): refuse
/// and roll the window back instead of corrupting the cache.
pub fn commit_tree(
    session: &mut dyn SessionT,
    tree: &DraftTree,
    v: &TreeVerification,
) -> Result<()> {
    if let Some(kv) = session.kv_mut() {
        let pre_len = kv.len();
        kv.tentative_append(tree.nodes.len())?;
        if !path_is_bfs_prefix(tree, v.best_node) {
            kv.rollback_to(pre_len)?;
            return Err(Error::Unimplemented(
                "tree KV compaction not implemented; unset GRIM_SPEC_TREE".into(),
            ));
        }
        kv.commit(v.emitted_tokens.len().saturating_sub(1))?;
    }
    Ok(())
}
