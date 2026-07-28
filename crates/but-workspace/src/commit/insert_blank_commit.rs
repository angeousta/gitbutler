//! Insertion of a blank commit

use anyhow::Result;
use but_core::RefMetadata;
use but_rebase::{
    commit::DateMode,
    graph_rebase::{
        CommitSelector, Editor, Pick, SuccessfulRebase, mutate::InsertSide, selector::Anchor,
    },
};

/// Inserts a blank commit relative to either a reference or a commit
pub fn insert_blank_commit<'meta, M: RefMetadata>(
    mut editor: Editor<'meta, M>,
    relative_to: Anchor,
    side: InsertSide,
) -> Result<(SuccessfulRebase<'meta, M>, CommitSelector)> {
    let commit = editor.empty_commit()?;
    let new_id = editor.new_commit(commit, DateMode::CommitterUpdateAuthorUpdate)?;

    let blank_commit_selector =
        editor.insert_pick(relative_to, Pick::new_untracked_pick(new_id), side)?;

    let outcome = editor.rebase()?;

    Ok((outcome, blank_commit_selector))
}
