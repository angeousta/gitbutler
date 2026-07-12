//! Move a commit within or across branches and stacks.

use anyhow::bail;
use but_core::RefMetadata;
use but_rebase::graph_rebase::{
    Editor, LookupStep as _, SuccessfulRebase, ToCommitSelector, ToSelector,
    mutate::{InsertSide, Reconnect},
    selector::{RelativeTo, SelectorSet, StepRange},
};

use crate::graph_manipulation::determine_parent_selector;

/// Move multiple commits.
///
/// The commits are ordered by parentage before moving so callers do not need to
/// provide them in graph order: parents before children, and for unrelated commits
/// the entrypoint's history before commits only an auxiliary region reaches.
pub fn move_commits<'meta, M: RefMetadata>(
    editor: Editor<'meta, M>,
    subject_commit_ids: impl IntoIterator<Item = gix::ObjectId>,
    relative_to: RelativeTo,
    side: InsertSide,
) -> anyhow::Result<SuccessfulRebase<'meta, M>> {
    let subject_commit_ids = subject_commit_ids.into_iter().collect::<Vec<_>>();
    if subject_commit_ids.is_empty() {
        bail!("No commits were provided to move")
    }

    let ordered_selectors = editor.order_commit_selectors_by_parentage(subject_commit_ids)?;
    let mut ordered_ids = ordered_selectors
        .iter()
        .map(|selector| editor.lookup_pick(*selector))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let ordered_ids = if matches!(side, InsertSide::Above) {
        ordered_ids.reverse();
        ordered_ids
    } else {
        ordered_ids
    };

    let mut subjects = ordered_ids.into_iter();
    let first_subject = subjects
        .next()
        .expect("non-empty commit list always has a first subject");

    let mut editor = move_one(editor, first_subject, relative_to.clone(), side)?;

    for subject_id in subjects {
        editor = move_one(editor, subject_id, relative_to.clone(), side)?;
    }

    editor.rebase()
}

/// Move one subject: detach it from where it sits — dependents healing past it — and
/// insert it relative to `anchor`. Mutates the graph without rebasing, so the plural
/// driver above can queue several moves into one rebase.
fn move_one<'meta, M: RefMetadata>(
    mut editor: Editor<'meta, M>,
    subject_commit: impl ToCommitSelector,
    anchor: impl ToSelector,
    side: InsertSide,
) -> anyhow::Result<Editor<'meta, M>> {
    let (subject_commit_selector, _) = editor.find_selectable_commit(subject_commit)?;

    let commit_range = StepRange {
        child: subject_commit_selector,
        parent: subject_commit_selector,
    };

    // Step 1: Determine the parents to disconnect.
    let parent_to_disconnect = determine_parent_selector(&editor, subject_commit_selector)?;

    // Step 2: Disconnect
    editor.disconnect_range_from(
        commit_range.clone(),
        SelectorSet::All,
        parent_to_disconnect,
        Reconnect::Heal,
    )?;

    // Step 3: Insert
    editor.insert_range(anchor, commit_range, side)?;
    Ok(editor)
}
