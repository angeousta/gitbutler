//! Move a commit within or across branches and stacks.

use anyhow::bail;
use but_core::RefMetadata;
use but_rebase::graph_rebase::{
    CommitSelector, Editor, SuccessfulRebase,
    mutate::{InsertSide, Reconnect},
    selector::{Anchor, SelectorSet, StepRange},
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
    relative_to: Anchor,
    side: InsertSide,
) -> anyhow::Result<SuccessfulRebase<'meta, M>> {
    let subject_commit_ids = subject_commit_ids.into_iter().collect::<Vec<_>>();
    if subject_commit_ids.is_empty() {
        bail!("No commits were provided to move")
    }

    let subjects = editor.select_commits(subject_commit_ids)?;
    let mut ordered = editor.order_commit_selectors_by_parentage(subjects)?;
    if matches!(side, InsertSide::Above) {
        ordered.reverse();
    }

    let mut subjects = ordered.into_iter();
    let first_subject = subjects
        .next()
        .expect("non-empty commit list always has a first subject");

    let mut editor = move_one(editor, first_subject, relative_to.clone(), side)?;

    for subject in subjects {
        editor = move_one(editor, subject, relative_to.clone(), side)?;
    }

    editor.rebase()
}

/// Move one subject: detach it from where it sits — dependents healing past it — and
/// insert it relative to `anchor`. Mutates the graph without rebasing, so the plural
/// driver above can queue several moves into one rebase.
fn move_one<'meta, M: RefMetadata>(
    mut editor: Editor<'meta, M>,
    subject_commit: CommitSelector,
    anchor: Anchor,
    side: InsertSide,
) -> anyhow::Result<Editor<'meta, M>> {
    let subject = but_rebase::graph_rebase::Selector::from(subject_commit);
    let commit_range = StepRange {
        child: subject,
        parent: subject,
    };

    let parent_to_disconnect = determine_parent_selector(&editor, subject)?;
    editor.disconnect_range_from(
        commit_range,
        SelectorSet::All,
        parent_to_disconnect,
        Reconnect::Heal,
    )?;
    editor.insert_range(anchor, commit_range, side)?;
    Ok(editor)
}
