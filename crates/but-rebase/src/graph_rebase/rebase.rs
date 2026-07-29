//! Perform the actual rebase operations

use crate::graph_rebase::graph_editor::Edge;
use std::{
    collections::{HashSet, VecDeque},
    fmt::Write as _,
};

use anyhow::{Context, Result, bail};
use but_core::RefMetadata;
use but_graph::workspace::commit::is_managed_workspace_by_message;
use gix::refs::{
    Target,
    transaction::{Change, LogChange, PreviousValue, RefEdit},
};

use crate::graph_rebase::graph_editor::{PickIndex, WsParentKind};
use crate::graph_rebase::{
    Editor, EditorCore, GraphEditor, Step, SuccessfulRebase,
    cherry_pick::{CherryPickOutcome, cherry_pick, merge_base},
    util::collect_ordered_parents_with_indices,
};

/// The emitted parent positions of a managed workspace merge that are not writable as real
/// parents: a NON-FAITHFUL position whose commit is identical to an earlier one's, or an
/// ancestor of any other parent — the empty-lane rule (git cannot repeat a parent, and merge
/// semantics drop a parent fully contained in another) applied to whatever surgery
/// produced. Faithful positions — real on-disk parents whose edge is untouched — are never
/// dropped: a rebase that changed nothing must reproduce the merge verbatim, however
/// the on-disk parents relate to each other. Equal ids keep the first position; ancestry
/// drops the contained one regardless of order (containment is transitive, so testing
/// against every other parent is exact).
fn contained_parents(
    repo: &gix::Repository,
    ontos: &[gix::ObjectId],
    faithful: impl Fn(usize) -> bool,
) -> Result<HashSet<usize>> {
    let mut contained = HashSet::new();
    for i in 0..ontos.len() {
        if faithful(i) {
            continue;
        }
        for j in 0..ontos.len() {
            if i == j {
                continue;
            }
            let is_contained = if ontos[i] == ontos[j] {
                j < i
            } else {
                merge_base(repo, ontos[i], ontos[j])? == Some(ontos[i])
            };
            if is_contained {
                contained.insert(i);
                break;
            }
        }
    }
    Ok(contained)
}

impl<'meta, M: RefMetadata> Editor<'meta, M> {
    /// Perform the rebase IN PLACE: each mutable pick's commit id is rewritten where it
    /// stands, in dependency order, so a pick's parents already hold rebased ids by the
    /// time it is picked. Entry ids never change — parent arrays, positions, groups, and every
    /// outstanding selector stay valid across the rebase.
    #[tracing::instrument(level = "debug", skip_all, err(Debug))]
    pub fn rebase(self) -> Result<SuccessfulRebase<'meta, M>> {
        crate::graph_rebase::positions::assert_positions_total(&self.graph)?;

        let EditorCore {
            graph,
            checkouts,
            repo,
            history,
            project_meta,
            meta,
        } = self.core;
        let (mut graph, mut history) = (graph, history);
        let mut ref_edits = vec![];
        let mut unchanged_references = vec![];

        // Every tip (an entry with no children) seeds the traversal so every commit is
        // visited — immutable picks and tombstones are left untouched where they stand.
        let rebase_heads = graph.tips().collect::<Vec<_>>();
        let steps_to_pick = order_steps_picking(&graph, &rebase_heads)?;

        for step_idx in steps_to_pick {
            let Step::Pick(pick) = graph.step_view(step_idx.into()) else {
                // Tombstones have nothing to rewrite.
                continue;
            };
            if !pick.mutable {
                // Immutable picks keep their id: no cherry-pick to run, nothing to record
                // in the history mapping.
                continue;
            }

            // Only resolve the graph parents when we actually need them — a pick with
            // `preserved_parents` already carries its onto-commits.
            let onto_picks: Vec<PickIndex>;
            let mut onto_indices: Vec<Option<usize>> = Vec::new();
            let mut ontos = match pick.preserved_parents.clone() {
                Some(ontos) => ontos,
                None => {
                    let ordered = collect_ordered_parents_with_indices(&graph, step_idx);
                    onto_indices = ordered.iter().map(|&(_, index)| index).collect();
                    onto_picks = ordered.into_iter().map(|(pick, _)| pick).collect();
                    onto_picks
                        .iter()
                        .map(|&idx| {
                            graph
                                .commit_id(idx)
                                .context("BUG: ordered parents must be picks")
                        })
                        .collect::<Result<Vec<_>>>()?
                }
            };

            // The empty-lane write rule below applies only to a managed workspace merge, and
            // only when its parent entries are graph-backed — a preserved-parents pick carries
            // its onto-commits ready-made and is left alone.
            let is_managed_ws_pick = pick.preserved_parents.is_none()
                && repo
                    .find_commit(pick.id)
                    .ok()
                    .and_then(|commit| {
                        commit
                            .message_raw()
                            .ok()
                            .map(is_managed_workspace_by_message)
                    })
                    .unwrap_or(false);
            if is_managed_ws_pick {
                // The product rule for managed workspace merges, applied at write time: what
                // gets written is the merge's REAL parents. An empty branch is a declared lane,
                // not ancestry — git cannot repeat a parent, and order-dependent merge
                // resolution can drop one contained in another — so a minted entry is never
                // written, however its commit relates to the others. Faithful entries (ingested
                // real parents, edge untouched) are written verbatim, which keeps a no-op rebase
                // byte-identical with the product writer instead of "materializing" lanes. Only
                // what surgery produced is left to judge by containment.
                // Each onto carries the parent index it came from, so a verdict lands on the entry
                // it was made about — the emitted order skips and flattens, and a position is not
                // a parent index.
                let by_index = graph.ws_parent_kinds(step_idx);
                let kind = |pos: usize| -> WsParentKind {
                    onto_indices
                        .get(pos)
                        .copied()
                        .flatten()
                        .and_then(|index| by_index.get(index).copied())
                        .unwrap_or(WsParentKind::Surgical)
                };
                let mut drop: HashSet<usize> = (0..ontos.len())
                    .filter(|&pos| kind(pos) == WsParentKind::Minted)
                    .collect();
                drop.extend(contained_parents(&repo, &ontos, |pos| {
                    kind(pos) == WsParentKind::Faithful
                })?);
                // The merge's link to HISTORY is not a lane. Every lane can be empty — then none
                // contributes a leg — but the workspace commit still RESTS on its base, and the
                // entry each lane's anchor names is that resting point. Dropping the last one would
                // sever the workspace from the history it is a view of and leave a root commit, so
                // the floor survives: the merge always keeps a parent.
                if drop.len() == ontos.len()
                    && let Some(floor) = drop.iter().copied().min()
                {
                    drop.remove(&floor);
                }
                if !drop.is_empty() {
                    let mut pos = 0usize;
                    ontos.retain(|_| {
                        let keep = !drop.contains(&pos);
                        pos += 1;
                        keep
                    });
                }
            }

            let outcome = cherry_pick(
                &repo,
                pick.id,
                &ontos,
                pick.pick_mode,
                pick.tree_merge_mode,
                pick.sign_commit,
            )?;

            if matches!(outcome, CherryPickOutcome::ConflictedCommit(_)) && !pick.conflictable {
                bail!(
                    "Commit {} was marked as not conflictable, but resulted in a conflicted state",
                    pick.id
                );
            }

            match outcome {
                CherryPickOutcome::Commit(new_id)
                | CherryPickOutcome::ConflictedCommit(new_id)
                | CherryPickOutcome::Identity(new_id) => {
                    graph.set_commit_id(step_idx, new_id);
                    if !pick.exclude_from_tracking {
                        history.update_mapping(pick.id, new_id);
                    }
                }
                CherryPickOutcome::FailedToMergeBases {
                    base_merge_failed,
                    bases,
                    onto_merge_failed,
                    ontos,
                } => {
                    // Exit early - the rebase failed because it encountered a commit it couldn't pick
                    bail!(format_base_merge_error(
                        pick.id,
                        base_merge_failed,
                        bases,
                        onto_merge_failed,
                        ontos
                    ));
                }
            }
        }

        // References need no rewrite at all — their position's `on` entry now carries the
        // rebased id. All that remains is emitting the ref transaction: every live, mutable,
        // positioned reference moves to its pick's new commit.
        for step_idx in graph.ref_indices() {
            let record = graph
                .state_of(step_idx.into())
                .expect("ref_indices only yields references");
            if !record.live || !record.mutable || !graph.is_positioned(step_idx) {
                // Dead records keep their retained name and position; immutable references
                // keep their record and position but are never moved, created, or deleted.
                continue;
            }
            let refname = record.refname.clone();
            let resolved_pick = crate::graph_rebase::positions::resolve_to_pick(&graph, step_idx)
                .context("References should resolve to a commit")?;
            let to_reference = match graph.commit_id(resolved_pick) {
                Some(id) => id,
                None => bail!("A reference's position does not resolve to a pick"),
            };

            let expected = match repo.try_find_reference(&refname)? {
                Some(reference) => match reference.target() {
                    gix::refs::TargetRef::Object(id) if id == to_reference => {
                        unchanged_references.push(refname);
                        continue;
                    }
                    target @ gix::refs::TargetRef::Object(_) => {
                        PreviousValue::MustExistAndMatch(target.into())
                    }
                    gix::refs::TargetRef::Symbolic(name) => {
                        bail!("Attempted to update the symbolic reference {name}");
                    }
                },
                None => PreviousValue::MustNotExist,
            };
            ref_edits.push(RefEdit {
                name: refname,
                change: Change::Update {
                    log: LogChange::default(),
                    expected,
                    new: Target::Object(to_reference),
                },
                deref: false,
            });
        }

        // Find deleted references. The deletion universe is the mutable references that
        // existed at creation, straight from the ref table.
        let creation_refs: Vec<gix::refs::FullName> =
            graph.creation_references().cloned().collect();
        for reference in creation_refs.iter() {
            if !ref_edits
                .iter()
                .any(|e| e.name.as_ref() == reference.as_ref())
                && !unchanged_references
                    .iter()
                    .any(|e| e.as_ref() == reference.as_ref())
            {
                ref_edits.push(RefEdit {
                    name: reference.clone(),
                    change: Change::Delete {
                        log: gix::refs::transaction::RefLog::AndReference,
                        expected: PreviousValue::MustExist,
                    },
                    deref: false,
                });
            }
        }

        Ok(SuccessfulRebase {
            core: EditorCore {
                graph,
                checkouts,
                repo,
                history,
                project_meta,
                meta,
            },
            ref_edits,
        })
    }
}

/// Creates a list of step indicies ordered in the dependency order.
///
/// We do this by first doing a breadth-first traversal down from the heads
/// (usually the childless tips of the node arena) in order
/// to determine which steps are reachable, and what the bottom most steps are.
///
/// Then, we do a second traversal up from those bottom most
/// steps.
///
/// This second traversal ensures that all the parents of any given entry have
/// been seen, before traversing it.
fn order_steps_picking(graph: &GraphEditor, heads: &[PickIndex]) -> Result<VecDeque<PickIndex>> {
    // References take no part in the pick order (no edges, replayed separately) —
    // the head type keeps them out. Picks AND tombstones must all be traversed,
    // or their subtree is orphaned.
    let mut heads: Vec<PickIndex> = heads.to_vec();
    let mut seen = heads.iter().cloned().collect::<HashSet<PickIndex>>();
    // Reachable entries with no parents.
    let mut bases = VecDeque::new();

    while let Some(head) = heads.pop() {
        let parents = graph.parents(head);

        if parents.is_empty() {
            bases.push_back(head);
            continue;
        }

        for t in parents {
            if seen.insert(t) {
                heads.push(t);
            }
        }
    }

    // Now we want to create a vector that contains all the steps in
    // dependency order.
    let mut ordered = bases.clone();
    let mut retraversed = bases.iter().cloned().collect::<HashSet<_>>();

    while let Some(base) = bases.pop_front() {
        for &Edge { child: s, .. } in graph.incoming_edges(base) {
            // We only want to queue entries for traversing that have had all of their parents traversed.
            let all_parents_seen = graph.parents(s).iter().all(|t| retraversed.contains(t));
            if all_parents_seen && seen.contains(&s) && retraversed.insert(s) {
                bases.push_back(s);
                ordered.push_back(s);
            };
        }
    }

    // A cycle strands its members: reached on the way down, never re-orderable on the way
    // up because each waits on the other. Rebasing a partial order would silently rewrite
    // some commits and leave the rest pointing at the ids they replaced.
    if ordered.len() != seen.len() {
        bail!("BUG: Rebase editor graph contains a cycle");
    }
    Ok(ordered)
}

fn format_base_merge_error(
    target: gix::ObjectId,
    base_merge_failed: bool,
    bases: Option<Vec<gix::ObjectId>>,
    onto_merge_failed: bool,
    ontos: Option<Vec<gix::ObjectId>>,
) -> String {
    fn fmt_side(out: &mut String, kind: &str, failed: bool, shas: Option<Vec<gix::ObjectId>>) {
        if failed {
            if let Some(shas) = shas {
                writeln!(
                    out,
                    "Encountered a conflict while merging the commit's {kind}: {}.",
                    shas.iter()
                        .map(|s| s.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
                .ok();
            } else {
                writeln!(
                    out,
                    "Encountered a conflict while merging the commit's {kind}."
                )
                .ok();
            }
        }
    }

    let mut out = "".to_string();
    writeln!(
        &mut out,
        "Failed to merge bases while cherry picking commit {target}."
    )
    .ok();
    fmt_side(&mut out, "original bases", base_merge_failed, bases);
    fmt_side(&mut out, "new bases", onto_merge_failed, ontos);
    writeln!(
        &mut out,
        "Any ids mentioned may be in-memory and inaccessible through the git CLI."
    )
    .ok();
    out
}

#[cfg(test)]
mod test {
    mod order_steps_picking {
        use std::str::FromStr;

        use anyhow::Result;

        use crate::graph_rebase::{
            GraphEditor, Pick, rebase::order_steps_picking, testing::render_ascii_graph,
        };

        #[test]
        fn basic_scenario() -> Result<()> {
            let mut graph = GraphEditor::default();
            let a = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "1000000000000000000000000000000000000000",
            )?)));
            let b = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "2000000000000000000000000000000000000000",
            )?)));
            let c = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "3000000000000000000000000000000000000000",
            )?)));

            graph.push_parent(a, b);
            graph.push_parent(b, c);

            snapbox::assert_data_eq!(
                render_ascii_graph(&graph, |_| None),
                snapbox::str![[r#"
●  1000000
●  2000000
●  3000000
"#]]
            );

            let ordered_from_a = order_steps_picking(&graph, &graph.tips().collect::<Vec<_>>())?;
            assert_eq!(&ordered_from_a, &[c, b, a]);

            Ok(())
        }

        #[test]
        fn incomplete_order_from_a_cycle_is_rejected() -> Result<()> {
            let mut graph = GraphEditor::default();
            let commit = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "1000000000000000000000000000000000000000",
            )?)));
            graph.push_parent(commit, commit);

            // A self-parent leaves no tip at all, so the walk starts from nothing and
            // orders nothing — the partial result the guard exists to reject.
            let err = order_steps_picking(&graph, &[commit])
                .expect_err("a cyclic graph must not produce a partial rebase mapping");
            assert_eq!(err.to_string(), "BUG: Rebase editor graph contains a cycle");

            Ok(())
        }

        #[test]
        fn complex_scenario() -> Result<()> {
            let mut graph = GraphEditor::default();
            let a = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "1000000000000000000000000000000000000000",
            )?)));
            let b = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "2000000000000000000000000000000000000000",
            )?)));
            let c = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "3000000000000000000000000000000000000000",
            )?)));
            let d = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "4000000000000000000000000000000000000000",
            )?)));
            let e = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "5000000000000000000000000000000000000000",
            )?)));
            let f = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "6000000000000000000000000000000000000000",
            )?)));
            let g = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "7000000000000000000000000000000000000000",
            )?)));
            let h = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "8000000000000000000000000000000000000000",
            )?)));
            let i = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "9000000000000000000000000000000000000000",
            )?)));
            let j = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "1100000000000000000000000000000000000000",
            )?)));

            graph.push_parent(a, b);
            graph.push_parent(b, c);
            graph.push_parent(c, d);
            graph.push_parent(d, e);

            graph.push_parent(f, g);
            graph.push_parent(g, c);

            graph.push_parent(h, d);

            graph.push_parent(i, j);

            snapbox::assert_data_eq!(
                render_ascii_graph(&graph, |_| None),
                snapbox::str![[r#"
●  1000000
●  2000000
│ ●  6000000
│ ●  7000000
├─╯
●  3000000
│ ●  8000000
├─╯
●  4000000
●  5000000
●  9000000
●  1100000
"#]]
            );

            let ordered_from_a = order_steps_picking(&graph, &[f, h])?;
            assert_eq!(&ordered_from_a, &[e, d, c, h, g, f]);

            Ok(())
        }

        #[test]
        fn merge_scenario() -> Result<()> {
            let mut graph = GraphEditor::default();
            let a = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "1000000000000000000000000000000000000000",
            )?)));
            let b = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "2000000000000000000000000000000000000000",
            )?)));
            let c = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "3000000000000000000000000000000000000000",
            )?)));
            let d = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "4000000000000000000000000000000000000000",
            )?)));
            let e = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "5000000000000000000000000000000000000000",
            )?)));

            graph.push_parent(a, b);
            graph.push_parent(b, c);

            graph.push_parent(a, d);
            graph.push_parent(d, e);
            graph.push_parent(e, b);

            snapbox::assert_data_eq!(
                render_ascii_graph(&graph, |_| None),
                snapbox::str![[r#"
●    1000000
├─╮
│ ●  4000000
│ ●  5000000
├─╯
●  2000000
●  3000000
"#]]
            );

            let ordered_from_a = order_steps_picking(&graph, &graph.tips().collect::<Vec<_>>())?;
            assert_eq!(&ordered_from_a, &[c, b, e, d, a]);

            Ok(())
        }

        #[test]
        fn merge_flipped_scenario() -> Result<()> {
            let mut graph = GraphEditor::default();
            let a = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "1000000000000000000000000000000000000000",
            )?)));
            let b = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "2000000000000000000000000000000000000000",
            )?)));
            let c = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "3000000000000000000000000000000000000000",
            )?)));
            let d = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "4000000000000000000000000000000000000000",
            )?)));
            let e = graph.add_node(Some(Pick::new_pick(gix::ObjectId::from_str(
                "5000000000000000000000000000000000000000",
            )?)));

            graph.push_parent(a, d);
            graph.push_parent(d, e);
            graph.push_parent(e, b);
            graph.push_parent(b, c);

            graph.push_parent(a, b);

            snapbox::assert_data_eq!(
                render_ascii_graph(&graph, |_| None),
                snapbox::str![[r#"
●    1000000
├─╮
● │  4000000
● │  5000000
├─╯
●  2000000
●  3000000
"#]]
            );

            let ordered_from_a = order_steps_picking(&graph, &graph.tips().collect::<Vec<_>>())?;
            assert_eq!(&ordered_from_a, &[c, b, e, d, a]);

            Ok(())
        }
    }
}
