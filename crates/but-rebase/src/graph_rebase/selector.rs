//! How callers address entries and ranges: the anchor and range input types.

use anyhow::{Result, anyhow};

use crate::graph_rebase::{CommitSelector, RefSelector, Selector};

/// A location to position an operation against — a commit, a reference, or a selector
/// already in hand. THE one union input of the editor's surface: operations that anchor
/// work somewhere take `impl Into<Anchor>`, so "insert above this commit" and "insert
/// below that branch" stay one call each, while subject parameters stay typed.
///
/// Resolution happens inside the operation
/// ([`Editor::resolve_anchor`](crate::graph_rebase::Editor::resolve_anchor)): a commit id
/// or reference name that is not in the graph fails there.
#[derive(Debug, Clone)]
pub enum Anchor {
    /// A commit, found by id.
    Commit(gix::ObjectId),
    /// A reference, found by name.
    Reference(gix::refs::FullName),
    /// An entry already selected — bound at capture, no resolution needed. Where the
    /// other variants mean "whatever currently holds this id or name", this means "this
    /// entry, whatever happens to it".
    Resolved(Selector),
}

impl From<gix::ObjectId> for Anchor {
    fn from(value: gix::ObjectId) -> Self {
        Self::Commit(value)
    }
}

impl From<gix::Id<'_>> for Anchor {
    fn from(value: gix::Id<'_>) -> Self {
        Self::Commit(value.detach())
    }
}

impl From<gix::refs::FullName> for Anchor {
    fn from(value: gix::refs::FullName) -> Self {
        Self::Reference(value)
    }
}

impl From<&gix::refs::FullNameRef> for Anchor {
    fn from(value: &gix::refs::FullNameRef) -> Self {
        Self::Reference(value.to_owned())
    }
}

impl From<&gix::refs::FullName> for Anchor {
    fn from(value: &gix::refs::FullName) -> Self {
        Self::Reference(value.to_owned())
    }
}

impl From<Selector> for Anchor {
    fn from(value: Selector) -> Self {
        Self::Resolved(value)
    }
}

impl From<CommitSelector> for Anchor {
    fn from(value: CommitSelector) -> Self {
        Self::Resolved(value.into())
    }
}

impl From<RefSelector> for Anchor {
    fn from(value: RefSelector) -> Self {
        Self::Resolved(value.into())
    }
}

/// Defines the start and end of a range by pointing to its parent-most and child-most entries.
#[derive(Debug, Clone, Copy)]
pub struct StepRange {
    /// The child-most entry contained within the range being defined.
    pub child: Selector,
    /// The parent-most entry contained within the range being defined.
    pub parent: Selector,
}

/// A non-empty set of anchors.
#[derive(Debug, Clone)]
pub struct SomeSelectors {
    selectors: Vec<Anchor>,
}

impl SomeSelectors {
    /// Build a selector set from any anchor-convertible inputs; errors when empty.
    pub fn new<T>(selectors: impl IntoIterator<Item = T>) -> Result<Self>
    where
        T: Into<Anchor>,
    {
        let selectors: Vec<Anchor> = selectors.into_iter().map(Into::into).collect();

        if selectors.is_empty() {
            return Err(anyhow!("Invalid selector set: This cannot be empty"));
        }

        Ok(Self { selectors })
    }

    /// Returns the anchors as a slice.
    pub fn as_slice(&self) -> &[Anchor] {
        &self.selectors
    }
}

impl<T> TryFrom<Vec<T>> for SomeSelectors
where
    T: Into<Anchor>,
{
    type Error = anyhow::Error;

    fn try_from(value: Vec<T>) -> std::result::Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Which children or parents an operation (currently disconnect) applies to.
#[derive(Debug, Clone, Default)]
pub enum SelectorSet {
    /// Select all of the children or parents.
    #[default]
    All,
    /// No children or parents should be selected.
    None,
    /// A subset of children or parents should be selected.
    Some(SomeSelectors),
}

#[cfg(test)]
mod test {

    use super::*;

    #[test]
    fn empty_selector_set_creation_fails() {
        let empty_parent_set = SomeSelectors::new(Vec::<gix::ObjectId>::new())
            .expect_err("expected empty selector set creation to fail");
        assert!(
            empty_parent_set
                .to_string()
                .contains("Invalid selector set: This cannot be empty"),
            "unexpected error: {empty_parent_set:#}"
        );
    }
}
