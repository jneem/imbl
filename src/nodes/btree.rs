// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use std::collections::VecDeque;
use std::mem;
use std::num::NonZeroUsize;
use std::ops::{Bound, RangeBounds};

use archery::{SharedPointer, SharedPointerKind};
use equivalent::Comparable;
use imbl_sized_chunks::Chunk;

pub(crate) use crate::config::ORD_CHUNK_SIZE as NODE_SIZE;

const MEDIAN: usize = NODE_SIZE / 2;
const THIRD: usize = NODE_SIZE / 3;
const NUM_CHILDREN: usize = NODE_SIZE + 1;

/// A node in a `B+Tree`.
///
/// The main tree representation uses [`Branch`] and [`Leaf`]; this is only used
/// in places that want to handle either a branch or a leaf.
#[derive(Debug)]
pub(crate) enum Node<K, V, P: SharedPointerKind> {
    Branch(SharedPointer<Branch<K, V, P>, P>),
    Leaf(SharedPointer<Leaf<K, V>, P>),
}

impl<K: Ord + std::fmt::Debug, V: std::fmt::Debug, P: SharedPointerKind> Branch<K, V, P> {
    #[cfg(any(test, fuzzing))]
    fn check_sane(&self, is_root: bool, rightmost: bool) -> usize {
        assert!(self.keys.len() >= if is_root { 1 } else { THIRD });
        assert_eq!(self.keys.len() + 1, self.children.len());
        assert!(self.keys.windows(2).all(|w| w[0] < w[1]));
        match &self.children {
            Children::Leaves { leaves } => {
                for i in 0..self.keys.len() {
                    let left = &leaves[i];
                    let right = &leaves[i + 1];
                    assert!(left.keys.last().unwrap().0 < self.keys[i]);
                    assert!(self.keys[i] <= right.keys.first().unwrap().0);
                }
                let (last, prefix) = leaves.split_last().unwrap();
                prefix
                    .iter()
                    .map(|child| child.check_sane(THIRD))
                    .sum::<usize>()
                    + last.check_sane(if rightmost { 1 } else { THIRD })
            }
            Children::Branches { branches, level } => {
                for i in 0..self.keys.len() {
                    let left = &branches[i];
                    let right = &branches[i + 1];
                    assert!(left.max().unwrap().0 < self.keys[i]);
                    assert!(self.keys[i] <= right.min().unwrap().0);
                    assert!(left.level() == level.get() - 1);
                    assert!(right.level() == level.get() - 1);
                }
                let (last, prefix) = branches.split_last().unwrap();
                prefix
                    .iter()
                    .map(|child| child.check_sane(false, false))
                    .sum::<usize>()
                    + last.check_sane(false, rightmost)
            }
        }
    }
}
impl<K: Ord + std::fmt::Debug, V: std::fmt::Debug> Leaf<K, V> {
    #[cfg(any(test, fuzzing))]
    fn check_sane(&self, min_keys: usize) -> usize {
        assert!(self.keys.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(self.keys.len() >= min_keys);
        self.keys.len()
    }
}
impl<K: Ord + std::fmt::Debug, V: std::fmt::Debug, P: SharedPointerKind> Node<K, V, P> {
    /// Check invariants
    #[cfg(any(test, fuzzing))]
    pub(crate) fn check_sane(&self) -> usize {
        match self {
            Node::Branch(branch) => branch.check_sane(true, true),
            Node::Leaf(leaf) => leaf.check_sane(0),
        }
    }
}

impl<K, V, P: SharedPointerKind> Node<K, V, P> {
    pub(crate) fn unit(key: K, value: V) -> Self {
        Node::Leaf(SharedPointer::new(Leaf {
            keys: Chunk::unit((key, value)),
        }))
    }

    fn level(&self) -> usize {
        match self {
            Node::Branch(branch) => branch.level(),
            Node::Leaf(_) => 0,
        }
    }

    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Node::Branch(a), Node::Branch(b)) => SharedPointer::ptr_eq(a, b),
            (Node::Leaf(a), Node::Leaf(b)) => SharedPointer::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// A branch node in a `B+Tree`.
/// Invariants:
/// * keys are ordered and unique
/// * keys.len() + 1 == children.len()
/// * all children have level = level - 1 (or level is 1 and all children are leaves)
/// * all keys in the subtree at children[i] are between keys[i - 1] (if i > 0) and keys[i] (if i < keys.len()).
/// * the root branch has at least one key. Other branches have at least `THIRD` keys.
#[derive(Debug)]
pub(crate) struct Branch<K, V, P: SharedPointerKind> {
    keys: Chunk<K, NODE_SIZE>,
    children: Children<K, V, P>,
}

#[derive(Debug)]
pub(crate) enum Children<K, V, P: SharedPointerKind> {
    /// implicitly level 1
    Leaves {
        leaves: Chunk<SharedPointer<Leaf<K, V>, P>, NUM_CHILDREN>,
    },
    /// level >= 2
    Branches {
        branches: Chunk<SharedPointer<Branch<K, V, P>, P>, NUM_CHILDREN>,
        /// The level of the tree node that contains these children.
        ///
        /// Leaves have level zero, so branches have level at least one. Since this is the
        /// level of something containing branches, it is at least two.
        level: NonZeroUsize,
    },
}

impl<K, V, P: SharedPointerKind> Children<K, V, P> {
    fn unit(child: Node<K, V, P>) -> Self {
        match child {
            Node::Leaf(leaf) => Self::Leaves {
                leaves: Chunk::unit(leaf),
            },
            Node::Branch(branch) => Self::Branches {
                level: NonZeroUsize::new(branch.level() + 1).unwrap(),
                branches: Chunk::unit(branch),
            },
        }
    }

    fn len(&self) -> usize {
        match self {
            Children::Leaves { leaves } => leaves.len(),
            Children::Branches { branches, .. } => branches.len(),
        }
    }
    fn drain_from_front(&mut self, other: &mut Self, count: usize) {
        match (self, other) {
            (
                Children::Leaves { leaves },
                Children::Leaves {
                    leaves: other_leaves,
                },
            ) => leaves.drain_from_front(other_leaves, count),
            (
                Children::Branches { branches, .. },
                Children::Branches {
                    branches: other_branches,
                    ..
                },
            ) => branches.drain_from_front(other_branches, count),
            _ => panic!("mismatched drain_from_front"),
        }
    }
    fn drain_from_back(&mut self, other: &mut Self, count: usize) {
        match (self, other) {
            (
                Children::Leaves { leaves },
                Children::Leaves {
                    leaves: other_leaves,
                },
            ) => leaves.drain_from_back(other_leaves, count),
            (
                Children::Branches { branches, .. },
                Children::Branches {
                    branches: other_branches,
                    ..
                },
            ) => branches.drain_from_back(other_branches, count),
            _ => panic!("mismatched drain_from_back"),
        }
    }
    fn extend(&mut self, other: &Self) {
        match (self, other) {
            (
                Children::Leaves { leaves },
                Children::Leaves {
                    leaves: other_leaves,
                },
            ) => leaves.extend(other_leaves.iter().cloned()),
            (
                Children::Branches { branches, .. },
                Children::Branches {
                    branches: other_branches,
                    ..
                },
            ) => branches.extend(other_branches.iter().cloned()),
            _ => panic!("mismatched extend"),
        }
    }
    fn insert_front(&mut self, other: &Self) {
        match (self, other) {
            (
                Children::Leaves { leaves },
                Children::Leaves {
                    leaves: other_leaves,
                },
            ) => leaves.insert_from(0, other_leaves.iter().cloned()),
            (
                Children::Branches { branches, .. },
                Children::Branches {
                    branches: other_branches,
                    ..
                },
            ) => branches.insert_from(0, other_branches.iter().cloned()),
            _ => panic!("mismatched insert_front"),
        }
    }
    fn insert(&mut self, index: usize, node: Node<K, V, P>) {
        match (self, node) {
            (Children::Leaves { leaves }, Node::Leaf(node)) => leaves.insert(index, node),
            (Children::Branches { branches, .. }, Node::Branch(node)) => {
                branches.insert(index, node)
            }
            _ => panic!("mismatched insert"),
        }
    }
    fn push_back(&mut self, node: Node<K, V, P>) {
        match (self, node) {
            (Children::Leaves { leaves }, Node::Leaf(node)) => leaves.push_back(node),
            (Children::Branches { branches, .. }, Node::Branch(node)) => branches.push_back(node),
            _ => panic!("mismatched push_back"),
        }
    }
    fn split_off(&mut self, at: usize) -> Self {
        match self {
            Children::Leaves { leaves } => Children::Leaves {
                leaves: leaves.split_off(at),
            },
            Children::Branches { branches, level } => Children::Branches {
                branches: branches.split_off(at),
                level: *level,
            },
        }
    }
}

impl<K, V, P: SharedPointerKind> Branch<K, V, P> {
    fn unit(child: Node<K, V, P>) -> Self {
        Self {
            keys: Chunk::new(),
            children: Children::unit(child),
        }
    }

    pub(crate) fn pop_single_child(&mut self) -> Option<Node<K, V, P>> {
        if self.children.len() == 1 {
            debug_assert_eq!(self.keys.len(), 0);
            Some(match &mut self.children {
                Children::Leaves { leaves } => Node::Leaf(leaves.pop_back()),
                Children::Branches { branches, .. } => Node::Branch(branches.pop_back()),
            })
        } else {
            None
        }
    }

    fn level(&self) -> usize {
        match &self.children {
            Children::Leaves { .. } => 1,
            Children::Branches { level, .. } => level.get(),
        }
    }
}

/// A leaf node in a `B+Tree`.
///
/// Invariants:
/// * keys are ordered and unique
/// * leaf is the lowest level in the tree (level 0)
/// * non-root leaves have at least THIRD keys, with a minimum of one for the rightmost leaf
#[derive(Debug)]
pub(crate) struct Leaf<K, V> {
    keys: Chunk<(K, V), NODE_SIZE>,
}

impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Node<K, V, P> {
    /// Removes a key from the node or its children.
    /// Returns `true` if the node is underflowed and should be rebalanced.
    pub(crate) fn remove<Q>(&mut self, key: &Q, removed: &mut Option<(K, V)>) -> bool
    where
        Q: Comparable<K> + ?Sized,
    {
        match self {
            Node::Branch(branch) => SharedPointer::make_mut(branch).remove(key, removed),
            Node::Leaf(leaf) => SharedPointer::make_mut(leaf).remove(key, removed),
        }
    }
}

impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Branch<K, V, P> {
    pub(crate) fn remove<Q>(&mut self, key: &Q, removed: &mut Option<(K, V)>) -> bool
    where
        Q: Comparable<K> + ?Sized,
    {
        let i = slice_ext::binary_search_by(&self.keys, |k| key.compare(k).reverse())
            .map(|x| x + 1)
            .unwrap_or_else(|x| x);
        let rebalance = match &mut self.children {
            Children::Leaves { leaves } => {
                SharedPointer::make_mut(&mut leaves[i]).remove(key, removed)
            }
            Children::Branches { branches, .. } => {
                SharedPointer::make_mut(&mut branches[i]).remove(key, removed)
            }
        };
        if rebalance {
            self.branch_rebalance_children(i);
        }
        // Underflow if the branch is < 1/2 full. Since the branches are relatively
        // rarely rebalanced (given relaxed leaf underflow), we can afford to be
        // a bit more conservative here.
        self.keys.len() < MEDIAN
    }
}

impl<K: Ord + Clone, V: Clone> Leaf<K, V> {
    pub(crate) fn remove<Q>(&mut self, key: &Q, removed: &mut Option<(K, V)>) -> bool
    where
        Q: Comparable<K> + ?Sized,
    {
        if let Ok(i) = slice_ext::binary_search_by(&self.keys, |(k, _)| key.compare(k).reverse()) {
            *removed = Some(self.keys.remove(i));
            // Underflow if the leaf is < 1/3 full. This relaxed underflow (vs. 1/2 full) is
            // useful to prevent degenerate cases where a random insert/remove workload will
            // constantly merge/split a leaf.
            self.keys.len() < THIRD
        } else {
            false
        }
    }
}

impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Branch<K, V, P> {
    #[cold]
    pub(crate) fn branch_rebalance_children(&mut self, underflow_idx: usize) {
        let left_idx = underflow_idx.saturating_sub(1);
        match &mut self.children {
            Children::Leaves { leaves } => {
                let (left, mid, right) = match &leaves[left_idx..] {
                    [left, mid, right, ..] if underflow_idx != 0 => {
                        (&**left, &**mid, Some(&**right))
                    }
                    [left, mid, ..] => (&**left, &**mid, None),
                    _ => return,
                };
                // Prefer merging two sibling children if we can fit them into a single node.
                // But also try to rebalance if the smallest child is small (< 1/3), to amortize the cost of rebalancing.
                // Since we prefer merging, for rebalancing to apply the the largest child will be least 2/3 full,
                // which results in two at least half full nodes after rebalancing.
                match (left, mid, right) {
                    (left, mid, _) if left.keys.len() + mid.keys.len() <= NODE_SIZE => {
                        Self::merge_leaves(leaves, &mut self.keys, left_idx, false);
                    }
                    (_, mid, Some(right)) if mid.keys.len() + right.keys.len() <= NODE_SIZE => {
                        Self::merge_leaves(leaves, &mut self.keys, left_idx + 1, true);
                    }
                    (left, mid, _) if mid.keys.len().min(left.keys.len()) < THIRD => {
                        Self::rebalance_leaves(leaves, &mut self.keys, left_idx);
                    }
                    (_, mid, Some(right)) if mid.keys.len().min(right.keys.len()) < THIRD => {
                        Self::rebalance_leaves(leaves, &mut self.keys, left_idx + 1);
                    }
                    _ => (),
                }
            }
            Children::Branches { branches, .. } => {
                let (left, mid, right) = match &branches[left_idx..] {
                    [left, mid, right, ..] => (&**left, &**mid, Some(&**right)),
                    [left, mid, ..] => (&**left, &**mid, None),
                    _ => return,
                };
                match (left, mid, right) {
                    (left, mid, _) if left.keys.len() + mid.keys.len() < NODE_SIZE => {
                        Self::merge_branches(branches, &mut self.keys, left_idx, false);
                    }
                    (_, mid, Some(right)) if mid.keys.len() + right.keys.len() < NODE_SIZE => {
                        Self::merge_branches(branches, &mut self.keys, left_idx + 1, true);
                    }
                    (left, mid, _) if mid.keys.len().min(left.keys.len()) < THIRD => {
                        Self::rebalance_branches(branches, &mut self.keys, left_idx);
                    }
                    (_, mid, Some(right)) if mid.keys.len().min(right.keys.len()) < THIRD => {
                        Self::rebalance_branches(branches, &mut self.keys, left_idx + 1);
                    }
                    _ => (),
                }
            }
        }
    }

    /// Merges two children leaves of this branch.
    ///
    /// Assumes that the two children can fit in a single leaf, panicking if not.
    fn merge_leaves(
        children: &mut Chunk<SharedPointer<Leaf<K, V>, P>, NUM_CHILDREN>,
        keys: &mut Chunk<K, NODE_SIZE>,
        left_idx: usize,
        keep_left: bool,
    ) {
        let [left, right, ..] = &mut children[left_idx..] else {
            unreachable!()
        };
        if right.keys.is_empty() {
            keys.remove(left_idx);
            children.remove(left_idx + 1);
            debug_assert_eq!(keys.len() + 1, children.len());
            return;
        }
        if keep_left {
            let left = SharedPointer::make_mut(left);
            let (left, right) = (left, &**right);
            left.keys.extend(right.keys.iter().cloned());
        } else {
            let right = SharedPointer::make_mut(right);
            let (left, right) = (&**left, right);
            right.keys.insert_from(0, left.keys.iter().cloned());
        }
        keys.remove(left_idx);
        children.remove(left_idx + (keep_left as usize));
        debug_assert_eq!(keys.len() + 1, children.len());
    }

    /// Rebalances two adjacent leaves so that they have the same
    /// number of keys (or differ by at most 1).
    fn rebalance_leaves(
        children: &mut Chunk<SharedPointer<Leaf<K, V>, P>, NUM_CHILDREN>,
        keys: &mut Chunk<K, NODE_SIZE>,
        left_idx: usize,
    ) {
        let [left, right, ..] = &mut children[left_idx..] else {
            unreachable!()
        };
        let (left, right) = (
            SharedPointer::make_mut(left),
            SharedPointer::make_mut(right),
        );
        let num_to_move = left.keys.len().abs_diff(right.keys.len()) / 2;
        if num_to_move == 0 {
            return;
        }
        if left.keys.len() > right.keys.len() {
            right.keys.drain_from_back(&mut left.keys, num_to_move);
        } else {
            left.keys.drain_from_front(&mut right.keys, num_to_move);
        }
        keys[left_idx] = right.keys.first().unwrap().0.clone();
        debug_assert_ne!(left.keys.len(), 0);
        debug_assert_ne!(right.keys.len(), 0);
    }

    /// Rebalances two adjacent child branches so that they have the same number of keys
    /// (or differ by at most 1). The separator key is rotated between the two branches.
    /// to keep the invariants of the parent branch.
    fn rebalance_branches(
        children: &mut Chunk<SharedPointer<Branch<K, V, P>, P>, NUM_CHILDREN>,
        keys: &mut Chunk<K, NODE_SIZE>,
        left_idx: usize,
    ) {
        let [left, right, ..] = &mut children[left_idx..] else {
            unreachable!()
        };
        let (left, right) = (
            SharedPointer::make_mut(left),
            SharedPointer::make_mut(right),
        );
        let num_to_move = left.keys.len().abs_diff(right.keys.len()) / 2;
        if num_to_move == 0 {
            return;
        }
        let separator = &mut keys[left_idx];
        if left.keys.len() > right.keys.len() {
            right.keys.push_front(separator.clone());
            right.keys.drain_from_back(&mut left.keys, num_to_move - 1);
            *separator = left.keys.pop_back();
            right
                .children
                .drain_from_back(&mut left.children, num_to_move);
        } else {
            left.keys.push_back(separator.clone());
            left.keys.drain_from_front(&mut right.keys, num_to_move - 1);
            *separator = right.keys.pop_front();
            left.children
                .drain_from_front(&mut right.children, num_to_move);
        }
        debug_assert_ne!(left.keys.len(), 0);
        debug_assert_eq!(left.children.len(), left.keys.len() + 1);
        debug_assert_ne!(right.keys.len(), 0);
        debug_assert_eq!(right.children.len(), right.keys.len() + 1);
    }

    /// Merges two children of this branch.
    ///
    /// Assumes that the two children can fit in a single branch, panicking if not.
    fn merge_branches(
        children: &mut Chunk<SharedPointer<Branch<K, V, P>, P>, NUM_CHILDREN>,
        keys: &mut Chunk<K, NODE_SIZE>,
        left_idx: usize,
        keep_left: bool,
    ) {
        let [left, right, ..] = &mut children[left_idx..] else {
            unreachable!()
        };
        let separator = keys.remove(left_idx);
        if keep_left {
            let left = SharedPointer::make_mut(left);
            let (left, right) = (left, &**right);
            left.keys.push_back(separator);
            left.keys.extend(right.keys.iter().cloned());
            left.children.extend(&right.children);
        } else {
            let right = SharedPointer::make_mut(right);
            let (left, right) = (&**left, right);
            right.keys.push_front(separator);
            right.keys.insert_from(0, left.keys.iter().cloned());
            right.children.insert_front(&left.children);
        }
        children.remove(left_idx + (keep_left as usize));
        debug_assert_eq!(keys.len() + 1, children.len());
    }
}

impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Branch<K, V, P> {
    fn insert(&mut self, key: K, value: V) -> InsertAction<K, V, P> {
        let i = slice_ext::binary_search_by(&self.keys, |k| k.cmp(&key))
            .map(|x| x + 1)
            .unwrap_or_else(|x| x);
        let insert_action = match &mut self.children {
            Children::Leaves { leaves } => {
                SharedPointer::make_mut(&mut leaves[i]).insert(key, value)
            }
            Children::Branches { branches, .. } => {
                SharedPointer::make_mut(&mut branches[i]).insert(key, value)
            }
        };
        match insert_action {
            InsertAction::Split(separator, new_node) => {
                self.insert_child_split(i, separator, new_node)
            }
            action => action,
        }
    }

    fn last_level1_mut(&mut self) -> &mut Self {
        let mut branch = self;
        loop {
            if matches!(branch.children, Children::Leaves { .. }) {
                return branch;
            }
            let Children::Branches { branches, .. } = &mut branch.children else {
                unreachable!()
            };
            branch = SharedPointer::make_mut(branches.last_mut().unwrap());
        }
    }

    fn append_right_level1(&mut self, mut sep: K, mut right: Self) -> InsertAction<K, V, P> {
        let action = match &mut self.children {
            Children::Leaves { .. } => {
                debug_assert!(right.keys.len() < THIRD);
                sep = self.rebalance_with_right(sep, &mut right);
                return InsertAction::Split(sep, Node::Branch(SharedPointer::new(right)));
            }
            Children::Branches { branches, level } if level.get() == 2 => {
                if right.keys.len() < THIRD {
                    sep = SharedPointer::make_mut(branches.last_mut().unwrap())
                        .rebalance_with_right(sep, &mut right);
                }
                InsertAction::Split(sep, Node::Branch(SharedPointer::new(right)))
            }
            Children::Branches { branches, .. } => {
                SharedPointer::make_mut(branches.last_mut().unwrap())
                    .append_right_level1(sep, right)
            }
        };
        match action {
            InsertAction::Split(s, node) => self.insert_child_split(self.keys.len(), s, node),
            action => action,
        }
    }

    fn insert_child_split(
        &mut self,
        i: usize,
        separator: K,
        new_node: Node<K, V, P>,
    ) -> InsertAction<K, V, P> {
        if self.keys.len() >= NODE_SIZE {
            self.split_branch_insert(i, separator, new_node)
        } else {
            self.keys.insert(i, separator);
            self.children.insert(i + 1, new_node);
            InsertAction::Inserted
        }
    }
}
impl<K: Ord + Clone, V: Clone> Leaf<K, V> {
    fn insert<P: SharedPointerKind>(&mut self, key: K, value: V) -> InsertAction<K, V, P> {
        match slice_ext::binary_search_by(&self.keys, |(k, _)| k.cmp(&key)) {
            Ok(i) => {
                let (k, v) = mem::replace(&mut self.keys[i], (key, value));
                InsertAction::Replaced(k, v)
            }
            Err(i) if self.keys.len() >= NODE_SIZE => self.split_leaf_insert(i, key, value),
            Err(i) => {
                self.keys.insert(i, (key, value));
                InsertAction::Inserted
            }
        }
    }
}
impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Node<K, V, P> {
    pub(crate) fn insert(&mut self, key: K, value: V) -> InsertAction<K, V, P> {
        match self {
            Node::Branch(branch) => SharedPointer::make_mut(branch).insert(key, value),
            Node::Leaf(leaf) => SharedPointer::make_mut(leaf).insert(key, value),
        }
    }

    pub(crate) fn extend_sorted_tail(
        &mut self,
        mut first: (K, V),
        entries: &mut impl Iterator<Item = (K, V)>,
        size: &mut usize,
    ) -> Option<(K, V)> {
        let (leaf, branch_room) = match &*self {
            Node::Branch(branch) => {
                let last = branch.last_level1();
                let Children::Leaves { leaves } = &last.children else {
                    unreachable!()
                };
                (&**leaves.last().unwrap(), NODE_SIZE - last.keys.len())
            }
            Node::Leaf(leaf) => (&**leaf, NODE_SIZE),
        };
        if leaf.keys.last().is_some_and(|last| last.0 >= first.0) {
            return Some(first);
        }
        let room = NODE_SIZE - leaf.keys.len();
        if room > 0 {
            let mut keys = Chunk::unit(first);
            let next = Leaf::fill_sorted_chunk(&mut keys, entries, room);
            let count = keys.len();
            match self {
                Node::Branch(branch) => {
                    let Children::Leaves { leaves } =
                        &mut SharedPointer::make_mut(branch).last_level1_mut().children
                    else {
                        unreachable!()
                    };
                    SharedPointer::make_mut(leaves.last_mut().unwrap())
                        .keys
                        .extend(keys);
                }
                Node::Leaf(leaf) => SharedPointer::make_mut(leaf).keys.extend(keys),
            }
            *size += count;
            let Some((entry, true)) = next else {
                return next.map(|(entry, _)| entry);
            };
            first = entry;
        }
        if branch_room > 0 {
            let next = match self {
                Node::Branch(branch) => SharedPointer::make_mut(branch)
                    .last_level1_mut()
                    .fill_leaves(first, entries, size),
                Node::Leaf(leaf) => {
                    let mut branch = Branch::unit(Node::Leaf(leaf.clone()));
                    let mut added = 0;
                    let next = branch.fill_leaves(first, entries, &mut added);
                    *self = Node::Branch(SharedPointer::new(branch));
                    *size += added;
                    next
                }
            };
            let Some((entry, true)) = next else {
                return next.map(|(entry, _)| entry);
            };
            first = entry;
        }
        loop {
            let (branch, count, next) = Branch::from_sorted_leaves(first, entries);
            let sep = branch.min().unwrap().0.clone();
            let Node::Branch(root) = self else {
                unreachable!()
            };
            if matches!(root.children, Children::Leaves { .. }) && branch.keys.len() >= THIRD {
                self.grow_root(sep, Node::Branch(SharedPointer::new(branch)));
            } else {
                let action = SharedPointer::make_mut(root).append_right_level1(sep, branch);
                if let InsertAction::Split(separator, right) = action {
                    self.grow_root(separator, right);
                }
            }
            *size += count;
            let Some((entry, true)) = next else {
                return next.map(|(entry, _)| entry);
            };
            first = entry;
        }
    }
}
impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Branch<K, V, P> {
    #[cold]
    fn split_branch_insert(
        &mut self,
        i: usize,
        new_key: K,
        new_node: Node<K, V, P>,
    ) -> InsertAction<K, V, P> {
        let split_idx = MEDIAN + (i > MEDIAN) as usize;
        let mut right_keys = self.keys.split_off(split_idx);
        let split_idx = MEDIAN + (i >= MEDIAN) as usize;
        let mut right_children = self.children.split_off(split_idx);
        let separator = if i == MEDIAN {
            right_children.insert(0, new_node.clone());
            new_key
        } else {
            if i < MEDIAN {
                self.keys.insert(i, new_key);
                self.children.insert(i + 1, new_node);
            } else {
                right_keys.insert(i - (MEDIAN + 1), new_key);
                right_children.insert(i - (MEDIAN + 1) + 1, new_node);
            }
            self.keys.pop_back()
        };
        debug_assert_eq!(self.keys.len(), right_keys.len());
        debug_assert_eq!(self.keys.len() + 1, self.children.len());
        debug_assert_eq!(right_keys.len() + 1, right_children.len());
        InsertAction::Split(
            separator,
            Node::Branch(SharedPointer::new(Branch {
                keys: right_keys,
                children: right_children,
            })),
        )
    }
}

impl<K: Ord + Clone, V: Clone> Leaf<K, V> {
    #[inline]
    fn split_leaf_insert<P: SharedPointerKind>(
        &mut self,
        i: usize,
        key: K,
        value: V,
    ) -> InsertAction<K, V, P> {
        let separator = if i == MEDIAN {
            key.clone()
        } else {
            self.keys[MEDIAN].0.clone()
        };
        let mut right_keys = self.keys.split_off(MEDIAN);
        if i < MEDIAN {
            self.keys.insert(i, (key, value));
        } else {
            right_keys.insert(i - MEDIAN, (key, value));
        }
        InsertAction::Split(
            separator,
            Node::Leaf(SharedPointer::new(Leaf { keys: right_keys })),
        )
    }
}

impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Branch<K, V, P> {
    pub(crate) fn lookup_mut<Q>(&mut self, key: &Q) -> Option<(&K, &mut V)>
    where
        Q: Comparable<K> + ?Sized,
    {
        let i = slice_ext::binary_search_by(&self.keys, |k| key.compare(k).reverse())
            .map(|x| x + 1)
            .unwrap_or_else(|x| x);
        match &mut self.children {
            Children::Leaves { leaves } => SharedPointer::make_mut(&mut leaves[i]).lookup_mut(key),
            Children::Branches { branches, .. } => {
                SharedPointer::make_mut(&mut branches[i]).lookup_mut(key)
            }
        }
    }
}

impl<K: Ord + Clone, V: Clone> Leaf<K, V> {
    pub(crate) fn lookup_mut<Q>(&mut self, key: &Q) -> Option<(&K, &mut V)>
    where
        Q: Comparable<K> + ?Sized,
    {
        let keys = &mut self.keys;
        let i = slice_ext::binary_search_by(keys, |(k, _)| key.compare(k).reverse()).ok()?;
        keys.get_mut(i).map(|(k, v)| (&*k, v))
    }
}

impl<K: Ord + Clone, V: Clone, P: SharedPointerKind> Node<K, V, P> {
    pub(crate) fn lookup_mut<Q>(&mut self, key: &Q) -> Option<(&K, &mut V)>
    where
        Q: Comparable<K> + ?Sized,
    {
        match self {
            Node::Branch(branch) => SharedPointer::make_mut(branch).lookup_mut(key),
            Node::Leaf(leaf) => SharedPointer::make_mut(leaf).lookup_mut(key),
        }
    }

    pub(crate) fn grow_root(&mut self, separator: K, right: Self) {
        let mut children = Children::unit(mem::take(self));
        children.push_back(right);
        *self = Node::Branch(SharedPointer::new(Branch {
            keys: Chunk::unit(separator),
            children,
        }));
    }
}

impl<K: Ord, V, P: SharedPointerKind> Branch<K, V, P> {
    fn min(&self) -> Option<&(K, V)> {
        let mut node = self;
        loop {
            match &node.children {
                Children::Leaves { leaves } => return leaves.first()?.min(),
                Children::Branches { branches, .. } => node = branches.first()?,
            }
        }
    }
    fn max(&self) -> Option<&(K, V)> {
        let Children::Leaves { leaves } = &self.last_level1().children else {
            unreachable!()
        };
        leaves.last()?.max()
    }

    fn last_level1(&self) -> &Self {
        let mut node = self;
        while let Children::Branches { branches, .. } = &node.children {
            node = branches.last().unwrap();
        }
        node
    }

    fn rebalance_with_right(&mut self, sep: K, right: &mut Self) -> K {
        debug_assert_eq!(self.keys.len(), NODE_SIZE);
        let num = (self.keys.len() - right.keys.len()) / 2;
        right.keys.push_front(sep);
        right.keys.drain_from_back(&mut self.keys, num - 1);
        let new_sep = self.keys.pop_back();
        right.children.drain_from_back(&mut self.children, num);
        new_sep
    }

    fn fill_leaves(
        &mut self,
        mut first: (K, V),
        entries: &mut impl Iterator<Item = (K, V)>,
        size: &mut usize,
    ) -> Option<((K, V), bool)>
    where
        K: Clone,
    {
        let Children::Leaves { leaves } = &mut self.children else {
            unreachable!()
        };
        while self.keys.len() < NODE_SIZE {
            let mut keys = Chunk::unit(first);
            let next = Leaf::fill_sorted_chunk(&mut keys, entries, NODE_SIZE);
            let count = keys.len();
            let sep = keys.first().unwrap().0.clone();
            self.keys.push_back(sep);
            leaves.push_back(SharedPointer::new(Leaf { keys }));
            *size += count;
            let Some((entry, true)) = next else {
                return next;
            };
            first = entry;
        }
        Some((first, true))
    }

    fn from_sorted_leaves(
        first: (K, V),
        entries: &mut impl Iterator<Item = (K, V)>,
    ) -> (Self, usize, Option<((K, V), bool)>)
    where
        K: Clone,
    {
        let mut keys = Chunk::unit(first);
        let next = Leaf::fill_sorted_chunk(&mut keys, entries, NODE_SIZE);
        let mut size = keys.len();
        let mut branch = Branch::unit(Node::Leaf(SharedPointer::new(Leaf { keys })));
        let next = match next {
            Some((entry, true)) => branch.fill_leaves(entry, entries, &mut size),
            other => other,
        };
        (branch, size, next)
    }
    pub(crate) fn lookup<Q>(&self, key: &Q) -> Option<&(K, V)>
    where
        Q: Comparable<K> + ?Sized,
    {
        let mut node = self;
        loop {
            let i = slice_ext::binary_search_by(&node.keys, |k| key.compare(k).reverse())
                .map(|x| x + 1)
                .unwrap_or_else(|x| x);
            match &node.children {
                Children::Leaves { leaves } => return leaves[i].lookup(key),
                Children::Branches { branches, .. } => node = &branches[i],
            }
        }
    }
}

impl<K: Ord, V> Leaf<K, V> {
    #[inline]
    fn fill_sorted_chunk(
        keys: &mut Chunk<(K, V), NODE_SIZE>,
        entries: &mut impl Iterator<Item = (K, V)>,
        limit: usize,
    ) -> Option<((K, V), bool)> {
        for _ in 1..limit {
            let entry = entries.next()?;
            if keys.last().unwrap().0 >= entry.0 {
                return Some((entry, false));
            }
            keys.push_back(entry);
        }
        entries.next().map(|entry| {
            let ascending = keys.last().unwrap().0 < entry.0;
            (entry, ascending)
        })
    }

    fn min(&self) -> Option<&(K, V)> {
        self.keys.first()
    }
    fn max(&self) -> Option<&(K, V)> {
        self.keys.last()
    }
    fn lookup<Q>(&self, key: &Q) -> Option<&(K, V)>
    where
        Q: Comparable<K> + ?Sized,
    {
        let keys = &self.keys;
        let i = slice_ext::binary_search_by(keys, |(k, _)| key.compare(k).reverse()).ok()?;
        keys.get(i)
    }
}

impl<K: Ord, V, P: SharedPointerKind> Node<K, V, P> {
    pub(crate) fn from_sorted_prefix(
        first: (K, V),
        entries: &mut impl Iterator<Item = (K, V)>,
    ) -> (Self, usize, Option<(K, V)>)
    where
        K: Clone,
    {
        let mut keys = Chunk::unit(first);
        let next = Leaf::fill_sorted_chunk(&mut keys, entries, NODE_SIZE);
        let mut size = keys.len();
        let first_leaf = SharedPointer::new(Leaf { keys });
        let Some((first, true)) = next else {
            return (Node::Leaf(first_leaf), size, next.map(|(entry, _)| entry));
        };
        let mut first_branch = Branch::unit(Node::Leaf(first_leaf));
        let next = first_branch.fill_leaves(first, entries, &mut size);
        let Some((mut first, true)) = next else {
            return (
                Node::Branch(SharedPointer::new(first_branch)),
                size,
                next.map(|(entry, _)| entry),
            );
        };
        let mut nodes = vec![Node::Branch(SharedPointer::new(first_branch))];
        let rejected = loop {
            let (mut branch, count, next) = Branch::from_sorted_leaves(first, entries);
            size += count;
            if branch.keys.len() < THIRD {
                let sep = branch.min().unwrap().0.clone();
                let Node::Branch(prev) = nodes.last_mut().unwrap() else {
                    unreachable!()
                };
                SharedPointer::get_mut(prev)
                    .unwrap()
                    .rebalance_with_right(sep, &mut branch);
            }
            nodes.push(Node::Branch(SharedPointer::new(branch)));
            let Some((entry, true)) = next else {
                break next.map(|(entry, _)| entry);
            };
            first = entry;
        };
        (Self::pack_nodes(nodes), size, rejected)
    }

    // Keep level packing shared across input iterator types.
    #[inline(never)]
    fn pack_nodes(mut nodes: Vec<Self>) -> Self
    where
        K: Clone,
    {
        while nodes.len() > 1 {
            let mut level = nodes.into_iter();
            nodes = Vec::with_capacity(level.len().div_ceil(NUM_CHILDREN));
            while let Some(first) = level.next() {
                // Reserve enough children for a final non-root branch.
                let available = level.len() + 1;
                let count = if available > NUM_CHILDREN {
                    NUM_CHILDREN.min(available - MEDIAN)
                } else {
                    available
                };
                let mut children = Children::unit(first);
                let mut keys = Chunk::new();
                for child in level.by_ref().take(count - 1) {
                    keys.push_back(child.min().unwrap().0.clone());
                    children.push_back(child);
                }
                nodes.push(Node::Branch(SharedPointer::new(Branch { keys, children })));
            }
        }
        nodes.pop().unwrap()
    }

    pub(crate) fn min(&self) -> Option<&(K, V)> {
        match self {
            Node::Branch(branch) => branch.min(),
            Node::Leaf(leaf) => leaf.min(),
        }
    }

    pub(crate) fn max(&self) -> Option<&(K, V)> {
        match self {
            Node::Branch(branch) => branch.max(),
            Node::Leaf(leaf) => leaf.max(),
        }
    }

    pub(crate) fn lookup<Q>(&self, key: &Q) -> Option<&(K, V)>
    where
        Q: Comparable<K> + ?Sized,
    {
        match self {
            Node::Branch(branch) => branch.lookup(key),
            Node::Leaf(leaf) => leaf.lookup(key),
        }
    }
}

impl<K: Clone, V: Clone> Clone for Leaf<K, V> {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
        }
    }
}

impl<K: Clone, V: Clone, P: SharedPointerKind> Clone for Branch<K, V, P> {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            children: self.children.clone(),
        }
    }
}

impl<K: Clone, V: Clone, P: SharedPointerKind> Clone for Children<K, V, P> {
    fn clone(&self) -> Self {
        match self {
            Children::Leaves { leaves } => Children::Leaves {
                leaves: leaves.clone(),
            },
            Children::Branches { branches, level } => Children::Branches {
                branches: branches.clone(),
                level: *level,
            },
        }
    }
}

impl<K, V, P: SharedPointerKind> Clone for Node<K, V, P> {
    fn clone(&self) -> Self {
        match self {
            Node::Branch(branch) => Node::Branch(branch.clone()),
            Node::Leaf(leaf) => Node::Leaf(leaf.clone()),
        }
    }
}

pub(crate) enum InsertAction<K, V, P: SharedPointerKind> {
    Inserted,
    Replaced(K, V),
    Split(K, Node<K, V, P>),
}

impl<K, V, P: SharedPointerKind> Default for Node<K, V, P> {
    fn default() -> Self {
        Node::Leaf(SharedPointer::new(Leaf { keys: Chunk::new() }))
    }
}

#[derive(Debug)]
pub(crate) struct ConsumingIter<K, V, P: SharedPointerKind> {
    /// The leaves of the tree, in order, note that this will remain the shared ptr
    /// as it will allows us to have a smaller VecDeque allocation and avoid eagerly
    /// cloning the leaves, which defeats the purpose of this iterator.
    /// Leaves present in the VecDeque are guaranteed to be non-empty.
    leaves: VecDeque<SharedPointer<Leaf<K, V>, P>>,
    remaining: usize,
}

impl<K, V, P: SharedPointerKind> Clone for ConsumingIter<K, V, P> {
    fn clone(&self) -> Self {
        Self {
            leaves: self.leaves.clone(),
            remaining: self.remaining,
        }
    }
}

impl<K, V, P: SharedPointerKind> ConsumingIter<K, V, P> {
    pub(crate) fn new(node: Option<Node<K, V, P>>, size: usize) -> Self {
        fn push<K, V, P: SharedPointerKind>(
            out: &mut VecDeque<SharedPointer<Leaf<K, V>, P>>,
            node: SharedPointer<Branch<K, V, P>, P>,
        ) {
            match &node.children {
                Children::Leaves { leaves } => {
                    out.extend(leaves.iter().filter(|leaf| !leaf.keys.is_empty()).cloned())
                }
                Children::Branches { branches, .. } => {
                    for child in branches.iter() {
                        push(out, child.clone());
                    }
                }
            }
        }
        // preallocate the VecDeque assuming each leaf is half full
        let mut leaves = VecDeque::with_capacity(size.div_ceil(NODE_SIZE / 2));
        match node {
            Some(Node::Branch(b)) => push(&mut leaves, b),
            Some(Node::Leaf(l)) => {
                if !l.keys.is_empty() {
                    leaves.push_back(l)
                }
            }
            None => (),
        }
        Self {
            leaves,
            remaining: size,
        }
    }
}

impl<K: Clone, V: Clone, P: SharedPointerKind> Iterator for ConsumingIter<K, V, P> {
    type Item = (K, V);

    fn next(&mut self) -> Option<Self::Item> {
        let node = self.leaves.front_mut()?;
        let leaf = SharedPointer::make_mut(node);
        self.remaining -= 1;
        let item = leaf.keys.pop_front();
        if leaf.keys.is_empty() {
            self.leaves.pop_front();
        }
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K: Clone, V: Clone, P: SharedPointerKind> DoubleEndedIterator for ConsumingIter<K, V, P> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let node = self.leaves.back_mut()?;
        let leaf = SharedPointer::make_mut(node);
        self.remaining -= 1;
        let item = leaf.keys.pop_back();
        if leaf.keys.is_empty() {
            self.leaves.pop_back();
        }
        Some(item)
    }
}

#[derive(Debug)]
pub(crate) struct Iter<'a, K, V, P: SharedPointerKind> {
    /// The forward and backward cursors
    /// The cursors are lazily initialized if their corresponding bound is unbounded
    fwd: Cursor<'a, K, V, P>,
    bwd: Cursor<'a, K, V, P>,
    fwd_yielded: bool,
    bwd_yielded: bool,
    exhausted: bool,
    exact: bool,
    remaining: usize,
    root: Option<&'a Node<K, V, P>>,
}

impl<'a, K, V, P: SharedPointerKind> Iter<'a, K, V, P> {
    pub(crate) fn new<R, Q>(root: Option<&'a Node<K, V, P>>, len: usize, range: R) -> Self
    where
        R: RangeBounds<Q>,
        Q: Comparable<K> + ?Sized,
    {
        let mut fwd = Cursor::empty();
        let mut bwd = Cursor::empty();
        let mut exhausted = match range.start_bound() {
            Bound::Included(key) | Bound::Excluded(key) => {
                fwd.init(root);
                if fwd.seek_to_key(key, false) && matches!(range.start_bound(), Bound::Excluded(_))
                {
                    fwd.next().is_none()
                } else {
                    fwd.is_empty()
                }
            }
            Bound::Unbounded => false,
        };

        exhausted = match (exhausted, range.end_bound()) {
            (false, Bound::Included(key) | Bound::Excluded(key)) => {
                bwd.init(root);
                if bwd.seek_to_key(key, true) && matches!(range.end_bound(), Bound::Excluded(_)) {
                    bwd.prev().is_none()
                } else {
                    bwd.is_empty()
                }
            }
            (exhausted, _) => exhausted,
        };

        // Check if forward is > backward cursor to determine if we are exhausted
        // Due to the usage of zip this is correct even if the cursors are already or not initialized yet
        fn cursors_exhausted<K, V, P: SharedPointerKind>(
            fwd: &Cursor<'_, K, V, P>,
            bwd: &Cursor<'_, K, V, P>,
        ) -> bool {
            for (&(fi, f), &(bi, b)) in fwd.stack.iter().zip(bwd.stack.iter()) {
                if !std::ptr::eq(f, b) {
                    return false;
                }
                if fi > bi {
                    return true;
                }
            }
            if let (Some((fi, f)), Some((bi, b))) = (fwd.leaf, bwd.leaf) {
                if !std::ptr::eq(f, b) {
                    return false;
                }
                if fi > bi {
                    return true;
                }
            }
            false
        }
        exhausted = exhausted || cursors_exhausted(&fwd, &bwd);

        let exact = matches!(range.start_bound(), Bound::Unbounded)
            && matches!(range.end_bound(), Bound::Unbounded);

        Self {
            fwd,
            bwd,
            remaining: len,
            exact,
            exhausted,
            fwd_yielded: false,
            bwd_yielded: false,
            root,
        }
    }

    /// Updates the exhausted state of the iterator.
    /// Returns true if the iterator is immaterially exhausted, which implies ignoring the
    /// current next candidate, if any.
    #[inline]
    fn update_exhausted(&mut self, has_next: bool, other_side_yielded: bool) -> bool {
        debug_assert!(!self.exhausted);
        if !has_next {
            self.exhausted = true;
            return true;
        }
        // Check if the cursors are exhausted by checking their leaves
        // This is valid even if the cursors are empty due to not being initialized yet.
        // If they were empty because exhaustion we would not be in this function.
        if let (Some((fi, f)), Some((bi, b))) = (self.fwd.leaf, self.bwd.leaf) {
            if std::ptr::eq(f, b) && fi >= bi {
                self.exhausted = true;
                return fi == bi && other_side_yielded;
            }
        }
        false
    }

    #[cold]
    fn peek_initial(&mut self, fwd: bool) -> Option<&'a (K, V)> {
        debug_assert!(!self.exhausted);
        let cursor = if fwd {
            self.fwd_yielded = true;
            &mut self.fwd
        } else {
            self.bwd_yielded = true;
            &mut self.bwd
        };
        // If the cursor is empty we need to initialize it and seek to the first/last element.
        // If they were empty because exhaustion we would not be in this function.
        if cursor.is_empty() {
            cursor.init(self.root);
            if fwd {
                cursor.seek_to_first();
            } else {
                cursor.seek_to_last();
            }
        }
        cursor.peek()
    }
}

impl<'a, K, V, P: SharedPointerKind> Iterator for Iter<'a, K, V, P> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }
        let next = if self.fwd_yielded {
            self.fwd.next()
        } else {
            self.peek_initial(true)
        }
        .map(|(k, v)| (k, v));
        if self.update_exhausted(next.is_some(), self.bwd_yielded) {
            return None;
        }
        self.remaining -= 1;
        next
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.exhausted {
            return (0, Some(0));
        }
        let lb = if self.exact { self.remaining } else { 0 };
        (lb, Some(self.remaining))
    }
}

impl<'a, K, V, P: SharedPointerKind> DoubleEndedIterator for Iter<'a, K, V, P> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }
        let next = if self.bwd_yielded {
            self.bwd.prev()
        } else {
            self.peek_initial(false)
        }
        .map(|(k, v)| (k, v));
        if self.update_exhausted(next.is_some(), self.fwd_yielded) {
            return None;
        }
        self.remaining -= 1;
        next
    }
}

impl<'a, K, V, P: SharedPointerKind> Clone for Iter<'a, K, V, P> {
    fn clone(&self) -> Self {
        Self {
            fwd: self.fwd.clone(),
            bwd: self.bwd.clone(),
            exact: self.exact,
            fwd_yielded: self.fwd_yielded,
            bwd_yielded: self.bwd_yielded,
            exhausted: self.exhausted,
            remaining: self.remaining,
            root: self.root,
        }
    }
}

#[derive(Debug)]
pub(crate) struct Cursor<'a, K, V, P: SharedPointerKind> {
    // a sequence of nodes starting at the root
    stack: Vec<(usize, &'a Branch<K, V, P>)>,
    leaf: Option<(usize, &'a Leaf<K, V>)>,
}

impl<'a, K, V, P: SharedPointerKind> Clone for Cursor<'a, K, V, P> {
    fn clone(&self) -> Self {
        Self {
            stack: self.stack.clone(),
            leaf: self.leaf,
        }
    }
}

impl<'a, K, V, P: SharedPointerKind> Cursor<'a, K, V, P> {
    /// Creates a new empty cursor.
    /// The variety of methods is to allow for a more efficient initialization
    /// in all cases.
    pub(crate) fn empty() -> Self {
        Self {
            stack: Vec::new(),
            leaf: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.stack.is_empty() && self.leaf.is_none()
    }

    pub(crate) fn init(&mut self, node: Option<&'a Node<K, V, P>>) {
        if let Some(node) = node {
            self.stack.reserve_exact(node.level());
            match node {
                Node::Branch(branch) => self.stack.push((0, branch)),
                Node::Leaf(leaf) => {
                    debug_assert!(self.leaf.is_none());
                    self.leaf = Some((0, leaf))
                }
            }
        }
    }

    // pushes the `ix`th child of `branch` onto the stack, whether it's a leaf
    // or a branch
    fn push_child(&mut self, branch: &'a Branch<K, V, P>, ix: usize) {
        debug_assert!(
            self.leaf.is_none(),
            "it doesn't make sense to push when we're already at a leaf"
        );
        match &branch.children {
            Children::Leaves { leaves } => self.leaf = Some((0, &leaves[ix])),
            Children::Branches { branches, .. } => self.stack.push((0, &branches[ix])),
        }
    }

    pub(crate) fn seek_to_first(&mut self) -> Option<&'a (K, V)> {
        loop {
            if let Some((i, leaf)) = &self.leaf {
                debug_assert_eq!(i, &0);
                return leaf.keys.first();
            }
            let (i, branch) = self.stack.last()?;
            debug_assert_eq!(i, &0);
            self.push_child(branch, 0);
        }
    }

    fn seek_to_last(&mut self) -> Option<&'a (K, V)> {
        loop {
            if let Some((i, leaf)) = &mut self.leaf {
                debug_assert_eq!(i, &0);
                *i = leaf.keys.len().saturating_sub(1);
                return leaf.keys.last();
            }
            let (i, branch) = self.stack.last_mut()?;
            debug_assert_eq!(i, &0);
            *i = branch.children.len() - 1;
            let (i, branch) = (*i, *branch);
            self.push_child(branch, i);
        }
    }

    fn seek_to_key<Q>(&mut self, key: &Q, for_prev: bool) -> bool
    where
        Q: Comparable<K> + ?Sized,
    {
        loop {
            if let Some((i, leaf)) = &mut self.leaf {
                let search =
                    slice_ext::binary_search_by(&leaf.keys, |(k, _)| key.compare(k).reverse());
                *i = search.unwrap_or_else(|x| x);
                if for_prev {
                    if search.is_err() {
                        self.prev();
                    }
                } else if search == Err(leaf.keys.len()) {
                    self.next();
                }
                return search.is_ok();
            }
            let Some((i, branch)) = self.stack.last_mut() else {
                return false;
            };
            *i = slice_ext::binary_search_by(&branch.keys, |k| key.compare(k).reverse())
                .map(|x| x + 1)
                .unwrap_or_else(|x| x);
            let (i, branch) = (*i, *branch);
            self.push_child(branch, i);
        }
    }

    pub(crate) fn init_diff<'b>(
        &mut self,
        other: &mut Cursor<'b, K, V, P>,
        left: Option<&'a Node<K, V, P>>,
        right: Option<&'b Node<K, V, P>>,
    ) {
        self.init(left);
        other.init(right);
        if let (Some(&l), Some(&r)) = (self.stack.last(), other.stack.last()) {
            self.descend_to_unshared_leaves(other, Some(l), Some(r));
        } else {
            self.seek_to_first();
            other.seek_to_first();
        }
    }

    /// Skips a shared leaf (and any shared subtrees after it) when both cursors
    /// sit at the same leaf position.
    #[inline]
    pub(crate) fn skip_if_shared_leaf<'b>(&mut self, other: &mut Cursor<'b, K, V, P>) -> bool {
        if let (Some((i, a)), Some((j, b))) = (self.leaf, other.leaf) {
            if std::ptr::eq(a, b) && i == j {
                self.skip_shared_leaf(other);
                return true;
            }
        }
        false
    }

    /// Steps past the current equal-key pair, then skips shared subtrees.
    #[inline]
    pub(crate) fn advance_skipping_shared<'b>(&mut self, other: &mut Cursor<'b, K, V, P>) {
        match (self.advance_leaf(), other.advance_leaf()) {
            (Some(_), Some(_)) => (),
            (None, Some(_)) => {
                self.next_leaf();
            }
            (Some(_), None) => {
                other.next_leaf();
            }
            (None, None) => {
                let (left, right) = (self.advance_child(1), other.advance_child(1));
                self.descend_to_unshared_leaves(other, left, right);
            }
        }
    }

    #[cold]
    fn skip_shared_leaf<'b>(&mut self, other: &mut Cursor<'b, K, V, P>) {
        self.leaf = None;
        other.leaf = None;
        let shared = self
            .stack
            .iter()
            .rev()
            .zip(other.stack.iter().rev())
            .take_while(|((i, a), (j, b))| i == j && std::ptr::eq(*a, *b))
            .count();
        self.stack.truncate(self.stack.len() - shared);
        other.stack.truncate(other.stack.len() - shared);
        let (left, right) = (self.advance_child(1), other.advance_child(1));
        self.descend_to_unshared_leaves(other, left, right);
    }

    fn descend_to_unshared_leaves<'b>(
        &mut self,
        other: &mut Cursor<'b, K, V, P>,
        mut left: Option<(usize, &'a Branch<K, V, P>)>,
        mut right: Option<(usize, &'b Branch<K, V, P>)>,
    ) {
        // Each pending child is wholly unvisited, so matching pointers let both cursors skip it.
        while let (Some((i, a)), Some((j, b))) = (left, right) {
            let skip = match (&a.children, &b.children) {
                (
                    Children::Branches {
                        branches: ab,
                        level: la,
                    },
                    Children::Branches {
                        branches: bb,
                        level: lb,
                    },
                ) if la == lb => {
                    if !SharedPointer::ptr_eq(&ab[i], &bb[j]) {
                        let (ca, cb) = (&*ab[i], &*bb[j]);
                        self.stack.push((0, ca));
                        other.stack.push((0, cb));
                        left = Some((0, ca));
                        right = Some((0, cb));
                        continue;
                    }
                    1 + shared_prefix(&ab[i + 1..], &bb[j + 1..])
                }
                (Children::Branches { branches: ab, .. }, _) if a.level() > b.level() => {
                    let ca = &*ab[i];
                    self.stack.push((0, ca));
                    left = Some((0, ca));
                    continue;
                }
                (_, Children::Branches { branches: bb, .. }) if b.level() > a.level() => {
                    let cb = &*bb[j];
                    other.stack.push((0, cb));
                    right = Some((0, cb));
                    continue;
                }
                (Children::Leaves { leaves: al }, Children::Leaves { leaves: bl }) => {
                    if !SharedPointer::ptr_eq(&al[i], &bl[j]) {
                        self.leaf = Some((0, &al[i]));
                        other.leaf = Some((0, &bl[j]));
                        return;
                    }
                    1 + shared_prefix(&al[i + 1..], &bl[j + 1..])
                }
                _ => unreachable!(),
            };
            left = self.advance_child(skip);
            right = other.advance_child(skip);
        }
        self.descend_child(left);
        other.descend_child(right);
    }

    #[inline]
    fn advance_leaf(&mut self) -> Option<&'a (K, V)> {
        if let Some((i, leaf)) = &mut self.leaf {
            if *i + 1 < leaf.keys.len() {
                *i += 1;
                return leaf.keys.get(*i);
            }
            self.leaf = None;
        }
        None
    }

    fn advance_child(&mut self, mut step: usize) -> Option<(usize, &'a Branch<K, V, P>)> {
        while let Some((i, branch)) = self.stack.last_mut() {
            if *i + step < branch.children.len() {
                *i += step;
                return Some((*i, *branch));
            }
            self.stack.pop();
            step = 1;
        }
        None
    }

    fn descend_child(&mut self, next: Option<(usize, &'a Branch<K, V, P>)>) -> Option<&'a (K, V)> {
        let (i, branch) = next?;
        self.push_child(branch, i);
        self.seek_to_first()
    }

    #[inline(never)]
    fn next_leaf(&mut self) -> Option<&'a (K, V)> {
        let next = self.advance_child(1);
        self.descend_child(next)
    }

    #[inline]
    pub(crate) fn next(&mut self) -> Option<&'a (K, V)> {
        self.advance_leaf().or_else(|| self.next_leaf())
    }

    fn prev(&mut self) -> Option<&'a (K, V)> {
        loop {
            if let Some((i, leaf)) = &mut self.leaf {
                if *i > 0 {
                    *i -= 1;
                    return leaf.keys.get(*i);
                }
                self.leaf = None;
            }
            let Some((i, branch)) = self.stack.last_mut() else {
                break;
            };
            if *i > 0 {
                *i -= 1;
                let (i, branch) = (*i, *branch);
                self.push_child(branch, i);
                break;
            }
            self.stack.pop();
        }
        self.seek_to_last()
    }

    pub(crate) fn peek(&self) -> Option<&'a (K, V)> {
        if let Some((i, leaf)) = &self.leaf {
            leaf.keys.get(*i)
        } else {
            None
        }
    }
}

fn shared_prefix<T, P: SharedPointerKind>(
    a: &[SharedPointer<T, P>],
    b: &[SharedPointer<T, P>],
) -> usize {
    a.iter()
        .zip(b.iter())
        .take_while(|(x, y)| SharedPointer::ptr_eq(x, y))
        .count()
}

mod slice_ext {
    #[inline]
    #[allow(unsafe_code)]
    pub(super) fn binary_search_by<T, F>(slice: &[T], mut f: F) -> Result<usize, usize>
    where
        F: FnMut(&T) -> std::cmp::Ordering,
    {
        // Optimization: defer to std-lib if we think we're comparing integers, in which case
        // the stdlib implementation optimizes better using a fully branchless approach.
        // This branch is fully resolved at compile-time and will not incur any space or runtime overhead.
        // There is a mild assumption that the std-lib implementation will remain optimized for primitive types.
        if !std::mem::needs_drop::<T>() && std::mem::size_of::<T>() <= 16 {
            return slice.binary_search_by(f);
        }

        // This binary search implementation will always perform the minimum number of
        // comparisons and also allows for early return from the search loop when the comparison
        // function returns `Equal`, which is best when the comparison function isn't trivial
        // (e.g. `memcmp` vs. integer comparison).

        use std::cmp::Ordering::*;
        let mut low = 0;
        let mut high = slice.len();
        // Compared to the stdlib this implementation perform early return when the comparison
        // function returns Equal and will perform the optimal number of comparisons.
        // This is a tradeoff when the comparisons aren't cheap, as is the case
        // when the comparison is a memcmp of the field name and CRDT type.
        while low < high {
            // the midpoint is biased (truncated) towards low so it will always be less than high
            let mid = low + (high - low) / 2;
            // Safety: mid is always in bounds as low < high <= slice.len(); thus mid < slice.len()
            let cmp = f(unsafe { slice.get_unchecked(mid) });
            // TODO: Use select_unpredictable when min rustc_version >= 1.88
            // to guarantee conditional move optimization.
            // low can only get up to slice.len() as mid < slice.len()
            low = if cmp == Less { mid + 1 } else { low };
            high = if cmp == Greater { mid } else { high };
            if cmp == Equal {
                // Safety: same as above
                unsafe {
                    std::hint::assert_unchecked(mid < slice.len());
                }
                return Ok(mid);
            }
        }
        // Safety: see low assignment above
        unsafe {
            std::hint::assert_unchecked(low <= slice.len());
        }
        Err(low)
    }
}

/// Mutable in-order traversal.
///
/// Each node is made unique (copied if shared) once, when the traversal first
/// reaches it, and each leaf's entries are lent out through a single borrow of
/// that leaf, so yielded references stay disjoint and valid for `'a`.
pub(crate) struct IterMut<'a, K, V, P: SharedPointerKind> {
    stack: Vec<IterMutFrame<'a, K, V, P>>,
    entries: std::slice::IterMut<'a, (K, V)>,
    remaining: usize,
}

enum IterMutFrame<'a, K, V, P: SharedPointerKind> {
    Branches(std::slice::IterMut<'a, SharedPointer<Branch<K, V, P>, P>>),
    Leaves(std::slice::IterMut<'a, SharedPointer<Leaf<K, V>, P>>),
}

impl<'a, K: Clone, V: Clone, P: SharedPointerKind> IterMut<'a, K, V, P> {
    pub(crate) fn new(root: Option<&'a mut Node<K, V, P>>, len: usize) -> Self {
        let mut iter = Self {
            stack: Vec::new(),
            entries: Default::default(),
            remaining: len,
        };
        if len == 0 {
            return iter;
        }
        match root {
            Some(Node::Branch(branch)) => {
                iter.stack.reserve_exact(branch.level());
                iter.push_branch(SharedPointer::make_mut(branch));
            }
            Some(Node::Leaf(leaf)) => iter.entries = SharedPointer::make_mut(leaf).keys.iter_mut(),
            None => {}
        }
        iter
    }

    fn push_branch(&mut self, branch: &'a mut Branch<K, V, P>) {
        self.stack.push(match &mut branch.children {
            Children::Leaves { leaves } => IterMutFrame::Leaves(leaves.iter_mut()),
            Children::Branches { branches, .. } => IterMutFrame::Branches(branches.iter_mut()),
        });
    }
}

impl<'a, K: Clone, V: Clone, P: SharedPointerKind> Iterator for IterMut<'a, K, V, P> {
    type Item = (&'a K, &'a mut V);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some((key, value)) = self.entries.next() {
                self.remaining -= 1;
                return Some((&*key, value));
            }
            match self.stack.last_mut()? {
                IterMutFrame::Leaves(leaves) => match leaves.next() {
                    Some(leaf) => self.entries = SharedPointer::make_mut(leaf).keys.iter_mut(),
                    None => {
                        self.stack.pop();
                    }
                },
                IterMutFrame::Branches(branches) => match branches.next() {
                    Some(branch) => {
                        let branch = SharedPointer::make_mut(branch);
                        self.push_branch(branch);
                    }
                    None => {
                        self.stack.pop();
                    }
                },
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
