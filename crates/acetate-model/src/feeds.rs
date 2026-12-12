//! Named feed lists for whole-model graphs.
//!
//! A graph built with `metal_bridge::resident::run` takes its inputs as a
//! flat, ordered list. With ~450 weights in the transformer, counting
//! positions by hand is how ports go wrong, so builders look placeholders up
//! by name instead.

use std::collections::HashMap;

use acetate_core::weights::Tensor;
use metal_bridge::resident::Feed;

#[derive(Default)]
pub struct FeedList<'a> {
    entries: Vec<(&'a [f32], Vec<usize>)>,
    index: HashMap<String, usize>,
}

impl<'a> FeedList<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a feed. Panics on a duplicate name or an element-count mismatch,
    /// both of which are programming errors in the model definition.
    pub fn push(&mut self, name: &str, values: &'a [f32], shape: &[usize]) {
        let count: usize = shape.iter().product();
        assert_eq!(
            values.len(),
            count,
            "feed {name}: {} values for shape {shape:?}",
            values.len()
        );
        let previous = self.index.insert(name.to_owned(), self.entries.len());
        assert!(previous.is_none(), "feed {name} pushed twice");
        self.entries.push((values, shape.to_vec()));
    }

    pub fn push_tensor(&mut self, name: &str, t: &'a Tensor, shape: &[usize]) {
        self.push(name, &t.data, shape);
    }

    /// Add an optional tensor (a bias the checkpoint may not have).
    pub fn push_opt(&mut self, name: &str, t: &'a Option<Tensor>, shape: &[usize]) {
        if let Some(t) = t {
            self.push(name, &t.data, shape);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Position of `name` in the feed order.
    pub fn index(&self, name: &str) -> usize {
        *self
            .index
            .get(name)
            .unwrap_or_else(|| panic!("no feed named {name}"))
    }

    pub fn try_index(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    /// Shapes in feed order, for creating placeholders.
    pub fn shapes(&self) -> Vec<Vec<usize>> {
        self.entries.iter().map(|(_, s)| s.clone()).collect()
    }

    /// The feeds in order, borrowing this list.
    pub fn feeds(&self) -> Vec<Feed<'_>> {
        self.entries
            .iter()
            .map(|(values, shape)| Feed { values, shape })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_map_to_positions() {
        let a = [1.0f32, 2.0];
        let b = [3.0f32];
        let none: Option<Tensor> = None;
        let mut f = FeedList::new();
        f.push("a", &a, &[2]);
        f.push_opt("missing", &none, &[1]);
        f.push("b", &b, &[1, 1]);
        assert_eq!(f.len(), 2);
        assert_eq!(f.index("b"), 1);
        assert!(!f.has("missing"));
        assert_eq!(f.shapes(), vec![vec![2], vec![1, 1]]);
        assert_eq!(f.feeds()[1].values, &b);
    }

    #[test]
    #[should_panic(expected = "pushed twice")]
    fn duplicate_names_panic() {
        let a = [1.0f32];
        let mut f = FeedList::new();
        f.push("a", &a, &[1]);
        f.push("a", &a, &[1]);
    }
}
