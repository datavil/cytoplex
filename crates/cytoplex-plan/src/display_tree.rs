//! What a plan holds as an indented tree, for `repr()` and Jupyter.
//!
//! Does: list the output schema (modalities, tables, layers, embeddings, graphs, images) and the steps of a
//! plan, and mark what only a run gives as `planned`; as plain text
//! ([`Plan::display_text`]) or as HTML with colors for
//! the groups and the ID columns ([`Plan::display_html`]).
//! Does not: read the store, optimize the plan or estimate anything. The plan node by node
//! is its `Display`.

use cytoplex_core::{Axis, LayerDtype};

use crate::members::{Member, Members, node_writes};
use crate::plan::Plan;

/// The longest list shown whole; a longer one keeps its first [`HEAD`] and last [`TAIL`]
/// entries (steps add columns at the end, so the newest stay visible).
const LONGEST_LIST: usize = 10;
const HEAD: usize = 5;
const TAIL: usize = 4;
/// Names longer than this do not push the other lines' second column further right.
const WIDEST_NAME: usize = 32;

/// The part a piece of text plays, which HTML shows by color.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// `Atlas`.
    Title,
    /// Sizes, names and the steps still to run: the notebook's own text color.
    Plain,
    /// Branches, dtypes, notes and the step that has run.
    Quiet,
    /// `cells`, `layers`, ...
    Group,
    /// `cell_id` and `feature_id`, which identify the rows of their table.
    Key,
}

impl Role {
    /// The CSS of this role. The colors have a contrast of about 4 or more on white and on
    /// near black, as a notebook does not tell its output which theme it has.
    fn css(self) -> &'static str {
        match self {
            Self::Title => "font-weight:bold",
            Self::Plain => "",
            Self::Quiet => "color:#7a7a7a",
            Self::Group => "font-weight:bold;color:#2f7bd0",
            Self::Key => "font-weight:bold;color:#1f8a5b",
        }
    }
}

/// A line: pieces of text, each with its role.
type Line = Vec<(Role, String)>;

/// One member or column.
struct Entry {
    name: String,
    /// Its dtype or width; empty for a graph.
    kind: String,
    key: bool,
    default: bool,
    planned: bool,
}

/// A named list of members or columns.
struct Group {
    title: &'static str,
    entries: Vec<Entry>,
}

impl Plan {
    /// What this plan holds, as an indented tree, without reading anything: the sizes (`≤`
    /// when only a bound is known, after a filter), the columns of both tables, the layers,
    /// embeddings and graphs with their dtypes, and the steps. What a step has yet to
    /// compute is marked `planned`. Groups without entries are left out, and long lists and
    /// plans are shortened in the middle.
    pub fn display_text(&self) -> String {
        let lines = self.display_lines().into_iter().map(|line| {
            let text: String = line.into_iter().map(|(_, text)| text).collect();
            text.trim_end().to_owned()
        });
        lines.collect::<Vec<_>>().join("\n")
    }

    /// [`Plan::display_text`] as an HTML fragment with colors, escaped.
    pub fn display_html(&self) -> String {
        let mut html =
            "<pre style=\"margin:0;line-height:1.4;background:none;overflow-x:auto\">".to_owned();
        for (position, line) in self.display_lines().into_iter().enumerate() {
            if position > 0 {
                html.push('\n');
            }
            for (role, text) in line {
                let text = escape_html(&text);
                match role.css() {
                    "" => html.push_str(&text),
                    css => html.push_str(&format!("<span style=\"{css}\">{text}</span>")),
                }
            }
        }
        html.push_str("</pre>");
        html
    }

    fn display_lines(&self) -> Vec<Line> {
        let schema = self.output_schema();
        let cells = size(schema.n_cells(), schema.axis_len_bound(Axis::Cells), "cell");
        // The joint level of a store with modalities has no features of its own.
        let across = match schema.atlas().modalities.len() {
            0 => size(
                schema.n_features(),
                schema.axis_len_bound(Axis::Features),
                "feature",
            ),
            1 => "1 modality".to_owned(),
            several => format!("{several} modalities"),
        };
        let mut lines = vec![vec![
            (Role::Title, "Atlas".to_owned()),
            (Role::Plain, format!("  {cells} × {across}")),
        ]];
        let groups = self.display_groups();
        let entries = || groups.iter().flat_map(|group| &group.entries);
        let widest = |length: fn(&Entry) -> usize| entries().map(length).max().unwrap_or(0);
        let name_width = widest(|entry| entry.name.chars().count()).min(WIDEST_NAME);
        let kind_width = widest(|entry| entry.kind.chars().count());
        for group in &groups {
            lines.push(vec![
                (Role::Quiet, "├─ ".to_owned()),
                (Role::Group, group.title.to_owned()),
            ]);
            let total = group.entries.len();
            let hidden = if total > LONGEST_LIST {
                HEAD..total - TAIL
            } else {
                total..total
            };
            for (position, entry) in group.entries.iter().enumerate() {
                if position == hidden.start {
                    lines.push(vec![(
                        Role::Quiet,
                        format!("│  ├─ … {} more", hidden.len()),
                    )]);
                }
                if !hidden.contains(&position) {
                    lines.push(entry.line(position + 1 == total, name_width, kind_width));
                }
            }
        }
        lines.push(self.steps_line());
        lines
    }

    /// The groups that have entries, in the order shown.
    fn display_groups(&self) -> Vec<Group> {
        let schema = self.schema();
        let planned = self.planned_members();
        let is_planned = |member: Member| planned.as_ref().is_none_or(|all| all.contains(&member));
        let entry = |member: Member, name: &str, kind: String| Entry {
            // A stored name has no control character (format.md 2.1), but a schema given
            // through `Plan::scan` or the plan JSON is not checked for that: escape, so an
            // entry stays on its line.
            name: name.escape_debug().to_string(),
            kind,
            key: false,
            default: false,
            planned: is_planned(member),
        };
        let table = |axis: Axis, id: &str| {
            let columns = self.output_schema().table(axis).columns.iter();
            columns
                .map(|column| Entry {
                    key: column.name == id,
                    ..entry(
                        Member::column(axis, column.name.clone()),
                        &column.name,
                        column.dtype.name().to_owned(),
                    )
                })
                .collect()
        };
        let layers = schema.layers.iter().map(|layer| {
            let dtype = match layer.dtype {
                LayerDtype::Float32 => "float32",
                LayerDtype::Uint32 => "uint32",
            };
            let member = Member::Layer(layer.name.clone());
            Entry {
                default: self.default_layer() == Some(layer.name.as_str()),
                ..entry(member, &layer.name, dtype.to_owned())
            }
        });
        let embeddings = schema.embeddings.iter().map(|embedding| {
            let width = embedding.width;
            let columns = if width == 1 { "column" } else { "columns" };
            let of_features = match embedding.axis {
                Axis::Cells => "",
                Axis::Features => " (features)",
            };
            entry(
                Member::Embedding(embedding.name.clone()),
                &embedding.name,
                format!("{width} {columns}{of_features}"),
            )
        });
        let graphs = schema.graphs.iter().map(|graph| {
            let member = Member::Graph(graph.name.clone());
            entry(member, &graph.name, String::new())
        });
        let images = schema.images.iter().map(|library| {
            let names: Vec<&str> = (library.images.iter())
                .map(|image| image.name.as_str())
                .collect();
            Entry {
                name: library.name.escape_debug().to_string(),
                kind: if names.is_empty() {
                    "scale factors only".to_owned()
                } else {
                    names.join(", ")
                },
                key: false,
                default: false,
                planned: false,
            }
        });
        let modalities = schema.modalities.iter().map(|modality| Entry {
            name: modality.name.escape_debug().to_string(),
            kind: if modality.same_cells {
                "the same cells"
            } else {
                "cells of its own"
            }
            .to_owned(),
            key: false,
            default: false,
            planned: false,
        });
        let mut groups = vec![
            Group {
                title: "modalities",
                entries: modalities.collect(),
            },
            Group {
                title: "cells",
                entries: table(Axis::Cells, "cell_id"),
            },
            Group {
                title: "features",
                entries: table(Axis::Features, "feature_id"),
            },
            Group {
                title: "layers",
                entries: layers.collect(),
            },
            Group {
                title: "embeddings",
                entries: embeddings.collect(),
            },
            Group {
                title: "graphs",
                entries: graphs.collect(),
            },
            Group {
                title: "images",
                entries: images.collect(),
            },
        ];
        if !schema.modalities.is_empty() {
            // Its feature table has no rows, and only the ID column.
            groups.retain(|group| group.title != "features");
        }
        groups.retain(|group| !group.entries.is_empty());
        groups
    }

    /// What the steps have yet to compute; `None` for everything, when the plan starts from
    /// an `aggregate()` that has not run.
    fn planned_members(&self) -> Option<Members> {
        let mut planned = Members::new();
        for node in self.nodes() {
            if !matches!(node, Self::Scan(_)) {
                planned.extend(node_writes(node));
            } else if node.staged_input().is_some() {
                return None;
            }
        }
        Some(planned)
    }

    /// `└─ plan  scan → pca → leiden`: the steps in the order they run, what has run
    /// already set apart.
    fn steps_line(&self) -> Line {
        let mut steps: Vec<String> = self
            .staged_nodes()
            .map(|node| node.name().to_lowercase())
            .collect();
        steps.reverse();
        // The store a live `collect()` wrote is scanned, but the user called `collect`.
        if self
            .staged_nodes()
            .last()
            .is_some_and(|lowest| lowest.root().writer().is_some())
        {
            "collect".clone_into(&mut steps[0]);
        }
        if steps.len() > LONGEST_LIST {
            let hidden = HEAD..steps.len() - TAIL;
            let more = format!("… {} more", hidden.len());
            steps.splice(hidden, [more]);
        }
        let start = steps.remove(0);
        let mut line = vec![
            (Role::Quiet, "└─ ".to_owned()),
            (Role::Group, "plan".to_owned()),
            (Role::Quiet, format!("  {start}")),
        ];
        if !steps.is_empty() {
            line.push((Role::Quiet, " → ".to_owned()));
            line.push((Role::Plain, steps.join(" → ")));
        }
        line
    }
}

impl Entry {
    fn line(&self, last: bool, name_width: usize, kind_width: usize) -> Line {
        let Self { name, kind, .. } = self;
        let branch = if last { "│  └─ " } else { "│  ├─ " };
        let name_role = if self.key { Role::Key } else { Role::Plain };
        let note = match (self.default, self.planned) {
            (true, true) => "default, planned",
            (true, false) => "default",
            (false, true) => "planned",
            (false, false) => "",
        };
        let gap = " ".repeat(name_width.saturating_sub(name.chars().count()) + 2);
        vec![
            (Role::Quiet, branch.to_owned()),
            (name_role, name.clone()),
            (Role::Plain, gap),
            (Role::Quiet, format!("{kind:kind_width$}  {note}")),
        ]
    }
}

/// `2,700 cells`, or `≤ 2,700 cells` when only the bound is known.
fn size(exact: Option<u64>, bound: u64, noun: &str) -> String {
    let digits = exact.unwrap_or(bound).to_string();
    let mut grouped = if exact.is_none() { "≤ " } else { "" }.to_owned();
    for (position, digit) in digits.chars().enumerate() {
        if position > 0 && (digits.len() - position).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    let plural = if digits == "1" { "" } else { "s" };
    format!("{grouped} {noun}{plural}")
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
