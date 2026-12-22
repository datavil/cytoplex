//! `Plan::display_text()` and `Plan::display_html()`: what a plan holds, as a tree built
//! from the plan alone. A size only the data can tell is a bound (`≤`), and what a step has
//! yet to compute is `planned`.
#![allow(clippy::unwrap_used)]

use crate::support;

use cytoplex_core::{BinaryOp, CellExpr, ColumnDtype, ColumnSchema, Expr, FeatureIds, Literal};
use cytoplex_plan::{AggregateHow, Plan};
use support::scan;

/// The line of `text` that names `entry`.
fn line<'a>(text: &'a str, entry: &str) -> &'a str {
    text.lines()
        .find(|line| line.split_whitespace().any(|word| word == entry))
        .unwrap_or_else(|| panic!("no '{entry}' in\n{text}"))
}

#[test]
fn a_scan_has_exact_sizes_and_nothing_planned() {
    let text = scan().display_text();
    assert!(text.starts_with("Atlas  24 cells × 6 features\n├─ cells\n│  ├─ cell_id "));
    assert!(text.ends_with("\n└─ plan  scan"), "{text}");
    assert!(!text.contains("planned") && !text.contains("default"));
    assert!(text.lines().all(|line| line.trim_end() == line));
}

#[test]
fn a_filter_gives_a_bound_and_a_step_plans_its_members() {
    let base = scan();
    let before = base.display_text();
    let cells = Expr::binary(CellExpr::column("score"), BinaryOp::Gt, Literal::Int(1)).unwrap();
    let plan = base
        .filter_cells(&cells)
        .unwrap()
        .normalize_total(Some(1e4), Some("counts"), "norm")
        .unwrap()
        .with_default_layer("norm")
        .unwrap();
    let text = plan.display_text();
    assert!(
        text.starts_with("Atlas  ≤ 24 cells × 6 features\n"),
        "{text}"
    );
    assert!(line(&text, "norm").ends_with("default, planned"), "{text}");
    assert!(!line(&text, "counts").contains("planned"));
    assert!(text.ends_with("plan  scan → filter_cells → normalize_total → with_default_layer"));
    // The earlier plan is unchanged (R2).
    assert_eq!(base.display_text(), before);
}

#[test]
fn a_stored_member_that_a_step_replaces_is_planned() {
    let plan = scan().log1p(Some("counts"), "log1p").unwrap();
    assert!(line(&plan.display_text(), "log1p").ends_with("planned"));
}

#[test]
fn after_an_aggregate_everything_is_planned() {
    let plan = scan()
        .aggregate("batch", Some("counts"), AggregateHow::Sum)
        .unwrap();
    let text = plan.display_text();
    let entries: Vec<&str> = text.lines().filter(|line| line.starts_with('│')).collect();
    assert!(!entries.is_empty());
    assert!(
        entries.iter().all(|line| line.ends_with("planned")),
        "{text}"
    );
    assert!(text.ends_with("plan  scan → aggregate"), "{text}");
}

#[test]
fn groups_without_entries_are_left_out() {
    let mut schema = scan().schema().clone();
    schema.layers.clear();
    schema.embeddings.clear();
    schema.graphs.clear();
    let plan = Plan::scan(
        "empty.cpx",
        schema,
        FeatureIds::new(support::feature_id_list()),
    );
    let text = plan.display_text();
    for group in ["layers", "embeddings", "graphs"] {
        assert!(!text.contains(group), "{text}");
    }
}

#[test]
fn a_long_list_keeps_its_ends_and_large_sizes_are_grouped() {
    let mut schema = scan().schema().clone();
    schema.n_cells = 1_234_567;
    schema.cells.columns = std::iter::once("cell_id".to_owned())
        .chain((1..30).map(|n| format!("c{n}")))
        .map(|name| ColumnSchema::new(name, ColumnDtype::Int8))
        .collect();
    let plan = Plan::scan(
        "wide.cpx",
        schema,
        FeatureIds::new(support::feature_id_list()),
    );
    let text = plan.display_text();
    assert!(text.starts_with("Atlas  1,234,567 cells × 6 features\n"));
    let names: Vec<&str> = text
        .lines()
        .skip(2)
        .take_while(|line| line.starts_with('│'))
        .map(|line| {
            line[line.find("─ ").unwrap() + "─ ".len()..]
                .split("  ")
                .next()
                .unwrap()
        })
        .collect();
    let expected = [
        "cell_id",
        "c1",
        "c2",
        "c3",
        "c4",
        "… 21 more",
        "c26",
        "c27",
        "c28",
        "c29",
    ];
    assert_eq!(names, expected);
}

#[test]
fn a_long_plan_is_shortened() {
    let mut plan = scan();
    for _ in 0..1000 {
        plan = plan.with_default_layer("counts").unwrap();
    }
    let text = plan.display_text();
    assert!(
        text.lines().last().unwrap().contains(" → … 992 more → "),
        "{text}"
    );
}

#[test]
fn names_cannot_break_the_lines_or_the_html() {
    // A scan's schema is taken as given (the plan JSON replays it unchecked), and a column
    // may have any printable name.
    let mut schema = scan().schema().clone();
    schema.layers[1].name = "log\n<script>&".to_owned();
    let plan = Plan::scan(
        "odd.cpx",
        schema,
        FeatureIds::new(support::feature_id_list()),
    );
    assert!(plan.display_text().contains("log\\n<script>&"));
    let html = plan.display_html();
    assert!(html.contains("log\\n&lt;script&gt;&amp;"), "{html}");
    assert!(!html.contains("<script"));
}

#[test]
fn the_html_is_the_text_with_the_ids_in_bold() {
    let html = scan().log1p(Some("counts"), "new").unwrap().display_html();
    for id in ["cell_id", "feature_id"] {
        assert!(html.contains(&format!("font-weight:bold;color:#1f8a5b\">{id}</span>")));
    }
    let mut text = String::new();
    let mut in_tag = false;
    for character in html.chars() {
        match character {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => text.push(character),
            _ => {}
        }
    }
    let text: Vec<&str> = text.lines().map(str::trim_end).collect();
    let plain = scan().log1p(Some("counts"), "new").unwrap().display_text();
    assert_eq!(text.join("\n"), plain);
}

#[test]
fn only_groups_and_ids_have_a_color_of_their_own() {
    let html = scan().log1p(Some("counts"), "new").unwrap().display_html();
    assert!(html.contains("color:#2f7bd0\">layers</span>"), "{html}");
    // Stored or planned, a name has the notebook's text color.
    for name in ["counts", "new"] {
        assert!(html.contains(&format!("─ </span>{name}")), "{html}");
    }
}
