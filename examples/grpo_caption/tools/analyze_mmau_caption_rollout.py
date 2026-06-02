#!/usr/bin/env python3
"""Generate a self-contained HTML report for MMAU caption rollout results."""

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrong-data", required=True, help="Original wrong MMAU samples JSON")
    parser.add_argument("--rollout-data", required=True, help="Caption rollout JSON")
    parser.add_argument("--output", required=True, help="Output HTML report")
    return parser.parse_args()


def pct(value):
    return f"{value * 100:.2f}%"


def analyze_group(items):
    samples = len(items)
    successful = sum(item["has_correct_caption"] for item in items)
    correct_captions = sum(item["correct_caption_count"] for item in items)
    rollout_count = sum(item["rollout_count"] for item in items)
    return {
        "samples": samples,
        "successful": successful,
        "success_rate": successful / samples if samples else 0.0,
        "correct_captions": correct_captions,
        "rollout_count": rollout_count,
        "caption_accuracy": correct_captions / rollout_count if rollout_count else 0.0,
    }


def group_rows(items, field):
    grouped = defaultdict(list)
    for item in items:
        grouped[item.get(field, "unknown")].append(item)
    rows = [(name, analyze_group(group)) for name, group in grouped.items()]
    return sorted(rows, key=lambda row: (-row[1]["success_rate"], -row[1]["caption_accuracy"], row[0]))


def render_summary_cards(metrics):
    cards = [
        ("Analyzed Samples", str(metrics["samples"]), "originally incorrect MMAU samples"),
        (
            "Metric 1: Has Correct Caption",
            pct(metrics["success_rate"]),
            f'{metrics["successful"]} / {metrics["samples"]} samples',
        ),
        (
            "Metric 2: Mean Caption Accuracy",
            pct(metrics["caption_accuracy"]),
            f'{metrics["correct_captions"]} / {metrics["rollout_count"]} caption QA pairs',
        ),
        (
            "All Captions Failed",
            str(metrics["samples"] - metrics["successful"]),
            "samples with 0 correct captions",
        ),
    ]
    return "\n".join(
        f"""
        <article class="card">
          <div class="card-label">{html.escape(label)}</div>
          <div class="card-value">{html.escape(value)}</div>
          <div class="card-note">{html.escape(note)}</div>
        </article>"""
        for label, value, note in cards
    )


def render_distribution(items):
    distribution = Counter(item["correct_caption_count"] for item in items)
    max_count = max(distribution.values(), default=1)
    chart_width = 1040
    chart_height = 330
    left = 55
    top = 20
    bottom = 55
    plot_height = chart_height - top - bottom
    bar_area = chart_width - left - 20
    bar_step = bar_area / 17
    bar_width = bar_step * 0.68
    svg = [
        f'<svg class="chart" viewBox="0 0 {chart_width} {chart_height}" role="img" '
        'aria-label="Distribution of correct caption percentages">'
    ]
    for tick in range(0, 5):
        y = top + plot_height - plot_height * tick / 4
        value = round(max_count * tick / 4)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{chart_width - 20}" y2="{y:.1f}" class="grid"/>')
        svg.append(f'<text x="{left - 10}" y="{y + 4:.1f}" class="axis y-axis">{value}</text>')
    for correct_count in range(17):
        count = distribution.get(correct_count, 0)
        height = plot_height * count / max_count
        x = left + correct_count * bar_step + (bar_step - bar_width) / 2
        y = top + plot_height - height
        svg.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{height:.1f}" '
            f'class="bar"><title>{correct_count}/16 correct captions: {count} samples</title></rect>'
        )
        if count:
            svg.append(f'<text x="{x + bar_width / 2:.1f}" y="{max(y - 7, 13):.1f}" class="bar-label">{count}</text>')
        svg.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{chart_height - 27}" class="axis x-axis">'
            f'{correct_count * 100 / 16:g}%</text>'
        )
    svg.append(f'<text x="{chart_width / 2}" y="{chart_height - 3}" class="axis-title">Metric 2: correct captions / 16</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def render_group_table(items, field, title):
    rows = group_rows(items, field)
    body = []
    for index, (name, metrics) in enumerate(rows, start=1):
        body.append(
            "<tr>"
            f"<td>{index}</td>"
            f"<td>{html.escape(str(name))}</td>"
            f'<td class="num">{metrics["samples"]}</td>'
            f'<td class="num">{metrics["successful"]}</td>'
            f'<td class="num strong">{pct(metrics["success_rate"])}</td>'
            f'<td class="num">{metrics["correct_captions"]} / {metrics["rollout_count"]}</td>'
            f'<td class="num strong">{pct(metrics["caption_accuracy"])}</td>'
            "</tr>"
        )
    return f"""
    <section>
      <h2>{html.escape(title)}</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Rank</th><th>{html.escape(field)}</th><th>Samples</th>
              <th>Metric 1 Successes</th><th>Metric 1 Rate</th>
              <th>Correct Captions</th><th>Metric 2 Mean</th>
            </tr>
          </thead>
          <tbody>{"".join(body)}</tbody>
        </table>
      </div>
    </section>"""


def render_failed_samples(items):
    failed = [item for item in items if not item["has_correct_caption"]]
    rows = []
    for item in failed:
        rows.append(
            "<tr>"
            f'<td class="mono">{html.escape(item["id"])}</td>'
            f'<td>{html.escape(item.get("task", ""))}</td>'
            f'<td>{html.escape(item.get("sub-category", ""))}</td>'
            f'<td>{html.escape(item.get("difficulty", ""))}</td>'
            f'<td>{html.escape(item.get("question", ""))}</td>'
            f'<td>{html.escape(item.get("answer", ""))}</td>'
            "</tr>"
        )
    return f"""
    <section>
      <h2>All-Captions-Failed Samples</h2>
      <p class="section-note">{len(failed)} samples have Metric 1 = 0. Every one of their 16 captions led to an incorrect or abstained Qwen3 answer.</p>
      <div class="table-wrap tall">
        <table>
          <thead>
            <tr><th>ID</th><th>task</th><th>sub-category</th><th>difficulty</th><th>Question</th><th>Answer</th></tr>
          </thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </section>"""


def build_report(items, source_paths):
    metrics = analyze_group(items)
    distribution = Counter(item["correct_caption_count"] for item in items)
    distribution_rows = "".join(
        f"<tr><td>{count} / 16</td><td>{count * 100 / 16:g}%</td><td>{distribution.get(count, 0)}</td></tr>"
        for count in range(17)
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MMAU Caption Rollout Analysis</title>
  <style>
    :root {{ --ink:#1b2630; --muted:#5f6e78; --line:#dbe4e8; --paper:#fbfcfc; --accent:#147d83; --accent2:#d96b3b; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:#edf3f3; color:var(--ink); font:15px/1.5 Arial, sans-serif; }}
    main {{ max-width:1440px; margin:0 auto; padding:36px 28px 60px; }}
    h1 {{ margin:0 0 8px; font-size:34px; letter-spacing:-.6px; }}
    h2 {{ margin:0 0 14px; font-size:22px; }}
    p {{ margin:8px 0; }}
    section {{ margin-top:24px; padding:22px; background:var(--paper); border:1px solid var(--line); border-radius:12px; }}
    .subtitle,.section-note,.source {{ color:var(--muted); }}
    .source {{ font-size:13px; overflow-wrap:anywhere; }}
    .cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin-top:22px; }}
    .card {{ padding:18px; background:var(--paper); border:1px solid var(--line); border-radius:12px; }}
    .card-label {{ color:var(--muted); font-size:13px; font-weight:bold; text-transform:uppercase; letter-spacing:.5px; }}
    .card-value {{ margin:8px 0 3px; color:var(--accent); font-size:32px; font-weight:bold; }}
    .card-note {{ color:var(--muted); font-size:13px; }}
    .chart {{ width:100%; min-width:900px; height:auto; }}
    .grid {{ stroke:#dbe4e8; stroke-width:1; }}
    .bar {{ fill:var(--accent); }}
    .bar:hover {{ fill:var(--accent2); }}
    .axis {{ fill:var(--muted); font-size:11px; }}
    .x-axis,.bar-label,.axis-title {{ text-anchor:middle; }}
    .y-axis {{ text-anchor:end; }}
    .bar-label {{ fill:var(--ink); font-size:12px; font-weight:bold; }}
    .axis-title {{ fill:var(--muted); font-size:13px; }}
    .table-wrap {{ overflow:auto; }}
    .tall {{ max-height:620px; }}
    table {{ width:100%; border-collapse:collapse; font-size:14px; }}
    th,td {{ padding:9px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
    th {{ position:sticky; top:0; background:#f0f5f5; color:#3e5059; font-size:12px; text-transform:uppercase; letter-spacing:.35px; }}
    .num {{ text-align:right; white-space:nowrap; }}
    .strong {{ color:var(--accent); font-weight:bold; }}
    .mono {{ font-family:monospace; font-size:12px; }}
    @media (max-width:900px) {{ .cards {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
  </style>
</head>
<body>
<main>
  <h1>MMAU Caption Rollout Analysis</h1>
  <p class="subtitle">Analysis scope: the 630 MMAU samples that the original Qwen2.5-Omni evaluation answered incorrectly.</p>
  <p class="source">Wrong-sample source: {html.escape(source_paths["wrong"])}</p>
  <p class="source">Rollout source: {html.escape(source_paths["rollout"])}</p>
  <div class="cards">{render_summary_cards(metrics)}</div>
  <section>
    <h2>Metric 2 Distribution</h2>
    <p class="section-note">Each bar shows how many samples achieved a given percentage of correct caption-based answers among 16 rollouts.</p>
    <div class="table-wrap">{render_distribution(items)}</div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Correct Captions</th><th>Metric 2</th><th>Samples</th></tr></thead>
        <tbody>{distribution_rows}</tbody>
      </table>
    </div>
  </section>
  {render_group_table(items, "sub-category", "Sub-Category Ranking")}
  {render_group_table(items, "task", "Task Breakdown")}
  {render_group_table(items, "difficulty", "Difficulty Breakdown")}
  {render_failed_samples(items)}
</main>
</body>
</html>
"""


def main():
    args = parse_args()
    wrong_path = Path(args.wrong_data)
    rollout_path = Path(args.rollout_data)
    output_path = Path(args.output)

    wrong_data = json.loads(wrong_path.read_text(encoding="utf-8"))
    rollout_data = json.loads(rollout_path.read_text(encoding="utf-8"))
    rollout_by_id = {item["id"]: item for item in rollout_data}

    missing_ids = [item["id"] for item in wrong_data if item["id"] not in rollout_by_id]
    if missing_ids:
        raise ValueError(f"{len(missing_ids)} wrong-sample IDs are absent from rollout data, including {missing_ids[:5]}")

    items = []
    for wrong_item in wrong_data:
        rollout_item = rollout_by_id[wrong_item["id"]]
        qa_rollout = rollout_item.get("caption_qa_rollout", [])
        if len(qa_rollout) != 16:
            raise ValueError(f'{wrong_item["id"]}: expected 16 caption QA results, found {len(qa_rollout)}')
        correct_count = sum(bool(result.get("is_correct")) for result in qa_rollout)
        items.append(
            {
                **wrong_item,
                "correct_caption_count": correct_count,
                "rollout_count": len(qa_rollout),
                "has_correct_caption": correct_count > 0,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(
        items,
        {"wrong": str(wrong_path), "rollout": str(rollout_path)},
    )
    output_path.write_text(report, encoding="utf-8")

    metrics = analyze_group(items)
    print(f"Analyzed samples: {metrics['samples']}")
    print(f"Metric 1: {metrics['successful']} / {metrics['samples']} = {pct(metrics['success_rate'])}")
    print(f"Metric 2: {metrics['correct_captions']} / {metrics['rollout_count']} = {pct(metrics['caption_accuracy'])}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
