"""Analysis, paired flip testing, error clustering, and figure generation.

Reads raw unedited model responses from results/raw_responses/*.jsonl,
scores them with src.scorer, computes paired McNemar transitions, clusters
errors into diagnostic categories, writes summary.json / summary.md /
error_analysis.md, and saves 300-DPI Matplotlib figures.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scorer import normalize_text, score_file
from src.solver import DIRECTIONS, DIRECTION_VECTORS, INVERSE_DIRECTION

STANDARD_CONDITION_ORDER: tuple[str, ...] = (
    "en_standard",
    "tr_standard",
    "tr_distractor",
    "en_standard_cot",
    "tr_standard_cot",
    "tr_distractor_cot",
)

ERROR_CLUSTERS: tuple[str, ...] = (
    "invalid_format",
    "distractor_confusion",
    "axis_inversion",
    "diagonal_drop",
    "multi_hop_drift",
)

DIAGONALS: frozenset[str] = frozenset(("NE", "NW", "SE", "SW"))
CARDINALS: frozenset[str] = frozenset(("N", "S", "E", "W"))


def _mcnemar_exact_p(c_to_i: int, i_to_c: int) -> float:
    """Compute exact two-sided McNemar p-value from discordant cell counts."""
    n = c_to_i + i_to_c
    if n == 0:
        return 1.0
    k = min(c_to_i, i_to_c)
    return float(binomtest(k, n=n, p=0.5, alternative="two-sided").pvalue)


def compute_paired_transitions(
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired case-level correctness flips between condition A and B."""
    map_a = {item["case_id"]: item for item in items_a}
    map_b = {item["case_id"]: item for item in items_b}
    shared_ids = sorted(set(map_a.keys()) & set(map_b.keys()))

    c_to_c = 0
    i_to_i = 0
    c_to_i_ids: list[str] = []
    i_to_c_ids: list[str] = []

    for cid in shared_ids:
        a_ok = map_a[cid]["score"] == 1
        b_ok = map_b[cid]["score"] == 1
        if a_ok and b_ok:
            c_to_c += 1
        elif not a_ok and not b_ok:
            i_to_i += 1
        elif a_ok and not b_ok:
            c_to_i_ids.append(cid)
        else:
            i_to_c_ids.append(cid)

    c_to_i = len(c_to_i_ids)
    i_to_c = len(i_to_c_ids)
    return {
        "n_paired": len(shared_ids),
        "c_to_c": c_to_c,
        "i_to_i": i_to_i,
        "c_to_i": {"count": c_to_i, "case_ids": c_to_i_ids},
        "i_to_c": {"count": i_to_c, "case_ids": i_to_c_ids},
        "net_delta": i_to_c - c_to_i,
        "mcnemar_p_value": round(_mcnemar_exact_p(c_to_i, i_to_c), 6),
    }


def _mentions_distractor(raw_text: str | None, distractor_entities: list[str]) -> bool:
    """Check if raw response mentions any distractor entity name."""
    if not raw_text or not distractor_entities:
        return False
    norm_resp = normalize_text(raw_text, "tr")
    for ent in distractor_entities:
        norm_ent = normalize_text(ent, "tr")
        if re.search(rf"(?<!\w){re.escape(norm_ent)}(?!\w)", norm_resp):
            return True
    return False


def classify_error(
    item: dict[str, Any],
    tr_standard_items_by_id: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Assign an error item to one of 5 diagnostic clusters."""
    if item["status"] == "invalid":
        return "invalid_format"

    cond = str(item.get("condition") or "")
    if cond.startswith("tr_distractor"):
        if tr_standard_items_by_id:
            ref_item = tr_standard_items_by_id.get(item["case_id"])
            if ref_item and ref_item["score"] == 1:
                return "distractor_confusion"
        if _mentions_distractor(item.get("raw_response"), item.get("distractor_entities") or []):
            return "distractor_confusion"

    gold = str(item["gold_code"])
    pred = str(item["predicted_code"])
    gx, gy = DIRECTION_VECTORS[gold]
    px, py = DIRECTION_VECTORS[pred]

    # Exact 180-degree opposite OR single-axis diagonal reflection (e.g., NE <-> NW)
    if INVERSE_DIRECTION[gold] == pred:
        return "axis_inversion"
    if gold in DIAGONALS and pred in DIAGONALS and ((gx == -px and gy == py) or (gx == px and gy == -py)):
        return "axis_inversion"

    # Diagonal drop (NW -> N or NW -> W) or cardinal-to-adjacent-diagonal (N -> NW)
    if gold in DIAGONALS and pred in CARDINALS:
        if (px != 0 and px == gx) or (py != 0 and py == gy):
            return "diagonal_drop"
    if gold in CARDINALS and pred in DIAGONALS:
        if (gx != 0 and gx == px) or (gy != 0 and gy == py):
            return "diagonal_drop"

    return "multi_hop_drift"


def _condition_key_from_run(path: Path, items: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Return (model_slug, model_display, condition_key) from a scored file."""
    first = items[0]
    model_display = str(first.get("model") or path.stem)
    base_cond = str(first.get("condition") or "")
    is_cot = path.stem.endswith("_cot")
    cond_key = f"{base_cond}_cot" if is_cot and not base_cond.endswith("_cot") else base_cond

    # Derive model slug consistently
    if cond_key and path.stem.endswith(f"_{cond_key}"):
        model_slug = path.stem[: -len(f"_{cond_key}")]
    else:
        model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_display).strip("_") or path.stem

    return model_slug, model_display, cond_key


def _compute_majority_baseline(items: list[dict[str, Any]]) -> float:
    """Compute majority-class baseline accuracy (%) from gold label distribution."""
    if not items:
        return 0.0
    counts = Counter(item["gold_code"] for item in items)
    return 100.0 * max(counts.values()) / len(items)


def _plot_accuracy_by_condition(
    model_runs: dict[str, dict[str, Any]],
    model_names: dict[str, str],
    out_path: Path,
) -> None:
    """Generate grouped bar chart of accuracy (%) by model and condition."""
    present_conds = [
        c for c in STANDARD_CONDITION_ORDER
        if any(c in runs for runs in model_runs.values())
    ]
    if not present_conds:
        return

    models = sorted(model_runs.keys())
    x = np.arange(len(present_conds))
    width = 0.72 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(max(7.5, 2.2 * len(present_conds)), 4.8), dpi=300)
    palette = ["#2b5c8f", "#d95f02", "#1b9e77", "#7570b3"]

    baselines = [
        runs[c]["majority_baseline_pct"]
        for runs in model_runs.values()
        for c in present_conds
        if c in runs
    ]
    baseline_val = baselines[0] if baselines else 12.5

    for idx, m_slug in enumerate(models):
        offsets = x + (idx - (len(models) - 1) / 2.0) * width
        heights = [
            model_runs[m_slug][c]["accuracy_pct"] if c in model_runs[m_slug] else 0.0
            for c in present_conds
        ]
        bars = ax.bar(
            offsets,
            heights,
            width=width * 0.92,
            label=model_names[m_slug],
            color=palette[idx % len(palette)],
            edgecolor="#222222",
            linewidth=0.6,
        )
        for bar, val in zip(bars, heights):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.axhline(
        baseline_val,
        color="#666666",
        linestyle="--",
        linewidth=1.1,
        label=f"Majority-class baseline ({baseline_val:.1f}%)",
    )
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(present_conds, fontsize=9.5)
    ax.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax.set_title("2D Multi-Hop Spatial Reasoning Accuracy by Condition", fontsize=12, fontweight="bold", pad=28)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(
        frameon=True,
        fontsize=8.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(3, len(models) + 1),
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_paired_flips(
    paired_by_model: dict[str, dict[str, Any]],
    model_names: dict[str, str],
    out_path: Path,
) -> None:
    """Generate paired transition bar chart (C->I and I->C) across models."""
    comparisons: list[str] = []
    for comp_map in paired_by_model.values():
        for key in comp_map:
            if key not in comparisons:
                comparisons.append(key)

    if not comparisons:
        fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=300)
        ax.text(0.5, 0.5, "No paired conditions available yet.", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return

    models = sorted(paired_by_model.keys())
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(max(6.0, 4.6 * len(models)), 4.4),
        dpi=300,
        squeeze=False,
    )

    max_y = 1
    for m_slug in models:
        for comp in comparisons:
            if comp in paired_by_model[m_slug]:
                tr = paired_by_model[m_slug][comp]
                max_y = max(max_y, tr["c_to_i"]["count"], tr["i_to_c"]["count"])

    for idx, m_slug in enumerate(models):
        ax = axes[0][idx]
        x = np.arange(len(comparisons))
        width = 0.34
        ci_vals = [
            paired_by_model[m_slug][c]["c_to_i"]["count"] if c in paired_by_model[m_slug] else 0
            for c in comparisons
        ]
        ic_vals = [
            paired_by_model[m_slug][c]["i_to_c"]["count"] if c in paired_by_model[m_slug] else 0
            for c in comparisons
        ]
        b1 = ax.bar(x - width / 2, ci_vals, width=width, label="Correct → Incorrect", color="#c0392b")
        b2 = ax.bar(x + width / 2, ic_vals, width=width, label="Incorrect → Correct", color="#27ae60")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{int(h)}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(comparisons, fontsize=8.5, rotation=12, ha="right")
        ax.set_ylim(0, max_y + max(2, int(0.2 * max_y)))
        ax.set_ylabel("Case Count", fontsize=9.5)
        ax.set_title(model_names[m_slug], fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(fontsize=8, frameon=True)

    fig.suptitle("Paired Case-Level Transitions Across Conditions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_confusion_matrices(
    model_runs: dict[str, dict[str, Any]],
    model_names: dict[str, str],
    out_path: Path,
) -> None:
    """Generate 8x9 confusion matrix heatmaps (8 directions + INV column)."""
    panels: list[tuple[str, str, dict[str, Any]]] = []
    for m_slug in sorted(model_runs.keys()):
        for cond in STANDARD_CONDITION_ORDER:
            if cond in model_runs[m_slug]:
                panels.append((m_slug, cond, model_runs[m_slug][cond]))

    if not panels:
        return

    pred_cols = list(DIRECTIONS) + ["INV"]
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.1 * rows), dpi=300, squeeze=False)

    for idx, (m_slug, cond, summary) in enumerate(panels):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        mat = np.zeros((len(DIRECTIONS), len(pred_cols)), dtype=int)
        row_idx = {d: i for i, d in enumerate(DIRECTIONS)}
        col_idx = {d: i for i, d in enumerate(pred_cols)}

        for item in summary["items"]:
            gi = row_idx[item["gold_code"]]
            pred = item["predicted_code"] if item["status"] != "invalid" else "INV"
            ci = col_idx[pred]
            mat[gi, ci] += 1

        ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=max(1, int(mat.max())))
        ax.set_xticks(np.arange(len(pred_cols)))
        ax.set_xticklabels(pred_cols, fontsize=7.5)
        ax.set_yticks(np.arange(len(DIRECTIONS)))
        ax.set_yticklabels(DIRECTIONS, fontsize=7.5)
        ax.set_title(f"{model_names[m_slug]}\n{cond} ({summary['accuracy_pct']:.1f}%)", fontsize=9, fontweight="bold")
        if r == rows - 1:
            ax.set_xlabel("Predicted", fontsize=8.5)
        if c == 0:
            ax.set_ylabel("Ground Truth", fontsize=8.5)

        thresh = mat.max() / 2.0 if mat.max() > 0 else 0.5
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if val > 0:
                    ax.text(
                        j,
                        i,
                        str(val),
                        ha="center",
                        va="center",
                        color="white" if val > thresh else "black",
                        fontsize=7,
                    )

    for empty_idx in range(len(panels), rows * cols):
        r, c = divmod(empty_idx, cols)
        axes[r][c].axis("off")

    fig.suptitle("Direction Confusion Matrices (INV = Invalid / Unparseable)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_summary_markdown(
    summary_data: dict[str, Any],
    out_path: Path,
) -> None:
    """Write human-readable Markdown summary tables."""
    lines: list[str] = [
        "# Evaluation Summary",
        "",
        "## Accuracy by Model and Condition",
        "",
        "| Model | Condition | Correct | Total | Accuracy (%) | Invalid | Baseline (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_data["metrics_table"]:
        lines.append(
            f"| {row['model']} | `{row['condition']}` | {row['correct']} | {row['total']} | "
            f"{row['accuracy_pct']:.2f}% | {row['invalid_count']} | {row['majority_baseline_pct']:.2f}% |"
        )

    lines.extend(["", "## Paired Case-Level Transitions", ""])
    lines.extend(
        [
            "| Model | Comparison | Paired N | C→C | I→I | C→I | I→C | Net Δ | McNemar p | C→I Case IDs | I→C Case IDs |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for m_slug, comps in summary_data["paired_transitions"].items():
        m_name = summary_data["models"][m_slug]
        for comp_name, tr in comps.items():
            ci_ids = ", ".join(tr["c_to_i"]["case_ids"]) or "—"
            ic_ids = ", ".join(tr["i_to_c"]["case_ids"]) or "—"
            lines.append(
                f"| {m_name} | `{comp_name}` | {tr['n_paired']} | {tr['c_to_c']} | {tr['i_to_i']} | "
                f"{tr['c_to_i']['count']} | {tr['i_to_c']['count']} | {tr['net_delta']:+d} | "
                f"{tr['mcnemar_p_value']:.4f} | {ci_ids} | {ic_ids} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_error_analysis_markdown(
    error_records: list[dict[str, Any]],
    cluster_counts: dict[str, dict[str, int]],
    out_path: Path,
) -> None:
    """Write error cluster counts and representative unedited raw model responses."""
    lines: list[str] = [
        "# Error Analysis & Diagnostic Clustering",
        "",
        "## Error Cluster Counts by Model & Condition",
        "",
        "| Model | Condition | invalid_format | distractor_confusion | axis_inversion | diagonal_drop | multi_hop_drift | Total Errors |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for key in sorted(cluster_counts.keys()):
        model_disp, cond = key.split(" || ", 1)
        counts = cluster_counts[key]
        total_err = sum(counts.get(c, 0) for c in ERROR_CLUSTERS)
        lines.append(
            f"| {model_disp} | `{cond}` | "
            + " | ".join(str(counts.get(c, 0)) for c in ERROR_CLUSTERS)
            + f" | {total_err} |"
        )

    lines.extend(["", "## Representative Unedited Examples by Cluster", ""])
    for cluster in ERROR_CLUSTERS:
        matches = [e for e in error_records if e["cluster"] == cluster]
        lines.append(f"### `{cluster}` ({len(matches)} total)")
        lines.append("")
        if not matches:
            lines.append("_No errors observed in this cluster._")
            lines.append("")
            continue
        for ex in matches[:3]:
            raw_snippet = (ex.get("raw_response") or "<EMPTY>").strip()
            lines.extend(
                [
                    f"- **Model:** {ex['model']} | **Condition:** `{ex['condition']}` | "
                    f"**Case:** `{ex['case_id']}` | **Gold:** `{ex['gold_code']}` | "
                    f"**Predicted:** `{ex['predicted_code'] or 'INVALID'}` "
                    f"({ex.get('invalid_reason') or 'mismatch'})",
                    "",
                    "```text",
                    raw_snippet,
                    "```",
                    "",
                ]
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_results(
    raw_dir: Path,
    output_dir: Path,
    figures_dir: Path,
    split_filter: str | None = None,
) -> dict[str, Any] | None:
    """Run full scoring, paired flip analysis, error clustering, and figure export."""
    jsonl_files = sorted(raw_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(
            f"No raw response JSONL files found in {raw_dir}. "
            "Run `python3 -m src.run_eval` with a live model first."
        )
        return None

    model_runs: dict[str, dict[str, Any]] = defaultdict(dict)
    model_names: dict[str, str] = {}

    for path in jsonl_files:
        scored = score_file(path)
        items = scored["items"]
        if split_filter:
            items = [it for it in items if str(it.get("case_id", "")).startswith(f"{split_filter}_")]
            if not items:
                continue
            total = len(items)
            correct = sum(it["score"] for it in items)
            invalid_count = sum(1 for it in items if it["status"] == "invalid")
            scored = {
                **scored,
                "items": items,
                "total": total,
                "correct": correct,
                "invalid_count": invalid_count,
                "accuracy_pct": (100.0 * correct / total) if total > 0 else 0.0,
                "invalid_pct": (100.0 * invalid_count / total) if total > 0 else 0.0,
            }
        if not items:
            continue

        m_slug, m_disp, cond_key = _condition_key_from_run(path, items)
        scored["majority_baseline_pct"] = _compute_majority_baseline(items)
        model_runs[m_slug][cond_key] = scored
        model_names[m_slug] = m_disp

    if not model_runs:
        print(f"No matching records found in {raw_dir} (split={split_filter}).")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Metrics table
    metrics_table: list[dict[str, Any]] = []
    for m_slug in sorted(model_runs.keys()):
        ordered_conds = [c for c in STANDARD_CONDITION_ORDER if c in model_runs[m_slug]]
        extra_conds = sorted(c for c in model_runs[m_slug] if c not in ordered_conds)
        for cond in ordered_conds + extra_conds:
            s = model_runs[m_slug][cond]
            metrics_table.append(
                {
                    "model_slug": m_slug,
                    "model": model_names[m_slug],
                    "condition": cond,
                    "correct": s["correct"],
                    "total": s["total"],
                    "accuracy_pct": round(s["accuracy_pct"], 2),
                    "invalid_count": s["invalid_count"],
                    "invalid_pct": round(s["invalid_pct"], 2),
                    "majority_baseline_pct": round(s["majority_baseline_pct"], 2),
                    "per_label": s["per_label"],
                }
            )

    # Paired case-level transitions
    paired_transitions: dict[str, dict[str, Any]] = {}
    for m_slug, runs in sorted(model_runs.items()):
        comps: dict[str, Any] = {}
        if "en_standard" in runs and "tr_standard" in runs:
            comps["en_vs_tr"] = compute_paired_transitions(
                runs["en_standard"]["items"], runs["tr_standard"]["items"]
            )
        if "tr_standard" in runs and "tr_distractor" in runs:
            comps["tr_vs_tr_distractor"] = compute_paired_transitions(
                runs["tr_standard"]["items"], runs["tr_distractor"]["items"]
            )
        for base_cond in ("en_standard", "tr_standard", "tr_distractor"):
            cot_cond = f"{base_cond}_cot"
            if base_cond in runs and cot_cond in runs:
                comps[f"{base_cond}_vs_cot"] = compute_paired_transitions(
                    runs[base_cond]["items"], runs[cot_cond]["items"]
                )
        paired_transitions[m_slug] = comps

    # Error clustering + row-level scored results export
    error_records: list[dict[str, Any]] = []
    scored_rows: list[dict[str, Any]] = []
    cluster_counts: dict[str, dict[str, int]] = {}
    for m_slug, runs in sorted(model_runs.items()):
        tr_std_map = (
            {it["case_id"]: it for it in runs["tr_standard"]["items"]}
            if "tr_standard" in runs
            else None
        )
        tr_cot_map = (
            {it["case_id"]: it for it in runs["tr_standard_cot"]["items"]}
            if "tr_standard_cot" in runs
            else None
        )
        for cond, s in sorted(runs.items()):
            counts: Counter[str] = Counter()
            ref_map = tr_cot_map if cond == "tr_distractor_cot" else tr_std_map
            for it in s["items"]:
                cluster: str | None = None
                if it["score"] != 1:
                    cluster = classify_error(it, tr_standard_items_by_id=ref_map)
                    counts[cluster] += 1
                    error_records.append(
                        {
                            **it,
                            "model": model_names[m_slug],
                            "condition": cond,
                            "cluster": cluster,
                        }
                    )
                scored_rows.append(
                    {
                        "case_id": it["case_id"],
                        "model": model_names[m_slug],
                        "condition": cond,
                        "language": it["language"],
                        "num_hops": it.get("num_hops"),
                        "gold_code": it["gold_code"],
                        "predicted_code": it["predicted_code"] or "",
                        "status": it["status"],
                        "score": it["score"],
                        "invalid_reason": it.get("invalid_reason") or "",
                        "error_cluster": cluster or "",
                    }
                )
            cluster_counts[f"{model_names[m_slug]} || {cond}"] = dict(counts)

    scored_csv_path = output_dir / "scored_results.csv"
    with scored_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id",
                "model",
                "condition",
                "language",
                "num_hops",
                "gold_code",
                "predicted_code",
                "status",
                "score",
                "invalid_reason",
                "error_cluster",
            ],
        )
        writer.writeheader()
        writer.writerows(scored_rows)

    summary_data = {
        "models": model_names,
        "metrics_table": metrics_table,
        "paired_transitions": paired_transitions,
        "error_cluster_counts": cluster_counts,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_summary_markdown(summary_data, output_dir / "summary.md")
    _write_error_analysis_markdown(error_records, cluster_counts, output_dir / "error_analysis.md")

    _plot_accuracy_by_condition(
        model_runs, model_names, figures_dir / "accuracy_by_condition.png"
    )
    _plot_paired_flips(
        paired_transitions, model_names, figures_dir / "paired_flips.png"
    )
    _plot_confusion_matrices(
        model_runs, model_names, figures_dir / "confusion_matrices.png"
    )

    print(f"Analysis complete. Reports written to {output_dir} and figures to {figures_dir}.")
    return summary_data


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for analyze.py."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Analyze LLM spatial reasoning results.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=root / "results" / "raw_responses",
        help="Directory containing raw model response JSONL files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results",
        help="Directory for summary.json, summary.md, and error_analysis.md.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=root / "figures",
        help="Directory for generated PNG figures.",
    )
    parser.add_argument(
        "--split",
        choices=("pilot", "full"),
        default=None,
        help="Optional split prefix filter ('pilot' or 'full').",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    analyze_results(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        split_filter=args.split,
    )


if __name__ == "__main__":
    main()
