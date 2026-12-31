"""Regenerate the README comparison charts from the frozen evaluation scores."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation/test/incident_final_test_scores.json"
ASSETS = ROOT / "assets"
ARMS = ("zero_shot_flan", "fine_tuned_flan", "concise_qwen")
LABELS = ("Zero-shot FLAN-T5-small", "Fine-tuned FLAN-T5-small", "Concise Qwen3-4B")
COLORS = ("#94a3b8", "#64748b", "#146b86")
INK = "#182735"
MUTED = "#526273"


def style(ax, max_value, ticks):
    ax.set_xlim(0, max_value * 1.18)
    ax.set_xticks(ticks)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3e9", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, colors=MUTED, labelsize=10, pad=6)
    ax.set_ylim(2.6, -0.6)


def label_bars(ax, values, labels, max_value, colors):
    bars = ax.barh(range(len(values)), values, height=0.44, color=colors, zorder=3)
    for bar, value, label in zip(bars, values, labels):
        ax.text(value + max_value * 0.025, bar.get_y() + bar.get_height() / 2,
                label, va="center", ha="left", color=INK, fontsize=12,
                fontweight="semibold", clip_on=False)


def main():
    source = json.loads(RESULTS.read_text(encoding="utf-8"))
    summary = source["summary"]
    rows = [summary[name] for name in ARMS]
    n = rows[0]["rows"]
    assert all(row["rows"] == n for row in rows)
    quality = [row["mean_total_out_of_10"] for row in rows]
    complete = [round(row["automated_metrics"]["overall"]["complete_sections"] * n)
                for row in rows]
    rouge = [row["automated_metrics"]["overall"]["rougeL"] for row in rows]
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white",
                         "axes.facecolor": "white", "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.1), sharey=True)
    fig.subplots_adjust(left=0.218, right=0.985, top=0.79, bottom=0.21, wspace=0.28)
    specs = [
        ("Factual quality", "Mean rubric score / 10", quality,
         [f"{value:.2f}" for value in quality], 10, [0, 5, 10]),
        ("Report completeness", f"Complete reports / {n}", complete,
         [f"{value}/{n}" for value in complete], n, [0, n / 2, n]),
        ("Lexical overlap", "ROUGE-L F1", rouge,
         [f"{value:.4f}" for value in rouge], 1, [0, 0.5, 1]),
    ]
    for ax, (title, subtitle, values, labels, maximum, ticks) in zip(axes, specs):
        style(ax, maximum, ticks)
        label_bars(ax, values, labels, maximum, COLORS)
        ax.set_title(title, loc="left", fontsize=13.5, fontweight="bold", pad=22)
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, va="bottom",
                color=MUTED, fontsize=10.5)
        ax.set_yticks(range(3), labels=LABELS)
    axes[0].tick_params(axis="y", labelsize=10.8, labelcolor=INK, pad=10)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    fig.savefig(ASSETS / "model_comparison.png", dpi=180, facecolor="white")
    plt.close(fig)

    by_config = summary["concise_qwen"]["configuration_mean_out_of_10"]
    configs = ("base", "V1", "V2")
    values = [by_config[key] for key in configs]
    fig, ax = plt.subplots(figsize=(7.8, 2.65))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.78, bottom=0.23)
    style(ax, 10, [0, 2, 4, 6, 8, 10])
    label_bars(ax, values, [f"{value:.2f}" for value in values], 10,
               (COLORS[2], COLORS[2], "#a46b3c"))
    ax.set_yticks(range(3), ["Base", "V1", "V2"])
    ax.tick_params(axis="y", labelsize=12, labelcolor=INK, pad=15)
    ax.set_title("Qwen factual quality", loc="left", fontsize=14, fontweight="bold", pad=23)
    ax.text(0, 1.025, "Mean rubric score / 10 · 10 examples per configuration",
            transform=ax.transAxes, va="bottom", color=MUTED, fontsize=10.5)
    fig.savefig(ASSETS / "qwen_configurations.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
