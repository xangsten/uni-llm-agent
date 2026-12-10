"""Render publication figures from data/study/metrics.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures"
COLORS = ("#20639B", "#D48428")


def draw(ax, labels, first, second, legends, title):
    x = range(len(labels))
    for offset, values, label, color in zip((-.19, .19), (first, second), legends, COLORS):
        bars = ax.bar([i + offset for i in x], values, width=.33, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.1%}".replace(".", ",") for v in values], padding=3, fontsize=9)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.14)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title, loc="left")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=2)


def main():
    report = json.loads((ROOT / "data/study/metrics.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), layout="constrained")
    strategies = ("bm25", "e5", "hybrid")
    retrieval = report["retrieval_quality"]
    draw(axes[0], ["BM25", "E5", "RRF"],
         *[[retrieval[paper][mode]["recall@8"]["micro"]["value"] for mode in strategies]
           for paper in ("P023", "P050")],
         ["P023", "P050"], "Поиск · micro Recall@8")
    configs = ("baseline_bm25", "baseline_e5", "baseline_hybrid", "agent_without_search", "agent_with_search")
    quality = report["prediction_quality"]["all"]
    draw(axes[1], ["BM25\nbaseline", "E5\nbaseline", "RRF\nbaseline", "Critic", "Critic +\nпоиск"],
         *[[quality[name][metric]["value"] for name in configs]
           for metric in ("evidence_micro_f1", "verdict_accuracy")],
         ["Evidence F1", "Verdict accuracy"], "Разметка · 12 утверждений")
    fig.savefig(OUT / "quality.png", dpi=180, facecolor="white")
    plt.close(fig)

    study = report["robustness"]
    transforms = ("claim_paraphrase", "article_format")
    title = "Устойчивость · 8 пар на преобразование"
    if study["status"] == "provisional":
        title += " · предварительно"
    fig, ax = plt.subplots(figsize=(7.8, 4.1), layout="constrained")
    draw(ax, ["Перефразирование", "Форматирование"],
         *[[study["metrics"][kind][metric]["value"] for kind in transforms]
           for metric in ("verdict_stability", "evidence_stability")],
         ["Неизменный вердикт", "Тот же набор evidence"], title)
    fig.savefig(OUT / "robustness.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
