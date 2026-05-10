from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
AVG_CSV = ROOT / "docs" / "benchmark_matrix_avg.csv"
SNAPSHOT_CSV = ROOT / "docs" / "benchmark_snapshot.csv"
VIS_DIR = ROOT / "docs" / "visuals"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _ensure_vis_dir() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)


def _case_label(case_name: str) -> str:
    parts = case_name.replace("_with_unpack", "").replace("_no_unpack", "").split("_")
    return "\n".join(
        [
            parts[0],
            "_".join(parts[1:3]) if len(parts) >= 3 else "_".join(parts[1:]),
            "_".join(parts[3:]) if len(parts) >= 4 else "",
        ]
    ).strip()


def chart_routed_mean(avg_rows: list[dict[str, str]]) -> Path:
    cases = [_case_label(r["case"]) for r in avg_rows]
    means = [_float(r, "routed_mean_ms") for r in avg_rows]
    colors = ["#2f5597" if r["backend"] == "torch_sort" else "#1b9e77" for r in avg_rows]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(cases)), means, color=colors)
    ax.set_title("Routed Mean Latency by Matrix Case (Lower is Better)")
    ax.set_ylabel("Routed Mean Latency (ms)")
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels(cases, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color="#2f5597", label="torch_sort"),
        plt.Rectangle((0, 0), 1, 1, color="#1b9e77", label="triton_scan"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")

    out = VIS_DIR / "01_routed_mean_by_case.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def chart_apples_to_apples(avg_rows: list[dict[str, str]]) -> Path:
    by_case = {r["case"]: r for r in avg_rows}
    pairs = [
        ("CUDA uniform + unpack", "torch_uniform_with_unpack", "triton_uniform_with_unpack"),
        (
            "CPU near_unique + unpack",
            "torch_cpu_near_unique_with_unpack",
            "triton_cpu_near_unique_with_unpack",
        ),
    ]

    labels = []
    torch_vals = []
    triton_vals = []
    for label, t_case, tr_case in pairs:
        labels.append(label)
        torch_vals.append(_float(by_case[t_case], "routed_mean_ms"))
        triton_vals.append(_float(by_case[tr_case], "routed_mean_ms"))

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width / 2, torch_vals, width, label="torch_sort", color="#2f5597")
    b2 = ax.bar(x + width / 2, triton_vals, width, label="triton_scan", color="#1b9e77")

    ax.set_title("Direct Backend Comparisons (Same Route Distribution)")
    ax.set_ylabel("Routed Mean Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom")

    out = VIS_DIR / "02_apples_to_apples.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def chart_variability(avg_rows: list[dict[str, str]]) -> Path:
    labels = []
    data = []
    colors = []
    for r in avg_rows:
        labels.append(_case_label(r["case"]).replace("\n", " "))
        samples = [float(x) for x in r["routed_samples_ms"].split(";") if x]
        data.append(samples)
        colors.append("#2f5597" if r["backend"] == "torch_sort" else "#1b9e77")
    sample_count = max((len(samples) for samples in data), default=0)

    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanline=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
    for m in bp["medians"]:
        m.set_color("#222")
        m.set_linewidth(1.4)

    ax.set_title(f"Routed Latency Variability ({sample_count} Samples per Case)")
    ax.set_ylabel("Routed Latency (ms)")
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    out = VIS_DIR / "03_variability_boxplot.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def chart_stage_breakdown(snapshot_rows: list[dict[str, str]]) -> Path:
    labels = []
    schedule = []
    pack = []
    payload = []
    unpack = []
    for r in snapshot_rows:
        labels.append(f"{r['backend']}|{r['device']}|{r['route_dist']}|{r['selected_mode']}")
        schedule.append(_float(r, "schedule_ms"))
        pack.append(_float(r, "pack_ms"))
        payload.append(_float(r, "payload_ms"))
        unpack.append(_float(r, "unpack_ms"))

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x, schedule, label="schedule_ms", color="#4e79a7")
    ax.bar(x, pack, bottom=schedule, label="pack_ms", color="#59a14f")
    ax.bar(x, payload, bottom=np.array(schedule) + np.array(pack), label="payload_ms", color="#f28e2b")
    ax.bar(
        x,
        unpack,
        bottom=np.array(schedule) + np.array(pack) + np.array(payload),
        label="unpack_ms",
        color="#e15759",
    )

    ax.set_title("Single-Run Stage Breakdown by Matrix Row")
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    out = VIS_DIR / "04_stage_breakdown_stacked.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def write_visual_markdown(chart_paths: list[Path]) -> Path:
    content = [
        "# Progress Visuals",
        "",
        "These charts are generated from benchmark evidence files:",
        "- `docs/benchmark_matrix_avg.csv`",
        "- `docs/benchmark_snapshot.csv`",
        "",
        "Regenerate with:",
        "```bash",
        "python scripts/build_visuals.py",
        "```",
        "",
        "## Routed Mean by Case",
        f"![Routed Mean by Case]({chart_paths[0].as_posix()})",
        "",
        "## Apples-to-Apples Comparisons",
        f"![Apples to Apples]({chart_paths[1].as_posix()})",
        "",
        "## Variability Across Samples",
        f"![Variability Boxplot]({chart_paths[2].as_posix()})",
        "",
        "## Stage Breakdown (Single-Run Matrix)",
        f"![Stage Breakdown]({chart_paths[3].as_posix()})",
        "",
    ]
    out = ROOT / "docs" / "PROGRESS_VISUALS.md"
    out.write_text("\n".join(content), encoding="utf-8")
    return out


def main() -> None:
    _ensure_vis_dir()
    avg_rows = _read_csv(AVG_CSV)
    snapshot_rows = _read_csv(SNAPSHOT_CSV)

    charts = [
        chart_routed_mean(avg_rows),
        chart_apples_to_apples(avg_rows),
        chart_variability(avg_rows),
        chart_stage_breakdown(snapshot_rows),
    ]
    doc = write_visual_markdown(charts)
    for c in charts:
        print(f"Wrote {c}")
    print(f"Wrote {doc}")


if __name__ == "__main__":
    main()
