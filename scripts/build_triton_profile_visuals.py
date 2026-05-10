from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROFILE_CSV = ROOT / "docs" / "triton_profile_pass3.csv"
VIS_DIR = ROOT / "docs" / "visuals"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _case_label(row: dict[str, str]) -> str:
    return f"{row['route_dist']}\nN={int(float(row['n']))},K={int(float(row['k']))}"


def chart_split_vs_fused(rows: list[dict[str, str]]) -> Path:
    labels = [_case_label(r) for r in rows]
    split = [_float(r, "route_map_split_ms") for r in rows]
    fused = [_float(r, "route_map_fused_ms") for r in rows]
    gains = [
        (s - f) * 100.0 / s if s > 0 else 0.0
        for s, f in zip(split, fused)
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width / 2, split, width, label="split map", color="#4e79a7")
    b2 = ax.bar(x + width / 2, fused, width, label="fused rank+slot+perm", color="#1b9e77")

    ax.set_title("Route-Map Stage: Split vs Fused Triton Kernel")
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for idx, gain in enumerate(gains):
        y = max(split[idx], fused[idx]) + 0.01
        ax.text(x[idx], y, f"{gain:.1f}% faster", ha="center", va="bottom", fontsize=9)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    out = VIS_DIR / "05_triton_route_map_split_vs_fused.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def chart_schedule_hotspots(rows: list[dict[str, str]]) -> Path:
    labels = [_case_label(r) for r in rows]
    histogram = np.array([_float(r, "histogram_ms") for r in rows])
    scan = np.array([_float(r, "scan_ms") for r in rows])
    rank = np.array([_float(r, "rank_ms") for r in rows])
    slot = np.array([_float(r, "slot_ms") for r in rows])
    perm = np.array([_float(r, "perm_from_slots_ms") for r in rows])
    sorted_routes = np.array([_float(r, "sorted_routes_ms") for r in rows])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x, histogram, label="histogram", color="#4e79a7")
    ax.bar(x, scan, bottom=histogram, label="scan", color="#f28e2b")
    ax.bar(x, rank, bottom=histogram + scan, label="rank", color="#e15759")
    ax.bar(x, slot, bottom=histogram + scan + rank, label="slot", color="#76b7b2")
    ax.bar(x, perm, bottom=histogram + scan + rank + slot, label="perm", color="#59a14f")
    ax.bar(
        x,
        sorted_routes,
        bottom=histogram + scan + rank + slot + perm,
        label="sorted_routes",
        color="#edc949",
    )

    ax.set_title("Schedule Hotspot Composition (Triton Path)")
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    out = VIS_DIR / "06_triton_schedule_hotspots.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def chart_end_to_end(rows: list[dict[str, str]]) -> Path:
    labels = [_case_label(r) for r in rows]
    schedule = [_float(r, "schedule_core_ms") for r in rows]
    pack = [_float(r, "pack_ms") for r in rows]
    unpack = [_float(r, "unpack_ms") for r in rows]
    routed = [_float(r, "routed_with_unpack_ms") for r in rows]

    x = np.arange(len(labels))
    width = 0.28

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width, schedule, width, label="schedule_core", color="#4e79a7")
    ax.bar(x, pack, width, label="pack", color="#59a14f")
    ax.bar(x + width, unpack, width, label="unpack", color="#e15759")

    ax2 = ax.twinx()
    ax2.plot(x, routed, color="#222222", marker="o", linewidth=2, label="routed_with_unpack")

    ax.set_title("End-to-End Triton Transport Stages")
    ax.set_ylabel("Stage latency (ms)")
    ax2.set_ylabel("Routed latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

    out = VIS_DIR / "07_triton_end_to_end_stages.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def write_markdown(charts: list[Path]) -> Path:
    content = [
        "# Triton Profile Visuals (Pass 3)",
        "",
        "Source data:",
        "- `docs/triton_profile_pass3.csv`",
        "",
        "Regenerate with:",
        "```bash",
        "python scripts/profile_triton_scan.py",
        "python scripts/build_triton_profile_visuals.py",
        "```",
        "",
        "## Route Map Split vs Fused",
        f"![Route Map Split vs Fused]({charts[0].as_posix()})",
        "",
        "## Schedule Hotspot Composition",
        f"![Schedule Hotspots]({charts[1].as_posix()})",
        "",
        "## End-to-End Stage Balance",
        f"![End-to-End Stages]({charts[2].as_posix()})",
        "",
    ]
    out = ROOT / "docs" / "TRITON_PROFILE_VISUALS.md"
    out.write_text("\n".join(content), encoding="utf-8")
    return out


def main() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    rows = _read_csv(PROFILE_CSV)
    charts = [
        chart_split_vs_fused(rows),
        chart_schedule_hotspots(rows),
        chart_end_to_end(rows),
    ]
    doc = write_markdown(charts)
    for chart in charts:
        print(f"Wrote {chart}")
    print(f"Wrote {doc}")


if __name__ == "__main__":
    main()
