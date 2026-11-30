#!/usr/bin/env python3
"""Generate comparison plots for the 6-phase vLLM Qwen3.5-4B benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"
RESULTS_DIR = BENCHMARKS_DIR / "results"
PLOTS_DIR = BENCHMARKS_DIR / "plots"

PHASES: list[tuple[str, str]] = [
    ("phase1_naive_baseline", "P1: Baseline\n(AWQ Eager\nFlashAttn)"),
    ("phase2_kv_fp8_prefix_chunked", "P2: FP8 KV+\nPrefix+Chunk\n(Triton Eager)"),
    ("phase3_fp8_mtp_spec", "P3: Native FP8\n+ MTP Spec\n(Triton Graph)"),
    ("phase4_cpu_kv_offload", "P4: CPU KV\nOffload 2G\n(Triton Graph)"),
    ("phase5a_awq_marlin_compile", "P5A: AWQ\nMarlin+Graph\n(Triton)"),
    ("phase5b_flashinfer", "P5B: AWQ\nMarlin+Graph\n(FlashInfer)"),
]


@dataclass
class PlotPhaseData:
    phase_id: str
    short_label: str
    status: str
    peak_vram_mb: float | None
    output_throughput: float | None
    total_token_throughput: float | None
    mean_ttft_ms: float | None
    p99_ttft_ms: float | None
    mean_tpot_ms: float | None
    p99_tpot_ms: float | None
    p99_itl_ms: float | None
    latencies: list[float]


def load_all() -> list[PlotPhaseData]:
    items: list[PlotPhaseData] = []
    for pid, label in PHASES:
        res_path = RESULTS_DIR / f"{pid}.json"
        meta_path = RESULTS_DIR / f"{pid}_meta.json"
        res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        status = str(meta.get("status", "SUCCESS" if res else "MISSING"))
        lat_raw = res.get("latencies", [])
        latencies = [float(x) for x in lat_raw] if isinstance(lat_raw, list) else []

        def _num(d: dict, key: str) -> float | None:
            v = d.get(key)
            return float(v) if isinstance(v, (int, float)) else None

        items.append(
            PlotPhaseData(
                phase_id=pid,
                short_label=label,
                status=status,
                peak_vram_mb=_num(meta, "peak_vram_mb"),
                output_throughput=_num(res, "output_throughput"),
                total_token_throughput=_num(res, "total_token_throughput"),
                mean_ttft_ms=_num(res, "mean_ttft_ms"),
                p99_ttft_ms=_num(res, "p99_ttft_ms"),
                mean_tpot_ms=_num(res, "mean_tpot_ms"),
                p99_tpot_ms=_num(res, "p99_tpot_ms"),
                p99_itl_ms=_num(res, "p99_itl_ms"),
                latencies=latencies,
            )
        )
    return items


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    if out_path.exists():
        out_path.unlink()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_throughput_and_vram(data: list[PlotPhaseData]) -> Path:
    ok = [d for d in data if d.output_throughput is not None]
    labels = [d.short_label for d in ok]
    x = np.arange(len(ok))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=200)
    fig.suptitle(
        "Qwen3.5-4B on RTX 4060 8GB (WSL2): Throughput & Peak VRAM",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Left: Output Throughput & Total Token Throughput
    out_tp = [d.output_throughput or 0.0 for d in ok]
    tot_tp = [d.total_token_throughput or 0.0 for d in ok]
    ax1_r = ax1.twinx()

    b1 = ax1.bar(x - width / 2, out_tp, width, label="Output Throughput (tok/s)", color="#2563eb", zorder=3)
    b2 = ax1_r.bar(x + width / 2, tot_tp, width, label="Total Throughput (tok/s)", color="#0ea5e9", alpha=0.75, zorder=3)

    ax1.set_title("Serving Throughput (20 prompts, concurrency=2)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Output Throughput (tok/s)", color="#1d4ed8", fontweight="bold")
    ax1_r.set_ylabel("Total Token Throughput (tok/s)", color="#0284c7", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, max(out_tp, default=80) * 1.25)
    ax1_r.set_ylim(0, max(tot_tp, default=400) * 1.25)
    _style_ax(ax1)
    ax1_r.spines["top"].set_visible(False)

    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e3a8a", xytext=(0, 3), textcoords="offset points")
    for bar in b2:
        h = bar.get_height()
        ax1_r.annotate(f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8, color="#0369a1", xytext=(0, 3), textcoords="offset points")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, frameon=True)

    # Right: Peak VRAM
    vram_vals = [d.peak_vram_mb or 0.0 for d in ok]
    colors = ["#475569" if v < 6500 else ("#059669" if v < 6800 else "#d97706") for v in vram_vals]
    b3 = ax2.bar(x, vram_vals, width=0.52, color=colors, zorder=3)
    ax2.axhline(8188, color="#dc2626", linestyle="--", linewidth=1.4, label="Total GPU VRAM (8188 MB)", zorder=4)
    ax2.axhline(7045, color="#f59e0b", linestyle="-.", linewidth=1.4, label="WSL2 Free Budget (7045 MB / 6.88 GiB)", zorder=4)
    ax2.set_title("Peak VRAM Usage (nvidia-smi 1s polling)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Peak VRAM (MB)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 8800)
    _style_ax(ax2)

    for bar in b3:
        h = bar.get_height()
        ax2.annotate(f"{int(h)} MB", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, fontweight="bold", xytext=(0, 3), textcoords="offset points")

    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, PLOTS_DIR / "throughput_and_vram.png")


def plot_latencies(data: list[PlotPhaseData]) -> Path:
    ok = [d for d in data if d.mean_ttft_ms is not None]
    labels = [d.short_label for d in ok]
    x = np.arange(len(ok))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=200)
    fig.suptitle(
        "TTFT & Token Generation Latency Comparison (Lower is Better)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Left: Mean TTFT & P99 TTFT
    w1 = 0.36
    mean_ttft = [d.mean_ttft_ms or 0.0 for d in ok]
    p99_ttft = [d.p99_ttft_ms or 0.0 for d in ok]
    b1 = ax1.bar(x - w1 / 2, mean_ttft, w1, label="Mean TTFT (ms)", color="#6366f1", zorder=3)
    b2 = ax1.bar(x + w1 / 2, p99_ttft, w1, label="P99 TTFT (ms)", color="#f43f5e", zorder=3)
    ax1.set_title("Time to First Token (TTFT)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Latency (ms)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, max(p99_ttft, default=1000) * 1.22)
    _style_ax(ax1)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7.8, xytext=(0, 3), textcoords="offset points")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Right: Mean TPOT, P99 TPOT, P99 ITL
    w2 = 0.25
    mean_tpot = [d.mean_tpot_ms or 0.0 for d in ok]
    p99_tpot = [d.p99_tpot_ms or 0.0 for d in ok]
    p99_itl = [d.p99_itl_ms or 0.0 for d in ok]
    c1 = ax2.bar(x - w2, mean_tpot, w2, label="Mean TPOT / ITL (ms)", color="#10b981", zorder=3)
    c2 = ax2.bar(x, p99_tpot, w2, label="P99 TPOT (ms)", color="#0284c7", zorder=3)
    c3 = ax2.bar(x + w2, p99_itl, w2, label="P99 ITL (ms)", color="#f59e0b", zorder=3)
    ax2.set_title("Time Per Output Token (TPOT) & Inter-Token Latency (ITL)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Latency (ms/token)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, max(p99_itl + p99_tpot, default=40) * 1.24)
    _style_ax(ax2)
    for bar in list(c1) + list(c2) + list(c3):
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5, xytext=(0, 3), textcoords="offset points")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, PLOTS_DIR / "ttft_tpot_itl_latency.png")


def plot_relative_speedup(data: list[PlotPhaseData]) -> Path:
    baseline = data[0]
    others = [d for d in data[1:] if d.output_throughput is not None]
    labels = [d.short_label.replace("\n", " ") for d in others]

    def _imp(curr: float | None, base: float | None, higher_better: bool) -> float:
        if curr is None or base is None or base == 0:
            return 0.0
        pct = ((curr - base) / base) * 100.0
        return pct if higher_better else -pct

    metrics = [
        ("Output Throughput", [ _imp(d.output_throughput, baseline.output_throughput, True) for d in others ]),
        ("Mean TTFT Reduction", [ _imp(d.mean_ttft_ms, baseline.mean_ttft_ms, False) for d in others ]),
        ("P99 TTFT Reduction", [ _imp(d.p99_ttft_ms, baseline.p99_ttft_ms, False) for d in others ]),
        ("Mean TPOT Reduction", [ _imp(d.mean_tpot_ms, baseline.mean_tpot_ms, False) for d in others ]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0), dpi=200)
    fig.suptitle(
        "Performance Improvement vs Phase 1 Naive Baseline (+% = Better / Faster, -% = Slower)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    y = np.arange(len(others))
    for ax, (title, vals) in zip(axes.flat, metrics):
        colors = ["#16a34a" if v >= 0 else "#dc2626" for v in vals]
        bars = ax.barh(y, vals, color=colors, height=0.58, zorder=3)
        ax.axvline(0, color="#1e293b", linewidth=1.1, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Improvement vs Phase 1 (%)")
        ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        min_v, max_v = min(vals, default=-10), max(vals, default=10)
        span = max(abs(min_v), abs(max_v), 15.0)
        ax.set_xlim(-span * 1.42, span * 1.32)

        for bar in bars:
            w = bar.get_width()
            ha = "left" if w >= 0 else "right"
            offset = 4 if w >= 0 else -4
            sign = "+" if w >= 0 else ""
            ax.annotate(
                f"{sign}{w:.1f}%",
                (w, bar.get_y() + bar.get_height() / 2),
                ha=ha,
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#14532d" if w >= 0 else "#7f1d1d",
                xytext=(offset, 0),
                textcoords="offset points",
            )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, PLOTS_DIR / "relative_speedup_vs_phase1.png")


def plot_request_latency_distribution(data: list[PlotPhaseData]) -> Path:
    ok = [d for d in data if d.latencies]
    labels = [d.short_label for d in ok]
    series = [d.latencies for d in ok]

    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=200)
    bp = ax.boxplot(
        series,
        tick_labels=labels,
        patch_artist=True,
        widths=0.45,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 2.0},
        whiskerprops={"color": "#475569", "linewidth": 1.2},
        capprops={"color": "#475569", "linewidth": 1.2},
    )
    palette = ["#94a3b8", "#38bdf8", "#a78bfa", "#fbbf24", "#34d399", "#2dd4bf"]
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor("#334155")

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(series, start=1):
        jitter = rng.normal(0, 0.045, size=len(vals))
        ax.scatter(
            np.full(len(vals), idx) + jitter,
            vals,
            color="#0f172a",
            alpha=0.7,
            s=22,
            zorder=4,
        )
        med = float(np.median(vals))
        std = float(np.std(vals))
        ax.annotate(
            f"med {med:.2f}s\nstd {std:.2f}s",
            (idx, max(vals)),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 5),
            textcoords="offset points",
        )

    ax.set_title(
        "Per-Request End-to-End Latency Distribution (20 Prompts, 1024 In -> 256 Out, Concurrency=2)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_ylabel("Request Latency (seconds)", fontweight="bold")
    all_vals = [v for s in series for v in s]
    ax.set_ylim(min(all_vals, default=5) * 0.88, max(all_vals, default=12) * 1.12)
    _style_ax(ax)

    fig.tight_layout()
    return _save_fig(fig, PLOTS_DIR / "request_latency_distribution.png")


def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all()
    outputs = [
        plot_throughput_and_vram(data),
        plot_latencies(data),
        plot_relative_speedup(data),
        plot_request_latency_distribution(data),
    ]
    for path in outputs:
        print(f"Generated {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
