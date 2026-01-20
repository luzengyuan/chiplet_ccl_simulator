# plot_core_behavior.py
#
# Plot per-core (chiplet-as-core) behavior timeline from chiplet_behavior.csv.
# This is a cleaned-up, "refer-to chiplet_behavior_plot.py" style script:
# - takes CSV filename from command line
# - outputs a PNG
# - shows sync wait clearly (sync bars span arrival->release; wait_ns is annotated)
#
# Usage:
#   python plot_core_behavior.py --csv /mnt/data/chiplet_behavior.csv
#   python plot_core_behavior.py --csv /mnt/data/chiplet_behavior.csv --out core_timeline.png
#   python plot_core_behavior.py --csv /mnt/data/chiplet_behavior.csv --out core_timeline.png --title "TP4 Prefill"
#
# Expected CSV columns (your simulator format):
#   core_id, op_index, op, start_ns, end_ns, latency_ns, wait_ns, in0_size, in1_size, out_size, sync_id
#
# Notes:
# - If your CSV uses different time column names, add them to TIME_COLS_CANDIDATES.

from __future__ import annotations

import argparse
import os
from typing import Tuple, Dict

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


TIME_COLS_CANDIDATES = [
    ("start_ns", "end_ns"),
    ("start_t", "end_t"),
    ("start_time", "end_time"),
]


def pick_time_cols(df: pd.DataFrame) -> Tuple[str, str]:
    for s, e in TIME_COLS_CANDIDATES:
        if s in df.columns and e in df.columns:
            return s, e
    raise ValueError(
        f"Cannot find time columns. Tried {TIME_COLS_CANDIDATES}. "
        f"Found columns: {list(df.columns)}"
    )


def normalize_op_name(op: str) -> str:
    op = (op or "").strip().lower()
    # Map common variants to a few buckets for coloring
    if op.startswith("ccl"):
        return "ccl"
    if op.startswith("matmul") or op.startswith("gemm"):
        return "matmul"
    if op.startswith("load") or op.startswith("dma_rd") or op.startswith("read"):
        return "load"
    if op.startswith("store") or op.startswith("dma_wr") or op.startswith("write"):
        return "store"
    if op.startswith("softmax"):
        return "softmax"
    if op.startswith("sync") or op.startswith("barrier") or op.startswith("allreduce"):
        return "sync"
    if op == "":
        return "unknown"
    return op


def make_label(row: pd.Series) -> str:
    op = str(row.get("op", "op"))
    op_norm = normalize_op_name(op)

    if op_norm == "sync":
        sid = row.get("sync_id", "")
        if pd.notna(sid) and str(sid).strip() != "":
            try:
                sid_i = int(float(sid))
                return f"sync[{sid_i}]"
            except Exception:
                return f"sync[{sid}]"
        return "sync"

    # For other ops, keep it short but informative
    # If sizes exist, append compact "(in0,in1,out)".
    in0 = row.get("in0_size", "")
    in1 = row.get("in1_size", "")
    out = row.get("out_size", "")
    if any(pd.notna(x) and str(x).strip() != "" for x in [in0, in1, out]):
        return f"{op} ({in0},{in1},{out})"
    return op


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to chiplet_behavior.csv")
    ap.add_argument("--out", default="", help="Output PNG path (default: <csvbase>_timeline.png)")
    ap.add_argument("--title", default="Core behavior timeline", help="Plot title")
    ap.add_argument("--time_unit", default="ns", help="X-axis unit label")
    ap.add_argument("--min_bar", type=float, default=0.15, help="Minimum visible bar width for 0-duration ops")
    ap.add_argument("--no_show", action="store_true", help="Do not open an interactive window (still saves PNG)")
    ap.add_argument("--label", action="store_true", help="Draw text labels on bars (can be cluttered)")
    ap.add_argument("--annotate_sync_wait", action="store_true", help="Annotate sync wait_ns on sync bars")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # Basic validation
    if "core_id" not in df.columns or "op" not in df.columns:
        raise ValueError(f"CSV must contain at least core_id and op. Columns: {list(df.columns)}")

    start_col, end_col = pick_time_cols(df)

    # Stable ordering
    sort_cols = ["core_id", start_col]
    if "op_index" in df.columns:
        sort_cols.append("op_index")
    df = df.sort_values(sort_cols).reset_index(drop=True)

    cores = sorted(df["core_id"].astype(int).unique().tolist())

    # Color scheme (op buckets)
    # Keep it simple and readable.
    colors: Dict[str, str] = {
        "ccl": "tab:blue",
        "load": "tab:blue",
        "store": "tab:orange",
        "matmul": "tab:green",
        "softmax": "tab:purple",
        "sync": "tab:gray",
        "compute": "tab:green",
        "unknown": "red",
    }

    # Figure sizing
    fig_h = max(4.5, 0.85 * len(cores) + 1.5)
    fig, ax = plt.subplots(figsize=(15, fig_h))

    bar_h = 0.35

    # Draw bars
    for _, r in df.iterrows():
        core = int(r["core_id"])
        start = float(r[start_col])
        end = float(r[end_col])
        dur = max(0.0, end - start)
        visible_dur = dur if dur > 0 else args.min_bar

        op_raw = str(r.get("op", "unknown"))
        op_bucket = normalize_op_name(op_raw)
        color = colors.get(op_bucket, "gray")

        ax.barh(
            y=core,
            width=visible_dur,
            left=start,
            height=bar_h,
            color=color,
            edgecolor="black",
            linewidth=0.6,
        )

        # Optional labels
        if args.label:
            label = make_label(r)
            ax.text(
                start + max(0.05, visible_dur * 0.03),
                core,
                label,
                va="center",
                ha="left",
                fontsize=7.5,
                clip_on=True,
            )

        # Optional sync wait annotation
        if args.annotate_sync_wait and op_bucket == "sync" and "wait_ns" in df.columns:
            try:
                wait = float(r.get("wait_ns", 0.0))
            except Exception:
                wait = 0.0
            if wait > 0:
                ax.text(
                    start + visible_dur * 0.55,
                    core + bar_h * 0.55,
                    f"wait {wait:.2f}",
                    va="bottom",
                    ha="center",
                    fontsize=7,
                    clip_on=True,
                )

    # Axes formatting
    ax.set_yticks(cores)

    # If an extra lane exists for a shared interface, label it "Interface".
    # Heuristic: if the max core_id lane contains CCL ops, treat it as interface.
    max_id = max(cores) if cores else None
    ccl_lanes = set(
        df.loc[df["op"].astype(str).str.lower().str.contains("ccl"), "core_id"]
        .astype(int)
        .tolist()
    )

    ylabels = []
    for c in cores:
        if max_id is not None and c == max_id and c in ccl_lanes and len(ccl_lanes) >= 1:
            ylabels.append("Interface")
        else:
            ylabels.append(f"Core {c}")
    ax.set_yticklabels(ylabels)
    ax.set_xlabel(f"Time ({args.time_unit})")
    ax.set_ylabel("Core ID")
    ax.set_title(args.title)
    
    # No grid (matches your preference)
    ax.grid(False)

    # "Color table" of op types shown at the top of the figure.
    # Only include buckets that actually appear in the CSV.
    present = set(normalize_op_name(str(x)) for x in df["op"].tolist())
    legend_handles = []
    for k in ["load", "ccl", "matmul", "softmax", "store", "sync", "unknown"]:
        if k in present:
            legend_handles.append(Patch(facecolor=colors.get(k, "gray"), edgecolor="black", label=k))
    if legend_handles:
        # Put the color table above the plot area.
        # Using fig.legend keeps it aligned across both cores + interface.
        fig.legend(
            handles=legend_handles,
            labels=[h.get_label() for h in legend_handles],
            loc="upper center",
            #bbox_to_anchor=(0.5, 1.12),   # << move higher than title
            ncol=len(legend_handles),
            #ncol=min(len(legend_handles), 7),
            frameon=False,
            #frameon=True,
            title="Op type",
            bbox_to_anchor=(0.5, 0.995),
        )
        # Reserve space for the top legend so it doesn't overlap the axes.
        fig.subplots_adjust(top=0.88)

    # X-limits with padding
    xmin = float(df[start_col].min())
    xmax = float(df[end_col].max())
    span = xmax - xmin
    pad = max(1.0, 0.02 * span) if span > 0 else 1.0
    ax.set_xlim(xmin - pad, xmax + pad)

    plt.tight_layout()

    if args.out.strip():
        out_png = args.out
    else:
        base = os.path.splitext(os.path.basename(args.csv))[0]
        out_png = f"{base}_timeline.png"

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved plot to: {out_png}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()


def run_plot() -> None:
    """Backward-compatible entrypoint used by multicore_simulator.py."""
    main()
