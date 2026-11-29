"""
Plot metrics_over_time.csv from a ZoMBI-Hop MOBO run.

Usage:
    python optimize/plot_metrics.py <csv_path> [--log-x] [--log-y]
    python optimize/plot_metrics.py --needle-values <run_dir> [--out PNG]
    python optimize/plot_metrics.py --penalized-space <run_dir> [--out PNG]

Examples:
    python optimize/plot_metrics.py optimize/runs/mobo_04_06_11_47/trial_2/metrics_over_time.csv
    python optimize/plot_metrics.py optimize/runs/mobo_04_06_11_47/trial_2/metrics_over_time.csv --log-y
    python optimize/plot_metrics.py optimize/runs/mobo_04_06_11_47/trial_2/metrics_over_time.csv --log-x --log-y
    python optimize/plot_metrics.py --needle-values optimize/runs/.../trial_0/run_1

``--needle-values`` writes the standalone needle-value-vs-iteration plot
(``needle_values.png``) from a finished run's CSVs, so it can be backfilled onto
runs that predate it without re-running the optimizer.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import MATCH_RADIUS


def _is_lanes_run(run_dir: str) -> bool:
    """Lanes runs (``lanes_eval.py``) leave ``lanes.json`` beside their CSVs."""
    return os.path.isfile(os.path.join(run_dir, "lanes.json"))


# needles.csv's ``iteration`` column is the run-global line the needle was
# declared on for ZoMBI-Hop (``global_iteration``), but for lanes it is the
# declaring lane's line count WITHIN ITS ACTIVATION (``Lane.lines_act``, ~15-35).
# Read as a global line it piled every lanes declaration into the first few
# dozen lines, so lanes runs take the routes below instead.


def needle_discoveries(run_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """``(iterations, values)`` of each needle, in discovery order, on
    ``metrics_over_time.csv``'s run-global line axis.

    ZoMBI-Hop: ``needles.csv``'s ``iteration``, the exact declaring line — the
    only exact source: ``metrics_over_time.csv``'s ``recent_needle_value`` is
    sampled one iteration late (the payload is captured after the objective call
    that declared the needle), and reading discovery times off where that column
    changes also misses needles whose value repeats.

    Lanes (see note above): the first ``metrics_over_time`` row whose
    ``n_needles`` counts needle k (so one line late), with ``needles.csv``'s
    exact values; a needle past the last row sits on the last row. Empty when
    ``n_needles`` is missing — callers then fall back to the metric columns.
    """
    path = os.path.join(run_dir, "needles.csv")
    if not os.path.isfile(path):
        return np.empty(0), np.empty(0)
    df = pd.read_csv(path)
    if df.empty or "iteration" not in df.columns or "value" not in df.columns:
        return np.empty(0), np.empty(0)
    if not _is_lanes_run(run_dir):
        df = df.dropna(subset=["iteration", "value"]).sort_values("iteration")
        return df["iteration"].to_numpy(dtype=float), df["value"].to_numpy(dtype=float)
    try:
        mot = pd.read_csv(os.path.join(run_dir, "metrics_over_time.csv"),
                          usecols=["iteration", "n_needles"])
    except (OSError, ValueError):
        return np.empty(0), np.empty(0)
    if mot.empty:
        return np.empty(0), np.empty(0)
    counts = mot["n_needles"].to_numpy(dtype=float)
    lines = mot["iteration"].to_numpy(dtype=float)
    its, vals = [], []
    for k, v in enumerate(df["value"].to_numpy(dtype=float)):
        if np.isnan(v):
            continue
        hit = np.flatnonzero(counts >= k + 1)
        its.append(lines[hit[0]] if hit.size else lines[-1])
        vals.append(v)
    return np.asarray(its, dtype=float), np.asarray(vals, dtype=float)


def needle_declaration_samples(run_dir: str) -> np.ndarray:
    """Sample index at which each needle was declared, in discovery order.

    Exact whenever ``needles.csv`` has ``n_points`` (points measured at the
    declaration, recorded by ``DataHandler.add_needle`` since 2026-11-29):
    ``n_points - 1``. Older runs:

    ZoMBI-Hop: a declaration always ends its activation, so it falls on the last
    sample of the activation measured on the declaring line: ``needles.csv``
    gives that line, ``metrics_over_time.csv`` the line's activation, and
    ``points.csv`` the activation's last sample.

    Lanes (``iteration`` is not a global line, see note above; activations also
    interleave in sample order): the needle point belongs to its declaring
    activation, so each needle is matched to its nearest sample in
    ``points.csv`` and declared at that activation's last sample. Agrees with the
    ``n_needles`` timeline within a line or two.

    Empty if a needed file is missing.
    """
    try:
        nd = pd.read_csv(os.path.join(run_dir, "needles.csv"))
        pts = pd.read_csv(os.path.join(run_dir, "points.csv"))
    except (OSError, ValueError):
        return np.empty(0)
    if nd.empty:
        return np.empty(0)
    if "n_points" in nd.columns and nd["n_points"].notna().all():
        return nd["n_points"].to_numpy(dtype=float) - 1.0
    if "activation" not in pts.columns or "sample_idx" not in pts.columns:
        return np.empty(0)
    last_sample = pts.groupby("activation")["sample_idx"].max().to_dict()

    if _is_lanes_run(run_dir):
        meta = {"sample_idx", "Y", "penalized", "activation", "zoom", "iteration"}
        coords = [c for c in nd.columns if c in pts.columns and c not in meta]
        if not coords:
            return np.empty(0)
        P = pts[coords].to_numpy(dtype=float)
        acts = pts["activation"].to_numpy()
        out = []
        for x in nd[coords].to_numpy(dtype=float):
            i = int(np.argmin(np.linalg.norm(P - x, axis=1)))
            out.append(float(last_sample[acts[i]]))
        return np.asarray(out)

    if "iteration" not in nd.columns:
        return np.empty(0)
    try:
        mot = pd.read_csv(os.path.join(run_dir, "metrics_over_time.csv"),
                          usecols=["iteration", "activation"])
    except (OSError, ValueError):
        return np.empty(0)
    act_of_line = dict(zip(mot["iteration"].astype(int), mot["activation"]))
    out = []
    for it in nd["iteration"].dropna().astype(int):
        act = act_of_line.get(it)
        if act is not None and act in last_sample:
            out.append(float(last_sample[act]))
    return np.asarray(out)


def ensemble_true_best(run_dir: str) -> float | None:
    """Noiseless objective value at the landscape's true optima, or None.

    Rebuilt from the run's ``ensemble_config.json`` (which fully determines the
    landscape). Every true optimum of an ``Ensemble`` sits at the same analytic
    peak height, so the max over them is the best value the surface can return.
    Observed Y can still exceed it: ``make_sim_obj`` adds multiplicative output
    noise to each measurement.
    """
    cfg_path = os.path.join(run_dir, "ensemble_config.json")
    if not os.path.isfile(cfg_path):
        return None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from synthetic_data.ensemble import Ensemble
        with open(cfg_path) as f:
            cfg = json.load(f)
        vals = [v for _, v in Ensemble(**cfg).known_maxima]
        return float(max(vals)) if vals else None
    except Exception:
        return None


def best_found_objective(run_dir: str) -> float | None:
    """Best objective value actually observed in the run (max Y over all points)."""
    path = os.path.join(run_dir, "points.csv")
    if not os.path.isfile(path):
        return None
    try:
        y = pd.read_csv(path, usecols=["Y"])["Y"].to_numpy(dtype=float)
    except Exception:
        return None
    return float(np.nanmax(y)) if y.size else None


def plot_needle_values(run_dir: str, save_path: str | None = None, *,
                       true_best: float | None = None,
                       best_found: float | None = None,
                       title: str | None = None) -> str | None:
    """Standalone "most recent needle value" plot with true-best / best-found lines.

    Each needle is drawn at the iteration it was declared on (from ``needles.csv``),
    with a steps-post line carrying its value forward until the next needle — so the
    horizontal run-lengths are the real gaps between discoveries rather than one
    marker per iteration, which made every needle look uniformly spaced.

    ``true_best`` and ``best_found`` default to the ensemble landscape's analytic
    optimum and the run's max observed Y; either can be passed in by a caller that
    already knows them. Returns the written path, or None if there is nothing to
    plot.
    """
    run_dir = os.path.abspath(run_dir)
    save_path = save_path or os.path.join(run_dir, "needle_values.png")
    iters, vals = needle_discoveries(run_dir)

    n_iters = None
    mot = os.path.join(run_dir, "metrics_over_time.csv")
    if os.path.isfile(mot):
        try:
            n_iters = float(pd.read_csv(mot, usecols=["iteration"])["iteration"].max())
        except Exception:
            n_iters = None
    if n_iters is None and iters.size:
        n_iters = float(iters[-1])
    if n_iters is None:
        return None

    if true_best is None:
        true_best = ensemble_true_best(run_dir)
    if best_found is None:
        best_found = best_found_objective(run_dir)

    fig, ax = plt.subplots(figsize=(8, 4))
    if iters.size:
        # Carry each needle's value forward to the next discovery, and out to the
        # last iteration, so the step widths read as time-between-needles.
        step_x = np.concatenate([iters, [n_iters]])
        step_y = np.concatenate([vals, [vals[-1]]])
        ax.plot(step_x, step_y, color="darkorange", lw=1.6, drawstyle="steps-post",
                zorder=3, label="most recent needle value")
        ax.plot(iters, vals, "o", ms=4, color="darkorange", zorder=4,
                label=f"needle found ({len(iters)})")
    else:
        ax.text(0.5, 0.5, "no needles found", ha="center", va="center",
                transform=ax.transAxes, fontsize=10, color="#888888")

    if true_best is not None:
        ax.axhline(true_best, color="seagreen", ls="--", lw=1.4, zorder=2,
                   label=f"true best ({true_best:.4f})")
    if best_found is not None:
        ax.axhline(best_found, color="steelblue", ls=":", lw=1.4, zorder=2,
                   label=f"best found ({best_found:.4f})")

    ax.set_xlim(0, n_iters)
    ax.set_xlabel("Iteration (measured line)")
    ax.set_ylabel("Objective Y")
    ax.set_title(title or "Most Recent Needle Value", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_penalized_space(run_dir: str, save_path: str | None = None, *,
                         title: str | None = None) -> str | None:
    """Percentage of the search space inside a penalty zone, per measured line.

    Reads ``pct_space_penalized`` (any zone) and ``pct_space_penalized_needles``
    (needle zones only) from ``metrics_over_time.csv``; both are Monte Carlo volume
    estimates recorded by ``evaluate.py`` while the run happened, because the zones
    shrink and grow and cannot be rebuilt from the finished run's CSVs. Stacked as
    needle zones + the extra volume only exclusion zones (capped activations)
    cover, so the top edge is the total. Returns None for a run that predates the
    columns.
    """
    run_dir = os.path.abspath(run_dir)
    save_path = save_path or os.path.join(run_dir, "penalized_space.png")
    mot = os.path.join(run_dir, "metrics_over_time.csv")
    if not os.path.isfile(mot):
        return None
    df = pd.read_csv(mot)
    if "pct_space_penalized" not in df.columns or df["pct_space_penalized"].isna().all():
        return None
    df = df.dropna(subset=["pct_space_penalized"])
    it = df["iteration"].to_numpy(dtype=float)
    total = df["pct_space_penalized"].to_numpy(dtype=float)
    needle = df["pct_space_penalized_needles"].to_numpy(dtype=float)
    disc_it, _ = needle_discoveries(run_dir)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.stackplot(it, needle, total - needle, step="post",
                 colors=["steelblue", "darkorange"], alpha=0.75,
                 labels=["needle zones", "exclusion zones (capped activations)"])
    ax.step(it, total, where="post", color="#333333", lw=1.2,
            label=f"total (final {total[-1]:.1f}%)")
    for i, x in enumerate(disc_it):
        ax.axvline(x, color="crimson", ls="--", lw=0.8, alpha=0.5,
                   label=f"needle found ({disc_it.size})" if i == 0 else None)

    ax.set_xlim(0, it[-1])
    ax.set_ylim(0, max(1.0, float(total.max()) * 1.1))
    ax.set_xlabel("Iteration (measured line)")
    ax.set_ylabel("% of simplex penalised")
    ax.set_title(title or "Space Penalised Over Time", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_metrics(csv_path: str, log_x: bool = False, log_y: bool = False,
                 save_path: str | None = None):
    """Plot the time-series metrics from ``metrics_over_time.csv``.

    When ``save_path`` is given the figure is written there (PNG) and closed —
    no interactive window — so callers like ``run_mobo.py`` can generate the plot
    automatically at the end of a trial. Otherwise the figure is shown.
    """
    df = pd.read_csv(csv_path)

    metrics = [
        ("dist_to_needles", "Distance to True Needles", "steelblue", False),
        ("dup_fraction", "Duplicate Sample Fraction", "tomato", False),
        ("avg_pairwise_dist", "Avg Pairwise Needle Distance", "mediumpurple", False),
        ("recent_needle_value", "Most Recent Needle Value", "darkorange", True),
    ]
    metrics = [m for m in metrics if m[0] in df.columns]

    # Iterations on which a needle was actually declared. Marking every row (the
    # old ``marker="o"`` on the whole series) put a dot on all ~600 iterations, so
    # needles read as evenly spaced no matter when they were really found. Prefer
    # needle_discoveries (exact for ZoMBI-Hop; n_needles timeline for lanes);
    # fall back to the rows n_needles grows on, and only then to a value change.
    disc_iters, disc_vals = needle_discoveries(str(Path(csv_path).resolve().parent))
    if disc_iters.size == 0:
        if "n_needles" in df.columns:
            grew = df["n_needles"].diff().fillna(df["n_needles"]) > 0
        else:
            rv = df.get("recent_needle_value")
            grew = rv.notna() & (rv != rv.shift()) if rv is not None else None
        if grew is not None and grew.any():
            disc_iters = df.loc[grew, "iteration"].to_numpy(dtype=float)
            disc_vals = df.loc[grew, "recent_needle_value"].to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle("Hparam Opt Time Series Metrics")

    used = 0
    for ax, (col, label, color, steps) in zip(axes.flat, metrics):
        used += 1
        if steps:
            # Step the value between discoveries; dot ONLY the discovery iterations.
            if disc_iters.size:
                # Drive the step off the recorded discovery iterations too, so the
                # markers sit exactly on their own risers (the CSV column lags them
                # by one iteration, see needle_discoveries).
                last_it = float(df["iteration"].max())
                ax.plot(np.concatenate([disc_iters, [last_it]]),
                        np.concatenate([disc_vals, [disc_vals[-1]]]),
                        color=color, drawstyle="steps-post")
                ax.plot(disc_iters, disc_vals, "o", ms=4, color=color,
                        label=f"needle found ({disc_iters.size})")
                ax.legend(fontsize=7, loc="lower right")
            else:
                ax.plot(df["iteration"], df[col], color=color, drawstyle="steps-post")
        else:
            ax.plot(df["iteration"], df[col], color=color)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, alpha=0.3)

    has_comp = "pct_matched_comp" in df.columns or "pct_matched" in df.columns
    if has_comp and used < len(axes.flat):
        pct_axes = axes.flat[used]
        if "pct_matched_comp" in df.columns:
            pct_axes.plot(df["iteration"], df["pct_matched_comp"],
                          color="seagreen", label=f"comp ≤ {MATCH_RADIUS}")
        elif "pct_matched" in df.columns:
            pct_axes.plot(df["iteration"], df["pct_matched"],
                          color="seagreen", label=f"comp ≤ {MATCH_RADIUS} (legacy)")
        pct_axes.set_xlabel("Iteration")
        pct_axes.set_ylabel("Pct matched")
        pct_axes.set_title("Pct Needles Matching True Optimum")
        pct_axes.legend(fontsize=8)
        pct_axes.grid(True, alpha=0.3)
        if log_x:
            pct_axes.set_xscale("log")
        if log_y:
            pct_axes.set_yscale("log")
        used += 1

    for ax in axes.flat[used:]:
        ax.axis("off")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot metrics_over_time.csv")
    parser.add_argument("csv_path", help="Path to metrics_over_time.csv, or a run "
                                         "directory with --needle-values")
    parser.add_argument("--log-x", action="store_true", help="Log scale on x-axis")
    parser.add_argument("--log-y", action="store_true", help="Log scale on y-axis")
    parser.add_argument("--needle-values", action="store_true",
                        help="write needle_values.png for the given run directory")
    parser.add_argument("--penalized-space", action="store_true",
                        help="write penalized_space.png for the given run directory")
    parser.add_argument("--out", default=None,
                        help="output PNG (with --needle-values / --penalized-space)")
    args = parser.parse_args()
    if args.penalized_space:
        out = plot_penalized_space(args.csv_path, args.out)
        print(out or "nothing to plot (run predates pct_space_penalized)")
    elif args.needle_values:
        out = plot_needle_values(args.csv_path, args.out)
        print(out or "nothing to plot")
    else:
        plot_metrics(args.csv_path, log_x=args.log_x, log_y=args.log_y)
