"""Interactive (Plotly) lanes convergence plot for a SIMULATED lanes run.

``evaluate.py --optimizer lanes`` (so ``showdown.py --optimizer lanes``, e.g.
``optimize/runs/hparam_showdown``) runs the two-lane engine on a synthetic landscape via
``optimize/lanes_eval.py``. It keeps no ``lanes/`` folder (rows.jsonl, journal, engine
checkpoint), so ``visualization/lanes_timeline.load_lanes_run`` cannot read it; what it has
is evaluate.py's usual artifacts plus ``lanes.json``. This module rebuilds the same
``LanesRun`` from those and draws ``lanes_timeline.draw_lanes_convergence``'s figure in
Plotly, so ``plot_run``'s convergence panel can zoom / pan / hover it:

* **rows** — ``points.csv`` (Y, per-point ``activation`` / ``zoom``, ``penalized``).
* **line boundaries** — ``zones.pt``: lanes_eval saves one zone state per measured line,
  taken before that line is ingested, whose ``n_points`` is therefore the line's first
  sample. The sim's lines are not all ``NOMINAL_LINE_POINTS`` long, so these are what
  make lines (= result packets) exact.
* **lanes** — lanes_eval's driver alternates the rails strictly (``LANES[step % 2]``):
  measured line ``j`` (0-based) is the front lane's when ``j`` is even, the back lane's
  when odd. Activation ids are unique across both lanes.
* **needles** — ``needles.csv`` (the needle's sample, matched exactly, and the line it
  was declared on) and ``lanes.json``'s ``needles`` (same order: lane / act of the dive
  that declared it).
* **dive ends** — a dive ended with a needle when ``lanes.json`` lists one for its act;
  any other dive ended without one, except each lane's last dive, which the run's line
  budget / time limit cut off. The sim records no finer end reason (no event log).

Layout (``lanes_timeline.dive_layout``, reused as is): init rows, then one block per dive
(F# / B# = the front / back lane's #-th activation) in activation order, each block's rows
grouped by SENT zoom; each line drawn with its higher-Y end last. Marks as the matplotlib
plot: zoom bands, lane-coloured block rules, running best reset per dive (grey dashed when
the dive ended without a needle, dotted when cut off), measured top-m bar per (dive, zoom)
(red when it dips more than ``DIP_EPS`` below the previous zoom), numbered needle stars
leashed to the diamond where they were declared, and the dive strip above the axes (its
labels hide themselves when a block is too narrow, and come back on zoom).

``n_shown`` (plot_run's time slider) draws the state once the first ``n_shown`` samples
were measured, inside the FULL run's frame: every point keeps its display position, and a
dive that has not finished by then is drawn as running.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visualization.lanes_timeline import (DIP_C, DIP_EPS, GATE_COLOR, INIT_C, LANE_C, LANE_EDGE,
                                          LANE_TXT, LANES, LEVEL_C, NO_NEEDLE_C, LanesRun,
                                          Layout, dive_layout, zoom_topm_levels)

INIT_PACKET = 24                     # axial init lines: the init band's packets
BUDGET_REASON = "budget"             # each lane's last dive: cut off by the run's end
_DASH = {"no_needle": "dash", BUDGET_REASON: "dot"}
_REASON_TXT = {"needle": "ended with a needle", "no_needle": "ended without a needle",
               BUDGET_REASON: "cut off by the end of the run"}
_ZOOM_ALPHAS = (0.15, 0.45, 0.62, 0.72)   # plot_convergence.ZOOM_BAND_ALPHAS (orange)


def is_lanes_sim_run(run_dir) -> bool:
    """A simulated lanes run: evaluate.py artifacts + ``lanes.json``."""
    d = Path(run_dir)
    return (d / "lanes.json").is_file() and (d / "points.csv").is_file()


@dataclass
class LanesView:
    """A ``LanesRun`` + its full-run dive layout + the packet orientation, computed once."""
    R: LanesRun
    L: Layout
    perm: np.ndarray        # drawn position -> layout position (each packet higher-Y end last)
    order: np.ndarray       # drawn position -> global sample index (-1: an empty slot)
    y: np.ndarray           # drawn position -> Y
    valid: np.ndarray | None
    label: list             # drawn position -> dive label ('init' / 'F3' / ...)
    custom: np.ndarray      # drawn position -> [sample index, dive label, SENT zoom] (hover)
    lanes_summary: dict


def build_lanes_view(run_dir, Y, act, zoom, penalized, line_starts, needles=None,
                     d: int = 0) -> LanesView | None:
    """Rebuild the ``LanesRun`` of a simulated lanes run (see the module doc).

    ``Y`` (n,) in the run's maximise sign; ``act`` / ``zoom`` / ``penalized`` points.csv's
    per-point columns; ``line_starts`` the first sample of every measured line (the init
    design is everything before the first); ``needles`` plot_run's ``(k, 2)`` array of
    ``[sample index, samples measured when declared]`` in needles.csv order. None when the
    data does not fit (no lines, or lines that mix activations).
    """
    run_dir = Path(run_dir)
    Y = np.asarray(Y, dtype=float).ravel()
    act = np.asarray(act, dtype=int).ravel()
    zoom = np.asarray(zoom, dtype=int).ravel()
    n = len(Y)
    starts = np.asarray(line_starts, dtype=int).ravel()
    if not len(starts) or starts[0] <= 0 or np.any(np.diff(starts) <= 0) or starts[-1] >= n:
        return None
    n_init = int(starts[0])
    ends = np.append(starts[1:], n)
    line_of = np.full(n, -1, dtype=int)
    for j, (s, e) in enumerate(zip(starts, ends)):
        if len(np.unique(act[s:e])) != 1:
            return None
        line_of[s:e] = j
    m = n - n_init
    rl = line_of[n_init:]
    lane = [LANES[j % 2] for j in rl]

    try:
        summary = json.loads((run_dir / "lanes.json").read_text())
    except Exception:  # noqa: BLE001 - the plot only loses the needle lanes
        summary = {}

    R = LanesRun(run_dir=run_dir, run_id=run_dir.name, d=int(d), kind="lanes")
    R.y_init = Y[:n_init].copy()
    R.init_sizes = [INIT_PACKET] * (n_init // INIT_PACKET) + ([n_init % INIT_PACKET]
                                                             if n_init % INIT_PACKET else [])
    R.y = Y[n_init:].copy()
    R.lane = lane
    R.act = act[n_init:].copy()
    R.zoom = zoom[n_init:].copy()
    R.session = np.zeros(m, dtype=int)
    R.qid = rl.copy()
    R.wid = rl.copy()
    R.t = rl.astype(float)
    R.late_init = np.zeros(m, dtype=bool)
    if penalized is not None:
        R.valid = ~np.asarray(penalized, dtype=bool).ravel()

    # activations: lane, first line, last sample
    acts: dict = {}
    for i in range(m):
        k = (0, int(R.act[i]))
        rec = acts.setdefault(k, dict(lane=lane[i], t_start=float(rl[i]),
                                      t_first_row=float(rl[i]), reason=None,
                                      end_n_rows=None, src="sim", last_row=n_init + i))
        rec["last_row"] = n_init + i

    # needles: needles.csv order == lanes.json order (both the engine's declaration order)
    meta = summary.get("needles") if isinstance(summary.get("needles"), list) else []
    needle_acts = set()
    R.needles = []
    for k, (row, when) in enumerate(needles if needles is not None else []):
        row, when = int(row), int(when)
        info = meta[k] if k < len(meta) and isinstance(meta[k], dict) else {}
        a = info.get("act")
        a = int(a) if a is not None else (int(act[row]) if 0 <= row < n else -1)
        if (0, a) not in acts:
            continue
        needle_acts.add(a)
        R.needles.append(dict(session=0, act=a, lane=info.get("lane") or acts[(0, a)]["lane"],
                              row=row, n_rows=when, zoom=int(zoom[row]) if 0 <= row < n else None,
                              value=float(Y[row]) if 0 <= row < n else None, approx=False,
                              order=(0, 0, k), src="sim"))
    for a in needle_acts:
        acts[(0, a)]["reason"] = "needle"
        acts[(0, a)]["end_n_rows"] = min(nd["n_rows"] for nd in R.needles if nd["act"] == a)
    last_of_lane = {}
    for k, rec in acts.items():
        if rec["lane"] in LANES:
            last_of_lane[rec["lane"]] = max(last_of_lane.get(rec["lane"], k), k)
    for k, rec in acts.items():
        if rec["reason"] is None:
            rec["reason"] = BUDGET_REASON if last_of_lane.get(rec["lane"]) == k else "no_needle"
        rec["open"] = False
    R.acts = acts
    R.sources.update(rows=m, needles=len(R.needles), outcome=summary.get("outcome"))

    L = dive_layout(R)
    perm = np.arange(len(L.y))
    for s, e in zip(L.packet_starts, np.append(L.packet_starts[1:], len(L.y))):
        seg = perm[s:e]
        if e - s >= 2 and L.y[seg[0]] > L.y[seg[-1]]:
            perm[s:e] = seg[::-1]
    label = ["init"] * len(L.y)
    for b in L.blocks:
        label[b["start"]:b["end"]] = [b["label"]] * (b["end"] - b["start"])
    keep = {k: summary.get(k) for k in ("outcome", "n_lines", "lines_per_lane", "activations",
                                         "label", "runtime_s") if k in summary}
    order = L.order[perm]
    zoom_all = np.r_[np.full(n_init, -1), R.zoom]
    zoom_d = np.where(order >= 0, zoom_all[np.clip(order, 0, None)], -1)
    label = [label[p] for p in perm]
    custom = np.empty((len(order), 3), dtype=object)
    custom[:, 0], custom[:, 1], custom[:, 2] = order, label, zoom_d
    return LanesView(R=R, L=L, perm=perm, order=order, y=L.y[perm],
                     valid=None if L.valid is None else L.valid[perm], label=label,
                     custom=custom, lanes_summary=keep)


def _gapped(segs):
    """[(xs, ys), ...] -> one x / y list with None between segments (one trace, many lines)."""
    X, Y = [], []
    for xs, ys in segs:
        X += list(xs) + [None]
        Y += list(ys) + [None]
    return X, Y


def build_lanes_convergence_figure(view: LanesView, *, n_shown: int | None = None,
                                   height: int | None = 300, value_name: str = "Y"):
    """The Plotly lanes convergence figure of ``view`` once ``n_shown`` samples were
    measured (None: the whole run), in the full run's fixed frame."""
    import plotly.graph_objects as go

    R, L = view.R, view.L
    n_all = R.n_init + len(R.y)
    n_shown = n_all if n_shown is None else int(min(max(n_shown, 0), n_all))
    npos = len(view.y)
    pos = np.arange(npos)
    shown = (view.order >= 0) & (view.order < n_shown)
    ys = np.where(shown, view.y, np.nan)

    # fixed frame: the full run's Y and top-m bars
    yfull = view.y[np.isfinite(view.y)]
    lv_full = [lv["level"] for lv in L.levels if np.isfinite(lv["level"])]
    vals = np.concatenate([yfull, lv_full]) if len(yfull) else np.array([0.0, 1.0])
    lo, hi = float(vals.min()), float(vals.max())
    rng = (hi - lo) or max(abs(hi), 1.0) * 0.1
    y_range = [lo - 0.05 * rng, hi + 0.12 * rng]
    pad = max(1.0, 0.01 * npos)
    x_range = [-0.5 - pad, npos - 0.5 + pad]

    # dive states at this step
    dives = [b for b in L.blocks if b["key"] is not None]
    blk_rows = {b["key"]: view.order[b["start"]:b["end"]] for b in dives}
    started = {b["key"]: bool(((r := blk_rows[b["key"]]) >= 0).any() and (r[r >= 0] < n_shown).any())
               for b in dives}
    full_run = n_shown >= n_all
    next_started = {}
    for ln in LANES:
        mine = [b for b in dives if b["lane"] == ln]
        for b, nb in zip(mine, mine[1:] + [None]):
            next_started[b["key"]] = nb is not None and started[nb["key"]]
    decl = {}
    for nd in R.needles:
        decl.setdefault(nd["act"], min(nd["n_rows"], decl.get(nd["act"], 10 ** 12)))

    def state(b):
        """'open' / 'needle' / 'no_needle' / 'budget' for a started dive at this step."""
        a = b["act"]
        if b["needle"] and decl.get(a, 10 ** 12) <= n_shown:
            return "needle"
        if not b["needle"] and (next_started[b["key"]] or (full_run and b["reason"] is not None)):
            return b["reason"]
        return "open"

    fig = go.Figure()
    shapes = []

    # bands: init (grey), then each (dive, SENT zoom) stretch with rows shown, orange by depth
    if L.n_band:
        shapes.append(dict(type="rect", xref="x", yref="y domain", x0=-0.5, x1=L.n_band - 0.5,
                           y0=0, y1=1, fillcolor="rgba(153,153,153,0.25)", line_width=0,
                           layer="below"))
    zs = L.zoom_starts
    ze = np.append(zs[1:], npos)
    for s, e, lvl in zip(zs, ze, L.zoom_levels):
        if lvl < 1 or e <= s or not shown[s:e].any():
            continue
        a = _ZOOM_ALPHAS[min(int(lvl), len(_ZOOM_ALPHAS)) - 1]
        shapes.append(dict(type="rect", xref="x", yref="y domain", x0=s - 0.5, x1=e - 0.5, y0=0,
                           y1=1, fillcolor=f"rgba(255,165,0,{a})", line_width=0, layer="below"))

    # lane-coloured rule at every started block's start
    for ln in LANES:
        bx = [b["start"] - 0.5 for b in dives if b["lane"] == ln and started[b["key"]]]
        if bx:
            X, Yl = _gapped(([x, x], y_range) for x in bx)
            fig.add_trace(go.Scatter(x=X, y=Yl, mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=LANE_EDGE[ln], width=1), opacity=0.7))

    # points: penalised grey / valid steelblue
    custom = view.custom
    hover = (f"sample %{{customdata[0]}} · %{{customdata[1]}} · zoom %{{customdata[2]}}"
             f"<br>{value_name}=%{{y:.4f}}<extra>%{{fullData.name}}</extra>")
    fin = np.isfinite(ys)
    groups = ([("penalized", fin & ~view.valid, dict(color="#aaaaaa", opacity=0.45)),
               ("valid", fin & view.valid, dict(color="steelblue", opacity=0.7))]
              if view.valid is not None else [("measured", fin, dict(color="steelblue", opacity=0.7))])
    for name, msk, mk in groups:
        if msk.any():
            fig.add_trace(go.Scattergl(x=pos[msk], y=ys[msk], mode="markers", name=name,
                                       marker=dict(size=4, **mk), customdata=custom[msk],
                                       hovertemplate=hover))

    # running best per dive (grey when it ended without a needle), end ticks
    orange, grey, ticks = [], {}, []
    states = {}
    for b in dives:
        if not started[b["key"]]:
            continue
        st = states[b["key"]] = state(b)
        s, e = b["start"], b["end"] - b["pad"]
        seg = ys[s:e]
        ok = np.isfinite(seg)
        if not ok.any():
            continue
        best = np.fmax.accumulate(seg)
        xs, bs = pos[s:e][ok], best[ok]
        if st in ("needle", "open"):
            orange.append((xs, bs))
        else:
            grey.setdefault(st, []).append((xs, bs))
            ticks.append((xs[-1] + 0.5, bs[-1], b["label"], _REASON_TXT.get(st, st)))
    if orange:
        X, Yb = _gapped(orange)
        fig.add_trace(go.Scattergl(x=X, y=Yb, mode="lines", name="running best (reset per dive)",
                                 line=dict(color="darkorange", width=2, shape="hv"),
                                 hovertemplate="running best %{y:.4f}<extra></extra>"))
    for st, segs in grey.items():
        X, Yb = _gapped(segs)
        fig.add_trace(go.Scattergl(x=X, y=Yb, mode="lines", name=f"no needle: {_REASON_TXT.get(st, st)}",
                                 line=dict(color=GATE_COLOR, width=1.2, dash=_DASH.get(st, "dash"),
                                           shape="hv"),
                                 hovertemplate="running best %{y:.4f}<extra>%{fullData.name}</extra>"))
    if ticks:
        fig.add_trace(go.Scattergl(x=[t[0] for t in ticks], y=[t[1] for t in ticks], mode="markers",
                                 name="where a no-needle dive ended",
                                 marker=dict(symbol="line-ns-open", size=14, color=GATE_COLOR,
                                             line=dict(width=2, color=GATE_COLOR)),
                                 customdata=[[t[2], t[3]] for t in ticks],
                                 hovertemplate="%{customdata[0]} %{customdata[1]}<extra></extra>"))

    # measured top-m per (dive, SENT zoom), over the rows shown
    n0 = L.n_init
    levels = zoom_topm_levels(ys[n0:], L.key[n0:], L.zoom[n0:], m=L.m) if npos > n0 else []
    bars = {False: [], True: []}
    bar_info = {False: [], True: []}
    for lv in levels:
        if not np.isfinite(lv["level"]):
            continue
        r = n0 + lv["rows"][np.isfinite(ys[n0 + lv["rows"]])]
        x0, x1 = r.min() - 0.5, r.max() + 0.5
        bars[lv["dip"]].append(([x0, x1], [lv["level"]] * 2))
        lab = next((b["label"] for b in dives if b["key"] == lv["key"]), "?")
        txt = (f"{lab} zoom {lv['zoom']}: top-{L.m} mean {lv['level']:.4f}"
               + (f" (prev zoom {lv['prev_zoom']}: {lv['prev']:.4f})" if lv["prev"] is not None else ""))
        bar_info[lv["dip"]] += [txt, txt, None]
    for dip in (False, True):
        if bars[dip]:
            X, Yb = _gapped(bars[dip])
            fig.add_trace(go.Scattergl(
                x=X, y=Yb, mode="lines", text=bar_info[dip],
                name=(f"top-{L.m} > {DIP_EPS:g} below previous zoom" if dip
                      else f"measured top-{L.m} of the zoom"),
                line=dict(color=DIP_C if dip else LEVEL_C, width=3),
                hovertemplate="%{text}<extra></extra>"))

    # needles: numbered star on the point sampled, leashed to the diamond where declared
    drawn_at = np.full(npos, -1, dtype=int)
    drawn_at[view.perm] = np.arange(npos)
    sx, sy, st_txt, st_hover = [], [], [], []
    leash = {False: [], True: []}
    dmd = {False: ([], [], []), True: ([], [], [])}
    for k, nd in enumerate(L.needles):
        src = R.needles[k] if k < len(R.needles) else {}
        if nd["row"] >= n_shown or src.get("n_rows", 0) > n_shown:
            continue
        p = int(drawn_at[nd["star"]])
        y = float(view.y[p])
        sx.append(p)
        sy.append(y)
        st_txt.append(nd["label"])
        st_hover.append(f"{nd['label']} ({nd['block']}, {nd['lane']} lane, act {nd['act']})"
                        f"<br>sample {nd['row']}, {value_name}={y:.4f}"
                        f"<br>declared after {src.get('n_rows', '?')} samples")
        if nd["declared"] is None:
            continue
        retro = L.key[nd["star"]] != (nd["session"], nd["act"])
        xe = nd["declared"] + 0.5
        leash[retro].append(([p, xe], [y, y]))
        dmd[retro][0].append(xe)
        dmd[retro][1].append(y)
        dmd[retro][2].append(f"{nd['label']} declared")
    for retro in (False, True):
        if leash[retro]:
            X, Yl = _gapped(leash[retro])
            fig.add_trace(go.Scattergl(x=X, y=Yl, mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color="crimson", width=1.1,
                                               dash="dash" if retro else "solid"), opacity=0.8))
    if sx:
        fig.add_trace(go.Scattergl(x=sx, y=sy, mode="markers+text", text=st_txt,
                                 textposition="top center", textfont=dict(size=9, color="crimson"),
                                 name="needle point sampled", hovertext=st_hover, hoverinfo="text",
                                 marker=dict(symbol="star", size=12, color="crimson",
                                             line=dict(color="black", width=0.5))))
    for retro in (False, True):
        xs_, ys_, tx = dmd[retro]
        if xs_:
            fig.add_trace(go.Scattergl(
                x=xs_, y=ys_, mode="markers", hovertext=tx, hoverinfo="text",
                name="declared in another dive" if retro else "needle declared",
                marker=dict(symbol="diamond-open" if retro else "diamond", size=8,
                            color="seagreen", line=dict(color="seagreen", width=1.2))))

    # dive strip above the axes: a bar per block, labels hide when they do not fit
    bx, bw, bc, bl, bt, btxt, bh = [], [], [], [], [], [], []
    if L.n_band:
        bx.append((L.n_band - 1) / 2)
        bw.append(L.n_band)
        bc.append(INIT_C)
        bl.append("white")
        bt.append("init")
        btxt.append("#52514e")
        bh.append(f"init: {L.n_band} samples")
    for b in dives:
        if not started[b["key"]]:
            continue
        st = states.get(b["key"], "open")
        g = st not in ("needle", "open")
        bx.append((b["start"] + b["end"] - 1) / 2)
        bw.append(b["end"] - b["start"])
        bc.append(NO_NEEDLE_C if g else LANE_C[b["lane"]])
        bl.append(LANE_EDGE[b["lane"]] if g else "white")
        bt.append(b["label"] + (" …" if st == "open" else ""))
        btxt.append("white" if g else LANE_TXT[b["lane"]])
        bh.append(f"{b['label']}: {b['lane']} lane, activation {b['act']}<br>{b['n']} samples, "
                  f"zooms {', '.join(map(str, b['zooms']))}<br>"
                  + ("running" if st == "open" else _REASON_TXT.get(st, st)))
    fig.add_trace(go.Bar(x=bx, y=[1] * len(bx), width=bw, base=0, yaxis="y2", text=bt,
                         textposition="inside", insidetextanchor="middle", textangle=0,
                         textfont=dict(color=btxt, size=10), hovertext=bh, hoverinfo="text",
                         marker=dict(color=bc, line=dict(color=bl, width=1)), showlegend=False,
                         cliponaxis=True))

    # title
    nf = sum(b["lane"] == "front" and started[b["key"]] for b in dives)
    nb = sum(b["lane"] == "back" and started[b["key"]] for b in dives)
    fin_d = [b for b in dives if started[b["key"]] and states.get(b["key"]) != "open"]
    dip_keys = {lv["key"] for lv in levels if lv["dip"]}
    clean = [b for b in fin_d if states[b["key"]] == "needle" and b["key"] not in dip_keys]
    n_rows_shown = max(0, n_shown - R.n_init)
    title = (f"Convergence, both lanes  ({R.n_init} init + {n_rows_shown}/{len(R.y)} pts; "
             f"{nf} front + {nb} back dives; {len(sx)} needles; "
             f"clean: {len(clean)} of {len(fin_d)} finished dives)")

    fig.update_layout(
        shapes=shapes,
        xaxis=dict(title="Dive-ordered sample index (F#/B# = front/back lane's #-th dive; "
                         "each line drawn higher-Y end last)",
                   range=x_range, showgrid=False, zeroline=False, linecolor="black",
                   showline=True),
        yaxis=dict(title=f"{value_name} (measured)", range=y_range, domain=[0, 0.88],
                   showgrid=True, gridcolor="#eee", zeroline=False, linecolor="black",
                   showline=True),
        yaxis2=dict(domain=[0.9, 0.97], range=[0, 1], visible=False, fixedrange=True),
        uniformtext=dict(minsize=8, mode="hide"),
        bargap=0,
        title=dict(text=title, x=0.5, y=0.99, yanchor="top", font=dict(size=12)),
        showlegend=False,
        hovermode="closest",
        margin=dict(l=60, r=30, t=34, b=45),
        height=height,
        plot_bgcolor="white", paper_bgcolor="white",
    )
    return fig
