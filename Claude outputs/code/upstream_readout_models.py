"""Slide figure: performance of the ten upstream readout models.

Horizontal grouped bars, one row per readout, three metrics each:

    ROC-AUC  |  PR-AUC  |  balanced accuracy

The three transporter models are drawn above the seven cell-health readouts, each block
ordered by ROC-AUC. Beside each row is `actives / compounds scored` for that endpoint.

Two baselines, and they are not the same
----------------------------------------
* ROC-AUC and balanced accuracy are random at **0.5** - the dotted vertical line.
* PR-AUC is random at that endpoint's **own positive prevalence**, which here ranges from
  0.092 (MRP3) to 0.325 (BSEP). A single 0.5 line says nothing about a PR-AUC bar, so each
  row carries a short tick on its PR-AUC bar marking its own baseline.

This matters: read against 0.5, BSEP's PR-AUC of 0.791 looks much the strongest and MRP3's
0.517 looks mediocre. Against their own baselines MRP3 is 5.6x its prevalence and BSEP
2.4x, so the ranking reverses.

Which metrics
-------------
These are the **validation** rows of the performance CSV, which is what the original slide
used. The cell-health test subsets hold only 27 compounds, so validation is the more
stable choice here - but note the paper's Table 1 reports the *test* rows, so the two are
not interchangeable.

Which activity columns
----------------------
Transporter counts come from `active_*_tcpl_adj`, the columns the models were actually
trained on. (An earlier version of this slide used the unadjusted `active_*` columns,
which give slightly different counts: 405/1244, 73/828, 184/827.)

Output
------
  Claude outputs/figures/upstream_readout_models.png

Run:  python upstream_readout_models.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --- paths -------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]       # <repo>/Claude outputs/code/ -> <repo>
OUT = REPO / "Claude outputs" / "figures"
PERF = REPO / "best_models" / "dili_model_performance.csv"

# source datasets, for the actives / total counts (not in the performance CSV)
TXPTR_DATA = REPO / "transporter_data" / "transporters_pIC50_add_valid.csv"
MMP_DATA = REPO / "datasets" / "2026_ROS_MMP" / "MMP" / "MMPclean.csv"
ROS_DATA = REPO / "datasets" / "2026_ROS_MMP" / "ROS" / "ROS_hits_up_class_cur.csv"
CELL_DATA = REPO / "datasets" / "training_data" / "cell_health_MT.csv"

SUBSET = "valid"        # the slide's metrics; see the note above about Table 1

# --- colours sampled from the original slide ---------------------------------------
BLUE, CRIMSON, DGREY, META = "#2e75b6", "#b02850", "#595959", "#6b6b6b"

# --- plot style (16:9 slide) -------------------------------------------------------
BASE, ANNOT, TICK, VALUE = 22, 18, 17, 13
plt.rcParams.update({
    "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
    "legend.fontsize": ANNOT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "savefig.dpi": 200, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def counts(series):
    """(actives, compounds scored) for a 0/1 activity column, ignoring missing values."""
    s = pd.to_numeric(series, errors="coerce")
    return int(s.sum()), int(s.notna().sum())


def load_rows():
    """Return (transporter rows, cell-health rows), each sorted by ROC-AUC ascending.

    A row is (label, roc, prc, bal, actives, n). The performance CSV is space-padded, so
    names and string values are stripped; under pandas 3 string columns are not `object`
    dtype, hence `is_string_dtype`.
    """
    perf = pd.read_csv(PERF, skipinitialspace=True)
    perf.columns = [c.strip() for c in perf.columns]
    for c in perf.columns:
        if not pd.api.types.is_numeric_dtype(perf[c]):
            perf[c] = perf[c].astype(str).str.strip()
    V = perf[(perf.model_group == "readout") & (perf.subset == SUBSET)].set_index("features")

    tx = pd.read_csv(TXPTR_DATA)
    mmp = pd.read_csv(MMP_DATA)
    ros = pd.read_csv(ROS_DATA)
    ch = pd.read_csv(CELL_DATA)

    # (display name, feature name in the performance CSV, actives/total)
    transporters = [("BSEP", "active_BSEP_tcpl_adj", counts(tx["active_BSEP_tcpl_adj"])),
                    ("MRP3", "active_MRP3_tcpl_adj", counts(tx["active_MRP3_tcpl_adj"])),
                    ("MRP4", "active_MRP4_tcpl_adj", counts(tx["active_MRP4_tcpl_adj"]))]
    cell_health = [("MMP", "active_MMP", counts(mmp["active"])),
                   ("ROS", "active_ROS", counts(ros["active"])),
                   ("NucMask", "active_NucMask", counts(ch["active_NucMask"])),
                   ("GSH", "active_GSH", counts(ch["active_GSH"])),
                   ("CellCount", "active_CellCount", counts(ch["active_CellCount"])),
                   ("NucArea", "active_NucArea", counts(ch["active_NucArea"])),
                   ("MitoStruct", "active_MitoStruct", counts(ch["active_MitoStruct"]))]

    def build(group):
        out = [(label, V.loc[feat].roc_auc, V.loc[feat].prc_auc, V.loc[feat].bal_accuracy, a, n)
               for label, feat, (a, n) in group]
        return sorted(out, key=lambda r: r[1])        # ascending ROC-AUC, as on the slide

    return build(transporters), build(cell_health)


def draw():
    tx_rows, ch_rows = load_rows()

    # cell health at the bottom, transporters on top, with a blank row between
    STEP = 1.45          # vertical distance between readouts; raise for more white space
    ys, data, y = [], [], 0.0
    for r in ch_rows:
        ys.append(y); data.append(r); y += STEP
    y += STEP                                   # blank row between the two blocks
    for r in tx_rows:
        ys.append(y); data.append(r); y += STEP

    fig, ax = plt.subplots(figsize=(13.3, 7.4))
    h = 0.30                                           # bar height

    for i, (label, roc, prc, bal, act, n) in zip(ys, data):
        # where two labels would land on top of each other, drop the lower one slightly
        dy_bal = -7 if abs(bal - prc) < 0.02 else 0
        for off, val, colour, dy in [(+h, roc, BLUE, 0), (0.0, prc, CRIMSON, 0),
                                     (-h, bal, DGREY, dy_bal)]:
            ax.barh(i + off, val, height=h, color=colour, zorder=2)
            ax.annotate(f"{val:.3f}", (val, i + off), xytext=(5, dy),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=VALUE, color=META)

        # this endpoint's own PR-AUC baseline, drawn on its PR-AUC bar.
        # A white outline keeps it visible whether it falls on the bar or off the end.
        base = act / n
        ax.plot([base, base], [i - h * 0.78, i + h * 0.78], color="#1a1a1a", lw=2.0,
                solid_capstyle="butt", zorder=4,
                path_effects=[pe.withStroke(linewidth=4.2, foreground="white")])

    ax.axvline(0.5, color=BLUE, lw=1.2, ls=(0, (2, 3)), zorder=1)

    ax.set_yticks(ys)
    ax.set_yticklabels([d[0] for d in data], fontweight="bold")
    # n = compounds scored, with that endpoint's positive prevalence in brackets -
    # the same value the tick on its PR-AUC bar marks
    for i, d in zip(ys, data):      # right-aligned so they end clear of the names
        ax.text(-0.185, i, f"n = {d[5]} ({d[4] / d[5]:.3f})",
                transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=TICK, color=META)

    ax.set_xlim(0, 1.08)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_ylim(-1.0, max(ys) + 1.0)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#e5e5e5", lw=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [Patch(facecolor=BLUE, label="ROC-AUC"),
               Patch(facecolor=CRIMSON, label="PR-AUC"),
               Patch(facecolor=DGREY, label="Bal. Accuracy"),
               Line2D([], [], color=BLUE, lw=1.2, ls=(0, (2, 3)),
                      label="ROC-AUC random baseline (0.5)"),
               Line2D([], [], color="#1a1a1a", lw=0, marker="|", markersize=13,
                      markeredgewidth=1.8, label="PR-AUC baseline (prevalence)")]
    # No title: the slide supplies its own.
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.57, 0.004),
               ncol=3, frameon=False, columnspacing=2.0, handlelength=1.3)
    fig.subplots_adjust(left=0.30, right=0.985, top=0.975, bottom=0.235)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "upstream_readout_models.png")
    plt.close(fig)

    print(f"{'readout':12s} {'ROC':>6s} {'PR':>6s} {'Bal':>6s} {'base':>6s} {'enrich':>7s}")
    for label, roc, prc, bal, act, n in reversed(data):
        base = act / n
        print(f"{label:12s} {roc:6.3f} {prc:6.3f} {bal:6.3f} {base:6.3f} {prc / base:6.2f}x")
    print(f"\nwrote {OUT / 'upstream_readout_models.png'}")


if __name__ == "__main__":
    draw()
