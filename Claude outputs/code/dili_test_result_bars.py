"""Slide figures: DILI test results on the 435-compound evaluation set.

Rebuilds three slide figures, all from `best_models/dili_model_performance.csv` so the
bars can never drift from the numbers in the tables:

  1. dili_test_results_biology.png   biology-only feature sets (ch, txptr, ch + txptr)
  2. dili_test_results_moe.png       MOE feature sets (moe, moe + ch, moe + txptr, moe + ch + txptr)
  3. dili_prauc_enrichment.png       PR-AUC expressed as fold-enrichment over prevalence

Each figure compares the two readout families on the same 435 compounds:

  * imputed          - assay values predicted by the per-assay models
  * experimental only - measured assay values

`moe` (chemistry only) has no experimental counterpart, so that bar is absent by design.

Baselines
---------
ROC-AUC  : 0.5 (random)
PR-AUC   : the positive prevalence, 244/435 = 0.561 - *not* 0.5
Enrichment = PR-AUC / prevalence, so 1.0x is random.

Run:  python dili_test_result_bars.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # write files, no interactive window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- paths -------------------------------------------------------------------------
# This file sits at <repo>/Claude outputs/code/, so the repo root is two levels up.
REPO = Path(__file__).resolve().parents[2]
PERF = REPO / "best_models" / "dili_model_performance.csv"
OUT = REPO / "Claude outputs" / "figures"

# --- the evaluation set ------------------------------------------------------------
N_POS, N_NEG = 244, 191                 # DILI-positive / DILI-negative in the 435 set
PREVALENCE = N_POS / (N_POS + N_NEG)    # 0.561 - the PR-AUC no-skill baseline

# --- which feature sets go in which figure -----------------------------------------
BIOLOGY = ["ch", "txptr", "ch + txptr"]
MOE = ["moe", "moe + ch", "moe + txptr", "moe + ch + txptr"]

# --- colours sampled from the original slides --------------------------------------
IMPUTED, EXPERIMENTAL = "#486898", "#b02850"
GREY = "#555555"

# --- plot style (sized for a 16:9 slide: smallest text >= 18 pt) --------------------
BASE, ANNOT, TICK = 22, 20, 18
VALUE = 15          # value labels only; see note in the reply about the 18 pt slide floor
plt.rcParams.update({
    "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
    "legend.fontsize": ANNOT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "savefig.dpi": 200, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load_metrics():
    """Return (imputed, experimental) frames indexed by feature set, 435-set rows only.

    The CSV is space-padded, so column names and string values are stripped first.
    Under pandas 3 string columns are not `object` dtype, so test with
    `is_string_dtype` rather than `== object`.
    """
    df = pd.read_csv(PERF, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()

    dili = df[df.model_group == "DILI"]
    # imputed models: the 435 compounds are their own `test` subset
    imputed = dili[(dili.readouts == "imputed") & (dili.subset == "test")]
    # experimental models: the 435 set is an external evaluation set
    experimental = dili[(dili.readouts == "experimental")
                        & (dili.eval_set == "435 no-experimental set")]
    return imputed.set_index("features"), experimental.set_index("features")


def grouped_bars(ax, features, imp, exp, column, baseline, scale=1.0, fmt="{:.3f}"):
    """Draw one panel: paired imputed / experimental bars, one pair per feature set.

    `scale` divides the metric, which is how the enrichment figure is produced
    (PR-AUC / prevalence). A feature set with no experimental model simply gets no
    second bar - `.get` returns NaN and NaN bars are skipped.
    """
    x = np.arange(len(features))
    width = 0.36
    for offset, frame, colour, label in [(-width / 2, imp, IMPUTED, "imputed"),
                                         (+width / 2, exp, EXPERIMENTAL, "experimental only")]:
        vals = np.array([frame[column].get(f, np.nan) for f in features], dtype=float) / scale
        ax.bar(x + offset, vals, width, color=colour, label=label, zorder=2)
        for xi, v in zip(x + offset, vals):
            if not np.isnan(v):
                ax.annotate(fmt.format(v), (xi, v), textcoords="offset points",
                            xytext=(0, 4), ha="center", fontsize=VALUE, color=GREY)

    ax.axhline(baseline, color="black", lw=1.2, ls="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(features, rotation=30, ha="right")
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=7, steps=[1, 2, 5]))
    ax.yaxis.grid(True, color="#dddddd", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def two_panel(features, titles, columns, baselines, fname, suptitle,
              scale=1.0, fmt="{:.3f}", ymax=None, figsize=(13.3, 7.0)):
    """Two side-by-side panels sharing one legend, saved to OUT/fname."""
    imp, exp = load_metrics()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, title, col, base, feats in zip(axes, titles, columns, baselines, features):
        grouped_bars(ax, feats, imp, exp, col, base, scale=scale, fmt=fmt)
        ax.set_title(title, pad=12)
        if ymax:
            ax.set_ylim(0, ymax)
    # Explicit margins rather than tight_layout: the legend sits outside the axes,
    # which tight_layout does not account for.
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.27, wspace=0.16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=2, frameon=False, title="readouts")
    fig.suptitle(suptitle, x=0.012, ha="left", y=0.97)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / fname)
    plt.close(fig)
    print(f"wrote {OUT / fname}")


if __name__ == "__main__":
    print(f"prevalence {PREVALENCE:.3f} (n = {N_POS + N_NEG})")

    # 1. biology-only feature sets, ROC-AUC and PR-AUC
    two_panel([BIOLOGY, BIOLOGY], ["ROC-AUC", "PR-AUC"], ["roc_auc", "prc_auc"],
              [0.5, PREVALENCE], "dili_test_results_biology.png",
              "DILI test results", ymax=0.75)

    # 2. MOE feature sets, same two metrics
    two_panel([MOE, MOE], ["ROC-AUC", "PR-AUC"], ["roc_auc", "prc_auc"],
              [0.5, PREVALENCE], "dili_test_results_moe.png",
              "DILI test results", ymax=0.85)

    # 3. PR-AUC as fold-enrichment over prevalence; 1.0x is random
    two_panel([BIOLOGY, MOE], ["Biology only", "With MOE descriptors"],
              ["prc_auc", "prc_auc"], [1.0, 1.0], "dili_prauc_enrichment.png",
              "PR-AUC enrichment", scale=PREVALENCE, fmt="{:.2f}\u00d7", ymax=1.45)
