"""Clustered heatmaps of the DILI-positive/negative calls on the 435-compound evaluation set.

One figure per readout family:

  * experimental-readout models (6) - trained on measured assay values
  * imputed-readout models (7)      - trained on assay values predicted by the per-assay models

Rows are compounds, columns are models, each cell is that model's stored 0/1 call.
BSEP-containing models are deliberately excluded.

Row layout
----------
Rows are split into two blocks that are drawn one above the other:

  1. "consistent FP/FN" - compounds that at least N-1 of that family's N models call wrongly
  2. "remaining compounds"

Within each block rows are clustered (Hamming distance, average linkage, optimal leaf
ordering), but the split itself is imposed, so no row dendrogram is drawn. A single
dendrogram over all 435 rows would not describe this picture: the consistently wrong
compounds are not one clade, so keeping them contiguous means the tree no longer matches
the drawing. Inside the error block the false positives are placed before the false
negatives.

Columns are clustered the same way over all 435 compounds; that tree *is* drawn, above
the heatmap.

No compound identifiers or SMILES are drawn or printed.

Inputs (relative to the repository root)
----------------------------------------
  to_predict/435_with_moe_descriptors.csv   true DILIst labels for the 435 compounds
  predictions/retrain/*_exp_predictions.csv calls of the experimental-readout models
  predictions/*_DILIst_final.csv            calls of the imputed-readout models

Output
------
  Claude outputs/figures/dili_calls_experimental.png
  Claude outputs/figures/dili_calls_imputed.png

Run:  python dili_call_heatmaps.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # render to file, no interactive window needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage

# --- where things live -------------------------------------------------------------
# This file sits at <repo>/Claude outputs/code/, so the repo root is two levels up.
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "Claude outputs" / "figures"

TRUTH = REPO / "to_predict" / "435_with_moe_descriptors.csv"
LABEL_COL = "DILIst_Classification"        # the true label column (experimental)
PRED_COL = "DILIst_Classification_pred"    # the predicted 0/1 call column

# --- which prediction file belongs to which model ----------------------------------
# (display name, path relative to the repo root). The display name is what appears
# on the x axis. "exp" = trained on measured readouts, "imp" = trained on imputed ones.
EXPERIMENTAL = [
    ("ch",               "predictions/retrain/DILI_ch_exp_predictions.csv"),
    ("ch+txptr",         "predictions/retrain/DILI_all10_exp_predictions.csv"),
    ("moe+ch",           "predictions/retrain/DILI_chem_ch_exp_predictions.csv"),
    ("moe+txptr",        "predictions/retrain/DILI_chem_txptr_exp_predictions.csv"),
    ("moe+ch+txptr",     "predictions/retrain/DILI_moe_all_exp_predictions.csv"),
    ("txptr",            "predictions/retrain/DILI_txptr_exp_predictions.csv"),
]
IMPUTED = [
    ("ch",               "predictions/ch_DILIst_final.csv"),
    ("ch+txptr",         "predictions/ch_txptr_DILIst_final.csv"),
    ("moe",              "predictions/moe_DILIst_final.csv"),
    ("moe+ch",           "predictions/moe_ch_DILIst_final.csv"),
    ("moe+txptr",        "predictions/moe_txptr_DILIst_final.csv"),
    ("moe+ch+txptr",     "predictions/moe_ch_txptr_DILIst_final.csv"),
    ("txptr",            "predictions/txptr_DILIst_final.csv"),
]

# --- colours (kept identical to the lab's other call heatmaps) ----------------------
CALL = ["#eeeeee", "#1f4e79"]                 # predicted DILI-negative, DILI-positive
LABEL = {0: "#9e9e9e", 1: "#e07b00"}          # true DILI-negative, true DILI-positive
ERROR = {"none": "#ffffff", "fp": "#c51b7d", "fn": "#1b9e77"}
META = "#6b6b6b"                              # muted grey for dendrograms and side text

# --- plot style --------------------------------------------------------------------
# Three font sizes only: base / annotation / ticks.
BASE, ANNOT, TICK = 9, 8, 7
plt.rcParams.update({
    "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
    "legend.fontsize": ANNOT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load_truth():
    """True DILIst labels for the 435 evaluation compounds, indexed by compound id."""
    return pd.read_csv(TRUTH, usecols=["compound_id", LABEL_COL]).set_index("compound_id")[LABEL_COL]


def load_calls(models, index):
    """Build the compounds x models matrix of 0/1 calls, in the order given by `index`."""
    cols = {}
    for name, rel in models:
        s = pd.read_csv(REPO / rel).set_index("compound_id")[PRED_COL]
        cols[name] = s
    X = pd.DataFrame(cols).loc[index]
    assert not X.isna().any().any(), "every model must have a call for every compound"
    return X.astype(int)


def flag_consistent_errors(X, y):
    """Label each compound 'fp', 'fn' or 'none'.

    A compound is a *consistent* error when at least N-1 of the N models get it wrong,
    where N is the number of models in this family. This matches the >= 8 of 9 threshold
    used in the group's earlier call heatmaps.
    """
    n_models = X.shape[1]
    k = n_models - 1
    n_positive_calls = X.sum(axis=1)                  # how many models said "DILI-positive"
    err = pd.Series("none", index=X.index)
    err[(y == 0) & (n_positive_calls >= k)] = "fp"    # truly negative, called positive
    err[(y == 1) & (n_models - n_positive_calls >= k)] = "fn"   # truly positive, called negative
    return err


def cluster_order(frame):
    """Leaf order from hierarchical clustering of a binary frame's rows.

    Hamming distance counts how many calls two rows disagree on, which is the natural
    metric for 0/1 data. `optimal_ordering` rotates branches so that adjacent leaves are
    as similar as possible, which makes the blocks in the picture easier to read.
    """
    if len(frame) < 3:                       # linkage needs at least 3 observations
        return list(frame.index)
    Z = linkage(frame.values.astype(float), "average", metric="hamming", optimal_ordering=True)
    return [frame.index[i] for i in dendrogram(Z, no_plot=True)["leaves"]]


def draw(models, family_name, filename, y):
    """Draw and save one family's heatmap."""
    X = load_calls(models, y.index)
    n_models = X.shape[1]
    k = n_models - 1
    err = flag_consistent_errors(X, y)
    n_fp, n_fn = int((err == "fp").sum()), int((err == "fn").sum())

    # Column order: cluster the models by how similarly they call the 435 compounds.
    col_Z = linkage(X.T.values.astype(float), "average", metric="hamming", optimal_ordering=True)
    col_order = [X.columns[i] for i in dendrogram(col_Z, no_plot=True)["leaves"]]

    # Row order: consistent errors first (FPs then FNs), then everything else.
    # Each group is clustered on its own, which is what keeps the blocks contiguous.
    block = (cluster_order(X.loc[err == "fp", col_order])
             + cluster_order(X.loc[err == "fn", col_order]))
    rest = cluster_order(X.loc[err == "none", col_order])
    row_order = block + rest
    M = X.loc[row_order, col_order]

    # --- layout -------------------------------------------------------------------
    # Four areas: the column dendrogram on top, then two narrow annotation strips
    # (true label, consistent error) to the left of the main heatmap.
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(
        2, 3, width_ratios=[0.055, 0.055, 1], height_ratios=[0.14, 1],
        wspace=0.07, hspace=0.035, left=0.175, right=0.90, top=0.90, bottom=0.24,
    )

    ax_tree = fig.add_subplot(gs[0, 2])
    dendrogram(col_Z, ax=ax_tree, color_threshold=0, above_threshold_color=META, no_labels=True)
    ax_tree.set_axis_off()

    ax_true = fig.add_subplot(gs[1, 0])
    ax_true.imshow(y.loc[row_order].values.reshape(-1, 1), aspect="auto", rasterized=True,
                   cmap=ListedColormap([LABEL[0], LABEL[1]]), vmin=0, vmax=1)
    ax_true.set_xticks([0]); ax_true.set_xticklabels(["true label"], rotation=90)
    ax_true.set_yticks([])

    ax_err = fig.add_subplot(gs[1, 1])
    ax_err.imshow(err.loc[row_order].map({"none": 0, "fp": 1, "fn": 2}).values.reshape(-1, 1),
                  aspect="auto", rasterized=True, vmin=0, vmax=2,
                  cmap=ListedColormap([ERROR["none"], ERROR["fp"], ERROR["fn"]]))
    ax_err.set_xticks([0]); ax_err.set_xticklabels(["consistent error"], rotation=90)
    ax_err.set_yticks([])

    ax = fig.add_subplot(gs[1, 2])
    ax.imshow(M.values, aspect="auto", rasterized=True, interpolation="nearest",
              cmap=ListedColormap(CALL), vmin=0, vmax=1)
    ax.set_yticks([])
    ax.set_xticks(range(n_models)); ax.set_xticklabels(col_order, rotation=90)

    # Block labels in the left margin, placed from the heatmap's drawn position so they
    # stay centred on their block whatever the block sizes turn out to be.
    pos = ax.get_position()
    for label, n_rows, offset in [("consistent\nFP/FN", len(block), len(block) / 2),
                                  ("remaining\ncompounds", len(rest), len(block) + len(rest) / 2)]:
        fig.text(0.013, pos.y1 - pos.height * offset / len(row_order),
                 f"{label}\n(n = {n_rows})", ha="left", va="center", fontsize=TICK, color=META)

    handles = [
        Patch(facecolor=CALL[1], label="predicted DILI-positive"),
        Patch(facecolor=CALL[0], edgecolor="k", lw=0.4, label="predicted DILI-negative"),
        Patch(facecolor=LABEL[1], label=f"true DILI-positive ({int((y == 1).sum())})"),
        Patch(facecolor=LABEL[0], label=f"true DILI-negative ({int((y == 0).sum())})"),
        Patch(facecolor=ERROR["fp"], label=f"consistent FP, \u2265{k}/{n_models} ({n_fp})"),
        Patch(facecolor=ERROR["fn"], label=f"consistent FN, \u2265{k}/{n_models} ({n_fn})"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.005), ncol=2,
               frameon=False, handlelength=1.1, handletextpad=0.5, columnspacing=2.0)
    fig.suptitle(f"{family_name} DILI models", x=0.010, ha="left", y=0.985)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / filename
    fig.savefig(path)
    plt.close(fig)
    print(f"{family_name}: {n_models} models, consistent FP {n_fp}, FN {n_fn} "
          f"(>= {k}/{n_models}); block {len(block)}, remaining {len(rest)} -> {path}")


if __name__ == "__main__":
    y = load_truth()
    print(f"{len(y)} compounds: {int((y == 1).sum())} DILI-positive, {int((y == 0).sum())} negative")
    draw(EXPERIMENTAL, "Experimental-readout", "dili_calls_experimental.png", y)
    draw(IMPUTED, "Imputed-readout", "dili_calls_imputed.png", y)
