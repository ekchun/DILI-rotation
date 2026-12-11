"""
Concatenate the four separately-featurized pieces of
transporters_pIC50_add_valid.csv into one combined rdkit_raw featurized
file, matching the schema/columns AMPL itself produces, so it can be picked
up by AMPL's previously_featurized=True lookup for the full dataset.

Pieces:
  - transporters_pIC50_add_valid_normal_with_rdkit_raw_descriptors.csv
      (1350 compounds, from real AMPL featurization)
  - transporters_pIC50_add_valid_large_ok_with_rdkit_raw_descriptors.csv
      (9 compounds, from real AMPL featurization)
  - transporters_pIC50_add_valid_large_hardfail_with_rdkit_raw_descriptors.csv
      (3 compounds, from compute_2d_rdkit_raw.py -- has extra source-file
      columns and a few extra RDKit descriptors AMPL doesn't use; trimmed
      down to match here)
  - transporters_pIC50_add_valid_large_med_with_rdkit_raw_descriptors.csv
      (6 compounds, same as hardfail)

Output written to:
  scaled_descriptors/subset_rdkit_raw_transporters_pIC50_add_valid.csv

This is the exact filename AMPL's ComputedDescriptorFeaturization expects
when dataset_key points at the FULL transporters_pIC50_add_valid.csv:
  get_featurized_dset_name() -> '%s_with_%s_descriptors.csv' % (dataset_name, descriptor_type)
  i.e. transporters_pIC50_add_valid_with_rdkit_raw_descriptors.csv
NOTE: double check this filename against what your normal/large_ok runs
actually produced (see the printed comparison below) -- AMPL's naming can
vary depending on featurizer subclass. This script prints both the pattern
it's using and what's already on disk so you can confirm before pointing
your real run at it.

Usage:
    python concat_featurized.py --data-dir /path/to/transporter_data
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True,
                     help="transporter_data directory (contains scaled_descriptors/ subdir)")
    ap.add_argument("--full-dataset-name", default="transporters_pIC50_add_valid",
                     help="base name (no .csv) of the FULL original dataset, used to build the output filename")
    ap.add_argument("--descriptor-type", default="rdkit_raw")
    args = ap.parse_args()

    data_dir = args.data_dir
    scaled_dir = os.path.join(data_dir, "scaled_descriptors")

    id_col = "compound_id"
    smiles_col = "base_rdkit_smiles"
    response_cols = ["active_MRP3_tcpl_adj", "active_MRP4_tcpl_adj", "active_BSEP_tcpl_adj"]
    meta_cols = [id_col, smiles_col] + response_cols

    # --- load the "real AMPL" pieces (already correctly schema'd) ---
    normal = pd.read_csv(
        os.path.join(scaled_dir, "transporters_pIC50_add_valid_normal_with_rdkit_raw_descriptors.csv"),
        dtype={id_col: str})
    large_ok = pd.read_csv(
        os.path.join(scaled_dir, "transporters_pIC50_add_valid_large_ok_with_rdkit_raw_descriptors.csv"),
        dtype={id_col: str})

    # the canonical descriptor column set/order comes from the real AMPL output
    desc_cols = [c for c in normal.columns if c not in meta_cols]
    print(f"Canonical descriptor set: {len(desc_cols)} columns (from normal file)")

    # --- load and trim the 2D-workaround pieces ---
    hardfail = pd.read_csv(
        os.path.join(data_dir, "transporters_pIC50_add_valid_large_hardfail_with_rdkit_raw_descriptors.csv"),
        dtype={id_col: str})
    med = pd.read_csv(
        os.path.join(data_dir, "transporters_pIC50_add_valid_large_med_with_rdkit_raw_descriptors.csv"),
        dtype={id_col: str})

    missing_hf = set(desc_cols) - set(hardfail.columns)
    missing_med = set(desc_cols) - set(med.columns)
    if missing_hf:
        raise ValueError(f"hardfail file is missing expected descriptor columns: {missing_hf}")
    if missing_med:
        raise ValueError(f"med file is missing expected descriptor columns: {missing_med}")

    hardfail_trimmed = hardfail[meta_cols + desc_cols].copy()
    med_trimmed = med[meta_cols + desc_cols].copy()
    normal_trimmed = normal[meta_cols + desc_cols].copy()
    large_ok_trimmed = large_ok[meta_cols + desc_cols].copy()

    combined = pd.concat(
        [normal_trimmed, large_ok_trimmed, hardfail_trimmed, med_trimmed],
        ignore_index=True
    )

    print(f"\nRow counts: normal={len(normal_trimmed)}, large_ok={len(large_ok_trimmed)}, "
          f"hardfail={len(hardfail_trimmed)}, med={len(med_trimmed)}")
    print(f"Combined: {len(combined)} rows, {len(combined.columns)} columns")

    # sanity checks
    dupe_ids = combined[id_col][combined[id_col].duplicated()]
    if len(dupe_ids) > 0:
        raise ValueError(f"Duplicate compound_ids found after concat: {dupe_ids.tolist()}")

    n_nan_per_row = combined[desc_cols].isna().sum(axis=1)
    print(f"\nRows with any NaN descriptor: {(n_nan_per_row > 0).sum()} / {len(combined)}")
    if (n_nan_per_row > 0).any():
        print("  (expected for the 6 large_med compounds if some 3D-only descriptors were unavailable)")
        print(combined.loc[n_nan_per_row > 0, [id_col]].assign(n_nan=n_nan_per_row[n_nan_per_row > 0]))

    out_name = f"{args.full_dataset_name}_with_{args.descriptor_type}_descriptors.csv"
    out_path = os.path.join(scaled_dir, out_name)
    combined.to_csv(out_path, index=False)
    print(f"\nWrote combined featurized file -> {out_path}")
    print("\nIMPORTANT: verify this filename matches what AMPL's ComputedDescriptorFeaturization")
    print("expects for your full dataset_key. Compare against the *_normal_with_rdkit_raw_descriptors.csv")
    print("and *_large_ok_with_rdkit_raw_descriptors.csv naming pattern already in scaled_descriptors/ --")
    print("if those used a different pattern (e.g. a 'subset_' prefix), rename this output to match.")


if __name__ == "__main__":
    main()
