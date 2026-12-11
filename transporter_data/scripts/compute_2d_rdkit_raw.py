"""
Compute AMPL-compatible rdkit_raw descriptors for compounds that fail RDKit's
AllChem.EmbedMolecule() step (bad valence/charge states, or that never
converge). AMPL's rdkit_raw featurization forces 3D embedding before
computing descriptors (see atomsci.ddm.pipeline.featurization.get_3d_mols /
compute_rdkit_descriptors), even though the descriptor list itself
(rdkit.Chem.Descriptors._descList, ~200 descriptors) is almost entirely 2D /
topological and doesn't actually need a conformer.

This script mirrors AMPL's compute_all_rdkit_descrs() but skips AddHs() and
EmbedMolecule() -- it computes descriptors directly on the 2D mol from
Chem.MolFromSmiles(). Any individual descriptor that genuinely requires 3D
coordinates will come back as NaN for these rows (this matches the AMPL/
Mordred precedent you already have -- see SPID459 in the Mordred-filtered
file, which had 228/1559 NaN and was still usable).

The output columns match what AMPL would have produced with rdkit_raw, so
you can concatenate this with your normal rdkit_raw featurized file directly.

Usage:
    python compute_2d_rdkit_raw.py transporters_pIC50_add_valid_large_hardfail.csv \
        --smiles-col base_rdkit_smiles --id-col compound_id \
        --out transporters_pIC50_add_valid_large_hardfail_with_rdkit_raw_descriptors.csv
"""
import argparse

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors


def get_rdkit_calculator(desc_list):
    return MoleculeDescriptors.MolecularDescriptorCalculator(desc_list)


def compute_2d_rdkit_descriptors(smiles_list):
    """Compute all RDKit descriptors on 2D mols (no AddHs, no EmbedMolecule)."""
    all_desc = [x[0] for x in Descriptors._descList]
    calc = get_rdkit_calculator(all_desc)

    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    is_valid = np.array([m is not None for m in mols], dtype=bool)

    rows = []
    for mol in mols:
        if mol is None:
            rows.append([np.nan] * len(all_desc))
            continue
        try:
            rows.append(list(calc.CalcDescriptors(mol)))
        except Exception:
            # Some individual descriptors can still fail on 2D mols (rare);
            # fall back to per-descriptor try/except so one bad value doesn't
            # blank the whole row.
            vals = []
            for name in all_desc:
                fn = dict(Descriptors._descList)[name]
                try:
                    vals.append(fn(mol))
                except Exception:
                    vals.append(np.nan)
            rows.append(vals)

    desc_df = pd.DataFrame(rows, columns=all_desc)
    return desc_df, is_valid, all_desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--smiles-col", default="base_rdkit_smiles")
    ap.add_argument("--id-col", default="compound_id")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv_path)
    smiles_list = df[args.smiles_col].tolist()

    desc_df, is_valid, desc_cols = compute_2d_rdkit_descriptors(smiles_list)

    n_failed_parse = (~is_valid).sum()
    if n_failed_parse:
        print(f"WARNING: {n_failed_parse} SMILES could not even be parsed by "
              f"Chem.MolFromSmiles (not just embedding failures) -- check these separately.")

    out_df = pd.concat([df.reset_index(drop=True), desc_df], axis=1)

    out_path = args.out or args.csv_path.replace(".csv", "_with_rdkit_raw_descriptors_2d.csv")
    out_df.to_csv(out_path, index=False)

    print(f"Wrote {len(out_df)} rows, {len(desc_cols)} descriptor columns -> {out_path}")
    print()
    print("NaN count per compound (descriptors that needed 3D and couldn't be computed):")
    for _, row in out_df.iterrows():
        cid = row[args.id_col]
        n_nan = row[desc_cols].isna().sum()
        print(f"  {cid}: {n_nan}/{len(desc_cols)} NaN")


if __name__ == "__main__":
    main()
