"""
Split transporters_pIC50_add_valid.csv into two files by heavy-atom count,
to isolate large macrocyclic compounds (e.g. cyclosporine-like peptides)
that make RDKit's AllChem.EmbedMolecule (used internally by AMPL's rdkit_raw
featurization) extremely slow or effectively hang.

Usage:
    python split_by_size.py <input_csv> [--cutoff 70] [--smiles-col base_rdkit_smiles]

Outputs (next to input file):
    <stem>_normal.csv   -- compounds with heavy_atoms <= cutoff (fast to featurize)
    <stem>_large.csv    -- compounds with heavy_atoms > cutoff (slow/problematic)
"""
import argparse
import os
import sys

import pandas as pd
from rdkit import Chem


def heavy_atom_count(smiles):
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol.GetNumHeavyAtoms()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_csv")
    p.add_argument("--cutoff", type=int, default=70,
                    help="heavy-atom count threshold; compounds above this go to the 'large' file")
    p.add_argument("--smiles-col", default="base_rdkit_smiles")
    p.add_argument("--out-dir", default=None,
                    help="output directory; defaults to same directory as input")
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.smiles_col not in df.columns:
        sys.exit(f"Column '{args.smiles_col}' not found. Available columns: {list(df.columns)}")

    df["_heavy_atoms"] = df[args.smiles_col].apply(heavy_atom_count)

    n_unparseable = df["_heavy_atoms"].isna().sum()
    if n_unparseable:
        print(f"WARNING: {n_unparseable} SMILES could not be parsed by RDKit; "
              f"they are excluded from both output files. Check these separately.")

    normal_df = df[df["_heavy_atoms"] <= args.cutoff].drop(columns=["_heavy_atoms"])
    large_df = df[df["_heavy_atoms"] > args.cutoff].drop(columns=["_heavy_atoms"])

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.input_csv))
    stem = os.path.splitext(os.path.basename(args.input_csv))[0]
    normal_path = os.path.join(out_dir, f"{stem}_normal.csv")
    large_path = os.path.join(out_dir, f"{stem}_large.csv")

    normal_df.to_csv(normal_path, index=False)
    large_df.to_csv(large_path, index=False)

    print(f"Total compounds:        {len(df)}")
    print(f"Cutoff (heavy atoms):   {args.cutoff}")
    print(f"Normal (<= cutoff):     {len(normal_df)}  -> {normal_path}")
    print(f"Large (> cutoff):       {len(large_df)}  -> {large_path}")
    if len(large_df):
        print("\nLarge/slow compounds (likely macrocyclic peptides):")
        id_col = "compound_id" if "compound_id" in df.columns else df.columns[0]
        show_cols = [id_col, args.smiles_col]
        large_show = df.loc[df["_heavy_atoms"] > args.cutoff, show_cols + ["_heavy_atoms"]] \
            if "_heavy_atoms" in df.columns else None
        # recompute for display since we dropped the column above
        tmp = df[df[args.smiles_col].apply(heavy_atom_count) > args.cutoff]
        for _, row in tmp.iterrows():
            ha = heavy_atom_count(row[args.smiles_col])
            print(f"  {row[id_col]}  (heavy_atoms={ha})  {row[args.smiles_col][:60]}...")


if __name__ == "__main__":
    main()
