"""
Diagnostic: test AllChem.EmbedMolecule on each "large" compound individually,
with a per-molecule wall-clock timeout, to find out which ones (if any) are
pathologically slow or effectively hang -- versus just being slow because
they're big.

This mirrors what AMPL's featurization.get_3d_mols() does internally
(Chem.MolFromSmiles -> Chem.AddHs -> AllChem.EmbedMolecule), but run
molecule-by-molecule with a timeout and timing printed for each, so you can
see exactly where the time goes instead of it all happening silently inside
one long AMPL call.

Usage:
    python diagnose_embedding.py transporters_pIC50_add_valid_large.csv \
        --smiles-col base_rdkit_smiles --id-col compound_id --timeout 120

Safe to run in a separate terminal while your main AMPL job is still going --
this is a completely independent process and does not touch AMPL, the venv's
internal state, or any output files.
"""
import argparse
import multiprocessing as mp
import time

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


def _embed_worker(smiles, queue):
    """Runs in a subprocess so we can hard-kill it on timeout."""
    try:
        t0 = time.time()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            queue.put(("invalid_smiles", 0.0))
            return
        mol = Chem.AddHs(mol)
        try:
            result = AllChem.EmbedMolecule(mol)
            elapsed = time.time() - t0
            if result == -1:
                queue.put(("embed_failed", elapsed))
            else:
                queue.put(("ok", elapsed))
        except RuntimeError:
            elapsed = time.time() - t0
            queue.put(("runtime_error", elapsed))
    except Exception as e:
        queue.put((f"exception:{e}", time.time() - t0))


def test_one(smiles, timeout):
    queue = mp.Queue()
    p = mp.Process(target=_embed_worker, args=(smiles, queue))
    t0 = time.time()
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return "TIMEOUT", timeout
    elapsed = time.time() - t0
    if not queue.empty():
        status, worker_elapsed = queue.get()
        return status, worker_elapsed
    return "no_result_(crashed?)", elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--smiles-col", default="base_rdkit_smiles")
    ap.add_argument("--id-col", default="compound_id")
    ap.add_argument("--timeout", type=float, default=120.0,
                     help="seconds to wait per molecule before declaring TIMEOUT")
    args = ap.parse_args()

    df = pd.read_csv(args.csv_path)
    print(f"Testing {len(df)} compounds, {args.timeout}s timeout each\n")
    print(f"{'compound_id':<15} {'status':<20} {'seconds':>10}")
    print("-" * 48)

    results = []
    for _, row in df.iterrows():
        cid = row[args.id_col]
        smi = row[args.smiles_col]
        status, elapsed = test_one(smi, args.timeout)
        print(f"{str(cid):<15} {status:<20} {elapsed:>10.2f}")
        results.append((cid, smi, status, elapsed))

    print("\nSummary:")
    total = sum(r[3] for r in results)
    print(f"  Total time: {total:.1f}s")
    slow = [r for r in results if r[3] > 10]
    timeouts = [r for r in results if r[2] == "TIMEOUT"]
    if timeouts:
        print(f"  TIMED OUT ({len(timeouts)}):")
        for cid, smi, status, elapsed in timeouts:
            print(f"    {cid}: {smi[:60]}")
    if slow:
        print(f"  Slow (>10s, {len(slow)}):")
        for cid, smi, status, elapsed in sorted(slow, key=lambda r: -r[3]):
            print(f"    {cid}: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
