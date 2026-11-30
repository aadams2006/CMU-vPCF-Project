"""Score original-image extractions; default mode requires the complete crossed design."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from full_noise_sweep import COUNTS, SEEDS, DEST, RESULTS
from shift_and_tune import CHECKPOINT, LIBRARY, ReferenceEncoder, classify, family, graph

OUT = RESULTS / "original_noise_scored_20261130"


def differences(clean, noisy):
    # Exclude the synthetic/central displacement from this structural comparison.
    a = clean[np.linalg.norm(clean[:, :2], axis=1) > 1e-8]
    b = noisy[np.linalg.norm(noisy[:, :2], axis=1) > 1e-8]
    spacing = np.median(cKDTree(a[:, :2]).query(a[:, :2], k=2)[0][:, 1])
    gate = spacing / 4
    distances = cdist(a[:, :2], b[:, :2])
    penalty = (len(a) + len(b) + 1)*gate
    i, j = linear_sum_assignment(np.where(distances <= gate, distances, penalty))
    valid = distances[i, j] <= gate
    i, j = i[valid], j[valid]
    return dict(gate_px=gate, matched=len(i), missing=len(a)-len(i), extra=len(b)-len(j),
                mean_shift_px=distances[i,j].mean() if len(i) else np.nan,
                mean_abs_width_change_px=np.abs(a[i,2:4]-b[j,2:4]).mean() if len(i) else np.nan)


def main(snapshot=False):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    model = ReferenceEncoder(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    clean = {r["label"]:r for p in RESULTS.glob("original_haadf_clean_20261116_shard*/*_clean_0_-1.json")
             for r in [json.loads(p.read_text())]}
    labels = set(json.loads(LIBRARY.read_text()))
    assert labels == set(clean)
    expected = {(label,c,s) for label in labels for c in COUNTS for s in SEEDS}
    available = [json.loads(p.read_text()) for p in sorted(DEST.glob("*.json"))]
    keys = {(r["label"],r["counts"],r["seed"]) for r in available}
    assert len(available)==len(keys) and keys <= expected
    if not snapshot and keys != expected:
        raise ValueError(f"Only {len(keys)} of {len(expected)} noisy records available")
    rows = []
    for r in [*clean.values(), *available]:
        label = r["label"]
        row = {k:r[k] for k in ["label","stage","counts","seed","status"]}
        row.update(prediction="__failed__",joint=False,family=False,error=r.get("error",""))
        if r["status"]=="ok":
            p = np.asarray(r["peaks"])
            row.update(differences(np.asarray(clean[label]["peaks"]), p))
            try:
                g = graph(label, p, checkpoint["config"])
                pred = classify(model,[g],checkpoint["prototypes"],checkpoint["classes"])[0]
                row.update(prediction=pred, joint=pred==label, family=family(pred)==family(label))
            except ValueError as exc:
                row.update(status="graph_failed",error=str(exc))
        rows.append(row)
    df = pd.DataFrame(rows)
    assert df.loc[df.stage=="clean","joint"].sum()==51
    df.to_csv(OUT / "predictions.csv",index=False)
    noisy = df[df.stage=="poisson"].copy()
    noisy["failure"] = noisy.status != "ok"
    summary = noisy.groupby(["counts","seed"]).agg(n=("joint","size"), joint=("joint","mean"),
                                                    family=("family","mean"), failures=("failure","sum"))
    summary.to_csv(OUT / "per_seed.csv")
    noisy.groupby(["counts","family"])[["matched","missing","extra","mean_shift_px","mean_abs_width_change_px"]].agg(
        ["count","median"]).to_csv(OUT / "diagnostics_by_outcome.csv")
    (OUT / "coverage.json").write_text(json.dumps(dict(completed=len(keys), expected=len(expected),
        clean=len(clean), complete=keys==expected, fails=int(noisy.failure.sum())), indent=2))
    if keys==expected:
        with gzip.open(OUT / "extracted_peaks.jsonl.gz", "wt", encoding="utf-8") as stream:
            for record in [*clean.values(), *available]:
                stream.write(json.dumps({k:v for k,v in record.items() if k != "source_hashes"},
                                        separators=(",", ":")) + "\n")
        manifest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(RESULTS.glob("original_haadf_clean_20261116_shard*/*_clean_image.npy"))}
        assert len(manifest) == 51
        (OUT / "clean_raster_sha256.json").write_text(json.dumps(manifest, indent=2))
        lines = ["# Original HAADF noise sweep", "",
                 "All 51 clean replay controls were correct for family and exact phase/view. "
                 "Each count level below comprises 51 references with five independent noise draws per reference. "
                 "SD describes variation across the five seed-level accuracies.", "",
                 "| Expected counts | Exact correct / 255 | Exact mean ± SD | Family correct / 255 | Family mean ± SD | Failures |",
                 "|---:|---:|---:|---:|---:|---:|"]
        for count, block in noisy.groupby("counts"):
            per_seed = summary.xs(count)
            lines.append(f"| {count} | {block.joint.sum()} | {block.joint.mean():.1%} ± {per_seed.joint.std():.1%} "
                         f"| {block.family.sum()} | {block.family.mean():.1%} ± {per_seed.family.std():.1%} | {block.failure.sum()} |")
        lines.extend(["", "Missing and extra peaks use a one-to-one spatial match to each reference's matched clean extraction. "
                      "Per-count medians by correct versus incorrect family are in diagnostics_by_outcome.csv. "
                      "The raw fitted peak arrays, scored predictions and noise-seed breakdown are archived beside this report. "
                      "These measurements describe repeated observations of the same library references."])
        (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        fig, ax = plt.subplots(figsize=(7,4))
        for key in ["joint","family"]:
            groups = summary[key].groupby(level=0)
            ax.errorbar(COUNTS, groups.mean(), yerr=groups.std(), marker="o", label=key)
        ax.axhline(1, color="gray", linestyle=":",label="matched clean")
        ax.set(xscale="log",xlabel="Expected counts at brightest pixel",ylabel="Fraction correct (mean Â± seed SD)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "noise_curve.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true")
    main(parser.parse_args().snapshot)

