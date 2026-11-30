"""Join exact HDF5 peak vectors to the saved November DEC/IDEC predictions."""
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results/Material_Validation"
FITS = RESULTS / "researcher_k3_k6_20261116"
OUT = RESULTS / "member_vectors_20261130"
FEATURES = ["mean", "std", "min", "max", "median", "skewness", "excess_kurtosis"]


def main():
    OUT.mkdir(exist_ok=True)
    truth = pd.read_csv(RESULTS / "researcher_truth_20261116_v2/site_truth.csv")
    truth = truth.set_index("sample_idx").sort_index()
    features = np.load(FITS / "inputs.npz")
    np.testing.assert_array_equal(truth.index, np.arange(380))
    np.testing.assert_allclose(truth[["atomic_x", "atomic_y"]], features["xy"])
    sites = truth.join(pd.DataFrame(features["features"], columns=FEATURES))
    sites = sites.join(pd.DataFrame(features["normalized"], columns=["z_" + s for s in FEATURES]))
    peaks = []
    with h5py.File(ROOT / "Data/SyntheticModel_HfO_80pm_vPCFs_65.h5") as archive:
        group = archive["experiments"]
        np.testing.assert_array_equal(features["xy"], group["atomic_positions"][:])
        for i in sites.index:
            array = group["vpcf_peaks"][i].reshape(group["peaks_shapes"][i]).astype(float)
            frame = pd.DataFrame(array, columns=["dy", "dx", "sigma_y", "sigma_x", "ellipticity"])
            frame.insert(0, "peak_idx", np.arange(len(array)))
            frame.insert(0, "sample_idx", i)
            peaks.append(frame)
    pd.concat(peaks).to_csv(OUT / "peak_vectors.csv.gz", index=False)
    sites.to_csv(OUT / "sites.csv")
    members = []
    for k in [3, 6]:
        for method in ["DEC", "IDEC"]:
            for seed in range(42, 47):
                run = FITS / f"k{k}_{method}_{seed}"
                outputs = np.load(run / "learned_outputs.npz")
                pred = pd.read_csv(run / "predictions.csv").set_index("sample_idx").sort_index()
                np.testing.assert_array_equal(pred.index, sites.index)
                q = outputs["probabilities"]
                np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-6)
                np.testing.assert_array_equal(q.argmax(1), pred.cluster)
                table = pred.assign(method=method, k=k, seed=seed)
                for j, col in enumerate(outputs["embeddings"].T):
                    table[f"latent_{j}"] = col
                for j, col in enumerate(q.T):
                    table[f"q_{j}"] = col
                members.append(table)
                if seed != 42:
                    continue
                fig, axes = plt.subplots(k, 3, figsize=(8, 2.45*k), squeeze=False, sharex=True, sharey=True)
                for c in range(k):
                    ids = table.index[table.cluster == c].to_numpy()
                    distances = np.linalg.norm(outputs["embeddings"][ids] - outputs["centers"][c], axis=1)
                    ordered = ids[np.argsort(distances, kind="stable")]
                    for ax, i, role in zip(axes[c], ordered[[0, len(ids)//2, -1]], ["nearest", "median", "farthest"]):
                        p = peaks[i]
                        ax.scatter(p.dx, p.dy, s=4)
                        ax.set_aspect("equal")
                        ax.set_title(f"C{c} {role} · site {i}\n{sites.loc[i,'joint_label']}", fontsize=9)
                fig.supxlabel("Horizontal displacement (vPCF pixels)")
                fig.supylabel("Vertical displacement (vPCF pixels, positive upward in plot)")
                fig.tight_layout()
                fig.savefig(OUT / f"{method}_k{k}_seed42.png", dpi=130)
                plt.close(fig)
    pd.concat(members).to_csv(OUT / "memberships.csv.gz")
    # A single ordinary CSV supports immediate filtering in Excel for the meeting fits.
    meeting = sites.copy()
    for table in members:
        if table.seed.iloc[0] == 42:
            meeting[f"{table.method.iloc[0]}_k{table.k.iloc[0]}"] = table.cluster
    pd.concat(peaks).merge(meeting.reset_index()[["sample_idx", "joint_label", "DEC_k3", "DEC_k6", "IDEC_k3", "IDEC_k6"]],
                           on="sample_idx", validate="many_to_one").to_csv(OUT / "meeting_peak_lookup.csv.gz", index=False)


if __name__ == "__main__":
    main()

