"""Frozen coordinate perturbations and reference-disjoint encoder selection."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pignn.encoder import ReferenceEncoder, batch_graphs, nearest_prototypes
from pignn.graphs import peak_graph
from pignn.training import train_reference

OUT = ROOT / "results/shift_tuning_20261130"
CHECKPOINT = ROOT / "results/bootstrap_reference_v1/encoder/reference_encoder.pt"
LIBRARY = ROOT.parents[1] / "Unused Data/data/saved_vpcfs/HfO_vPCFs_from_simulation_maxIndex1.json"


def family(label):
    return label.rsplit("_", 1)[0]


def graph(label, peaks, cfg):
    return peak_graph(peaks, {"label": label}, cfg["coordinate_scale"], cfg["neighbors"], cfg["peak_schema"])


@torch.inference_mode()
def embed(model, graphs):
    return torch.cat([model(batch_graphs(graphs[i:i+8]))[0] for i in range(0, len(graphs), 8)])


def transformed(peaks, mode, size, direction):
    raw = peaks.copy()
    active = np.linalg.norm(raw[:, :2], axis=1) > 1e-8
    if mode == "offset":
        raw[active, :2] += np.asarray(direction) * size
    elif mode == "rotation":
        angle = np.deg2rad(size)
        matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        raw[active, :2] = raw[active, :2] @ matrix.T
    elif mode == "translated_frame":
        # Move both the peak cloud and its measured origin, then form displacements.
        raw[:, :2] = (raw[:, :2] + size) - size
    return raw


def classify(model, graphs, centers, classes):
    best, _ = nearest_prototypes(embed(model, graphs), centers)
    return [classes[i] for i in best.tolist()]


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    saved = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    baseline = ReferenceEncoder(**cfg)
    baseline.load_state_dict(saved["state_dict"])
    baseline.eval()
    raw = {k: np.array(v["$array"], dtype=float) for k, v in sorted(json.loads(LIBRARY.read_text()).items())}
    labels = list(raw)
    def queries(subset, mode="clean", size=0, direction=(0, 0)):
        return [graph(k, transformed(raw[k], mode, size, direction), cfg) for k in subset]
    conditions = [("clean", 0, (0, 0)), ("translated_frame", 8, (1, 1))]
    conditions += [("offset", s, d) for s in [.5, 1, 2, 4, 8] for d in [(0, 1), (0, -1), (1, 0), (-1, 0)]]
    conditions += [("rotation", s, (0, 0)) for s in [-90, -5, 5, 90, 180]]
    rows = []
    for mode, size, direction in conditions:
        pred = classify(baseline, queries(labels, mode, size, direction), saved["prototypes"], saved["classes"])
        for label, guess in zip(labels, pred):
            rows.append(dict(label=label, condition=mode, magnitude=size, dy=direction[0], dx=direction[1],
                             prediction=guess, joint=label == guess, family=family(label)==family(guess)))
    df = pd.DataFrame(rows)
    assert df[df.condition=="clean"].joint.all()
    df.to_csv(OUT / "frozen_predictions.csv", index=False)
    df.groupby(["condition","magnitude"])[["joint","family"]].agg(["mean","size"]).to_csv(OUT / "frozen_summary.csv")
    # Balance each family across fit/development/final partitions.
    rng = np.random.default_rng(1130)
    groups = {"fit": [], "development": [], "final": []}
    for name in sorted(set(map(family, labels))):
        members = rng.permutation([k for k in labels if family(k)==name]).tolist()
        n = max(1, len(members)//4)
        assert len(members) > 2*n
        for key, part in zip(groups, [members[2*n:], members[:n], members[n:2*n]]):
            groups[key].extend(part)
    (OUT / "split.json").write_text(json.dumps(groups, indent=2))
    train = sorted(groups["fit"])
    controls = [("clean", 0, (0,0)), *[("offset", 2, d) for d in [(0,1),(0,-1),(1,0),(-1,0)]]]
    def evaluate(model, subset, split, trial):
        centers = embed(model, queries(train))
        records = []
        for mode, size, d in controls:
            guesses = classify(model, queries(subset, mode, size, d), centers, train)
            for key, guess in zip(subset, guesses):
                records.append(dict(trial=trial, split=split, label=key, true_family=family(key), mode=mode,
                                    dy=d[0], dx=d[1], prediction=guess, correct=family(key)==family(guess)))
        return records
    results, scores = [], []
    winner, winner_score = None, -1
    for trial, (weight, jitter) in enumerate(itertools.product([.1, 0., 1.], [.002, .01])):
        config = dict(cfg, geometry_weight=weight, jitter_std=jitter)
        model, _, _, _, history, _ = train_reference(queries(train), config)
        records = evaluate(model, sorted(groups["development"]), "development", trial)
        results.extend(records)
        score = pd.DataFrame(records).groupby(["true_family","mode"]).correct.mean().mean()
        scores.append(dict(trial=trial, geometry_weight=weight, jitter_std=jitter, epochs=config["epochs"],
                           validation_macro_family=score, final_loss=history[-1]["loss"]))
        if trial == 0:
            control = model
        if score > winner_score:
            winner, winner_score = (trial, model, config), score
        print(scores[-1], flush=True)
    trial, model, config = winner
    for number, selected in [(0, control), (trial, model)] if trial else [(0, control)]:
        results.extend(evaluate(selected, sorted(groups["final"]), "final", number))
    pd.DataFrame(scores).to_csv(OUT / "trials.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "retrieval_predictions.csv", index=False)
    torch.save(dict(state_dict=model.state_dict(), config=config, classes=train,
                    prototypes=embed(model, queries(train))), OUT / "selected_encoder.pt")
    (OUT / "selection.json").write_text(json.dumps(dict(selected_trial=trial,
        checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        criterion="equal weight per family and per clean/offset condition, earliest trial breaks ties"), indent=2))


if __name__ == "__main__":
    main()

