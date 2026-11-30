"""Resume the November original-image experiment from the verified clean raster replay."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEST = RESULTS / "original_noise_20261130"
COUNTS = [10, 30, 100, 300, 1000]
SEEDS = [101, 202, 303, 404, 505]


def extract(job):
    import sys
    producer, image_file, label, index, count, seed = job
    sys.path.insert(0, producer)
    from vpcffit.vpcffit import create_vpcfs_images
    path = DEST / f"{label}_{count}_{seed}.json"
    image = np.load(image_file)
    rng = np.random.default_rng(np.random.SeedSequence([seed, count, index]))
    raster = rng.poisson(image / image.max() * count) * image.max() / count
    row = dict(label=label, stage="poisson", counts=count, seed=seed)
    try:
        result = create_vpcfs_images((raster, .1), vpcf_pixel_size=.02,
                                     fit_atom_gaussian=True, method="gauss")
        row.update(status="ok", peaks=np.asarray(result[1]).tolist())
    except Exception as exc:
        row.update(status="failed", error=repr(exc))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, separators=(",", ":")))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--producer", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    images = sorted(RESULTS.glob("original_haadf_clean_20261116_shard*/*_clean_image.npy"),
                    key=lambda p: p.name)
    labels = [p.name.removesuffix("_clean_image.npy") for p in images]
    library = ROOT.parents[1] / "Unused Data/data/saved_vpcfs/HfO_vPCFs_from_simulation_maxIndex1.json"
    assert labels == sorted(json.loads(library.read_text()))
    DEST.mkdir(exist_ok=True)
    jobs = []
    for count in reversed(COUNTS):
        for seed in SEEDS:
            for index, (label, path) in enumerate(zip(labels, images)):
                target = DEST / f"{label}_{count}_{seed}.json"
                if target.exists():
                    continue
                pilot = RESULTS / "original_haadf_noise_pilot_20261116" / f"{label}_poisson_{count}_{seed}.json"
                if pilot.exists():
                    old = json.loads(pilot.read_text())
                    assert (old["label"], old["counts"], old["seed"]) == (label, count, seed)
                    target.write_text(json.dumps(old, separators=(",", ":")))
                else:
                    jobs.append((args.producer, path, label, index, count, seed))
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(extract, jobs, chunksize=1):
            pass


if __name__ == "__main__":
    main()

