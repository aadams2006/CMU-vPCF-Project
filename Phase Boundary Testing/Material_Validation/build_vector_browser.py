"""Build an offline HTML inspector from the verified cluster exports."""
import base64
import gzip
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "Results/Material_Validation/member_vectors_20261130"


def build():
    peaks = pd.read_csv(ROOT / "peak_vectors.csv.gz", float_precision="round_trip")
    sites = pd.read_csv(ROOT / "sites.csv").set_index("sample_idx")
    fits = pd.read_csv(ROOT / "memberships.csv.gz")
    records = []
    for i, group in peaks.groupby("sample_idx"):
        site = sites.loc[i]
        records.append({"truth":site.joint_label, "xy":[site.atomic_x,site.atomic_y],
                        "peaks":group.iloc[:,2:].values.tolist()})
    meeting = {}
    for (method,k), rows in fits[fits.seed==42].groupby(["method","k"]):
        rows = rows.set_index("sample_idx").loc[sites.index]
        meeting[f"{method} K={k}"] = {"clusters":rows.cluster.tolist(),
                                      "q":rows[[f"q_{j}" for j in range(k)]].values.tolist()}
    packed = gzip.compress(json.dumps([records,meeting], separators=(",", ":")).encode(), mtime=0)
    template = Path(__file__).with_name("member_browser_template.html").read_text(encoding="utf-8")
    (ROOT / "inspect_vectors.html").write_text(template.replace("PAYLOAD_HERE",base64.b64encode(packed).decode()),
                                               encoding="utf-8")


if __name__=="__main__":
    build()

