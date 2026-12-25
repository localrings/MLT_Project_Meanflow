"""Prepare the isolated CIFAR Beta extension and summarize the five samplers."""
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

import core


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "results"
OUT = core.OUT
SAMPLERS = ("data", "beta_left", "uniform", "beta_right", "noise")


def prepare():
    parent = core.read(BASE / "protocol.json")
    assert parent["precision"] == "fp32" and parent["steps"] == 5000
    assert parent["seeds"] == [0, 1, 2] and parent["effective_batch"] == 128
    for file, digest in parent["sources"].items():
        assert core.sha(ROOT.parent / file) == digest, file
    for file in ("experiment.py", "evaluation.py", "precision_profile.py", "setup_model.py"):
        assert core.sha(ROOT / file) == parent["sources"][file], file
    for file, field in (("teacher.pth", "teacher_sha256"), ("reference_5k_128.pt", "reference_sha256"),
                        ("real_stats.npz", "fid_stats_sha256")):
        assert core.sha(core.BIG / file) == parent[field], file
    locations = (torch.arange(100000, dtype=torch.float32) + 0.5) / 100000
    left = core.beta_location(locations, "beta_left")
    right = core.beta_location(locations, "beta_right")
    assert torch.equal(left, 1 - right)
    assert 0 <= left.min() and left.max() <= 1
    assert abs(left.mean().item() - 1 / 6) < 1e-5
    assert abs(right.mean().item() - 5 / 6) < 1e-5
    cfg = dict(parent, jobs=core.JOBS, parent_protocol_sha256=core.sha(BASE / "protocol.json"),
               samplers={"beta_left": [1, 5], "beta_right": [5, 1]},
               sources={p.name: core.sha(p) for p in ROOT.glob("*.py")})
    path = OUT / "protocol.json"
    if path.exists():
        assert core.read(path) == json.loads(json.dumps(cfg))
    else:
        core.dump(path, cfg)
    print("Verified parent sources, shared assets and mirrored Beta sampler.", flush=True)


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    rows = []
    for seed in range(3):
        baseline_rng = None
        for sampler in SAMPLERS:
            directory = OUT if sampler.startswith("beta_") else BASE
            digest = core.sha(directory / "protocol.json")
            for identity in ("EMD", "LMD"):
                name = f"{identity}_{sampler}_seed{seed}"
                done = core.read(directory / name / "done.json")
                history = core.read(directory / name / "history.json")
                cp = torch.load(core.BIG / "budget5k_fp32" / name / "latest.pt",
                                mmap=True, map_location="cpu", weights_only=True)
                assert cp["job"] == (identity, sampler, seed) and cp["protocol"] == digest
                assert cp["step"] == done["updates"] == 5000
                assert cp["optimizer"]["state"] and all(
                    v["step"].item() == 5000 for v in cp["optimizer"]["state"].values())
                assert all(cp[k].numel() for k in ("rng", "global_cpu_rng", "global_cuda_rng"))
                if baseline_rng is None:
                    baseline_rng = cp["rng"].clone()
                assert torch.equal(baseline_rng, cp["rng"])
                assert [r["step"] for r in history] == list(range(500, 5001, 500))
                assert [r["map_mse"] for r in history] == [r["map_mse"] for r in cp["history"]]
                quality = done["quality"]["1"]
                assert quality["fid_n"] == 5000 and quality["nfe"] == 1
                rows.append(dict(identity=identity, sampler=sampler, seed=seed,
                                 map_mse=history[-1]["map_mse"], fid5k=quality["fid"],
                                 gpu_hours=done["train_gpu_hours"]))
                del cp
    write_csv("per_seed_30.csv", rows)
    summary = []
    for identity in ("EMD", "LMD"):
        for sampler in SAMPLERS:
            matches = [r for r in rows if (r["identity"], r["sampler"]) == (identity, sampler)]
            row = dict(identity=identity, sampler=sampler, seeds=len(matches))
            for metric in ("map_mse", "fid5k"):
                values = [r[metric] for r in matches]
                row[metric + "_mean"] = statistics.mean(values)
                row[metric + "_sd"] = statistics.stdev(values)
            summary.append(row)
    write_csv("summary_30.csv", summary)


if __name__ == "__main__":
    {"prepare": prepare, "report": report}[sys.argv[1]]()
