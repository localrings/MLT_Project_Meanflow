import csv
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent))
import core
from beta5k import core as beta
import experiment_10k as train
import torch

OUT = ROOT / "results"
SAMPLERS = ("data", "beta_left", "uniform", "beta_right", "noise")
JOBS = [(i, s, k) for k in range(3) for s in SAMPLERS for i in ("EMD", "LMD")]


def draw(data, gen, sampler, n):
    original = beta if sampler.startswith("beta_") else core
    return original.draw(data, gen, sampler, n)


def check_state(path, job, digest, step):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert state["job"] == job and state["step"] == step and state["protocol"] == digest
    assert state["model"] and state["optimizer"]["state"]
    for group in state["optimizer"]["param_groups"]:
        assert group["lr"] == 1e-4
        for param in group["params"]:
            adam = state["optimizer"]["state"][param]
            assert adam["step"].item() == step and adam["exp_avg"].shape == adam["exp_avg_sq"].shape
    assert all(state[key].numel() for key in ("rng", "global_cpu_rng", "global_cuda_rng"))
    assert [r["step"] for r in state["history"]] == list(range(500, step+1, 500))
    return state["rng"].clone()


def audit():
    assert core.VOLUME.is_dir() and os.access(core.VOLUME,os.W_OK)
    dirs = {"base": ROOT.parent, "beta": ROOT.parent / "beta5k"}
    parents = {}
    for kind, d in dirs.items():
        path = d / "results/protocol.json"
        cfg = core.read(path)
        parents[kind] = core.sha(path)
        for name, value in cfg["sources"].items():
            assert core.sha(d / name) == value, name
    cfg = core.read(dirs["base"] / "results/protocol.json")
    for filename, key in (("teacher.pth","teacher_sha256"),("reference_5k_128.pt","reference_sha256"),
                          ("real_stats.npz","fid_stats_sha256")):
        assert core.sha(core.BIG / filename) == cfg[key]
    assert cfg["precision"] == "fp32" and cfg["effective_batch"] == 128 and cfg["micro"] == 16
    paired = {}
    for job in JOBS:
        kind = "beta" if job[1].startswith("beta_") else "base"
        name = train.name(job)
        path = core.BIG / "budget5k_fp32" / name / "latest.pt"
        rng = check_state(path, job, parents[kind], 5000)
        assert torch.equal(rng, paired.setdefault(job[2], rng))
        assert core.read(dirs[kind] / "results" / name / "done.json")["updates"] == 5000
    cfg.update(steps=10000, start_step=5000, jobs=[list(j) for j in JOBS], parents=parents,
               evaluation="1-NFE coordinate Map MSE every 500; FID-5K at 5000 and 10000",
               continuation_sources={p.name:core.sha(p) for p in ROOT.glob("*.py")})
    protocol = OUT / "protocol.json"
    if protocol.exists():
        assert core.read(protocol) == cfg
    else:
        core.dump(protocol,cfg)
    print("Verified 30 checkpoints at step 5000, Adam, RNG, paired streams and reference.", flush=True)


def write_table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    rows = []
    digest = core.sha(OUT / "protocol.json")
    paired = {}
    for job in JOBS:
        name = train.name(job)
        rng = check_state(core.BIG / "budget10k_fp32" / name / "latest.pt", job, digest, 10000)
        assert torch.equal(rng, paired.setdefault(job[2], rng))
        done = core.read(OUT / name / "done.json")
        hist = core.read(OUT / name / "history.json")
        assert done["updates"] == 10000 and done["quality"]["1"]["fid_n"] == 5000
        assert len(hist) == 20 and hist[9]["step"] == 5000 and hist[-1]["step"] == 10000
        rows.append(dict(identity=job[0], sampler=job[1], seed=job[2],
                         map_mse_5k=hist[9]["map_mse"], map_mse_10k=hist[-1]["map_mse"],
                         fid5k_at_5k=hist[9]["fid5k"], fid5k_at_10k=hist[-1]["fid5k"],
                         continuation_gpu_hours=(hist[-1]["train_seconds"]-hist[9]["train_seconds"])/3600))
    write_table("per_seed_30.csv", rows)
    summary = []
    for i in ("EMD","LMD"):
        for s in SAMPLERS:
            group = [r for r in rows if (r["identity"],r["sampler"]) == (i,s)]
            row = dict(identity=i, sampler=s, seeds=len(group))
            for metric in ("map_mse_5k","map_mse_10k","fid5k_at_5k","fid5k_at_10k"):
                values = [r[metric] for r in group]
                row[metric+"_mean"] = statistics.mean(values)
                row[metric+"_sd"] = statistics.stdev(values)
            summary.append(row)
    write_table("summary_30.csv", summary)


if __name__ == "__main__":
    train.OUT, train.NSTEP, train.JOBS, train.draw = OUT, 10000, JOBS, draw
    core.setup()
    if sys.argv[1] == "worker":
        train.worker(int(sys.argv[2]))
    elif sys.argv[1] == "audit":
        audit()
    elif sys.argv[1] == "report":
        report()
