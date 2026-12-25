"""Paired 11-by-11 CIFAR teacher-characteristic diagnostics at step 5000."""
import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import torch
import core
import evaluation as ev

N = 16
TIME = [k / 10 for k in range(11)]
SAMPLERS = ("data", "beta_left", "uniform", "beta_right", "noise")
JOBS = [(i, s, k) for k in range(3) for s in SAMPLERS for i in ("EMD", "LMD")]
OUT = ROOT / "results"


@torch.no_grad()
def trajectory(teacher, noise, steps):
    path = [noise.cuda()]
    for j in range(10, 0, -1):
        path.append(ev.integrate(teacher, path[-1], TIME[j], TIME[j-1], steps))
    return torch.stack(path[::-1])


@torch.no_grad()
def prepare(teacher):
    cfg = core.read(ROOT.parent / "results/protocol.json")
    assert core.sha(core.BIG / "teacher.pth") == cfg["teacher_sha256"]
    assert core.sha(core.BIG / "reference_5k_128.pt") == cfg["reference_sha256"]
    ref = ev.reference()
    z = ref["noise"][:N]
    steps = 8
    coarse = trajectory(teacher, z, steps)
    while steps <= 64:
        steps *= 2
        fine = trajectory(teacher, z, steps)
        error = (fine-coarse).square().mean(dim=(1,2,3,4))
        if error.max().item() < 1e-5:
            break
        coarse = fine
    else:
        raise ValueError("Teacher RK4 grid failed refinement")
    endpoint = (fine[0].cpu()-ref["oracle"][:N]).square().mean().item()
    assert endpoint < 1e-5 and torch.isfinite(fine).all()
    core.save(OUT / "trajectory.pt", fine.cpu())
    core.dump(OUT / "reference.json", dict(samples=N, noise_seed=9217, time=TIME,
              rk4_steps_per_tenth=steps, refinement_mse=error.tolist(),
              old_endpoint_mse=endpoint, teacher_sha256=cfg["teacher_sha256"],
              reference_sha256=cfg["reference_sha256"]))


def norm2(v):
    return v.double().flatten(1).square().sum(1).mean().item()


@torch.no_grad()
def evaluate(teacher, worker):
    path = torch.load(OUT / "trajectory.pt", weights_only=True).cuda()
    for idx, job in enumerate(JOBS):
        if idx % 2 != worker:
            continue
        ident, sampler, seed = job
        name = f"{ident}_{sampler}_seed{seed}"
        file = OUT / (name + ".json")
        if file.exists():
            continue
        source = ROOT.parent / ("beta5k/results" if sampler.startswith("beta_") else "results")
        state = torch.load(core.BIG / "budget5k_fp32" / name / "latest.pt",
                           map_location="cpu", weights_only=True, mmap=True)
        assert state["job"] == job and state["step"] == 5000
        assert state["protocol"] == core.sha(source / "protocol.json")
        student = core.Student(teacher, seed)
        student.load_state_dict(state["model"])
        del state
        rows = []
        for j, t in enumerate(TIME):
            z = path[j]
            tt = torch.full_like(z[:,0,0,0], t)
            v = core.velocity(teacher, z, tt)
            for k in range(j+1):
                rr = torch.full_like(tt, TIME[k])
                dt = core.wide(tt-rr)
                if k == j:
                    u = student(z, rr, tt)
                    e = l = u-v
                    end = z
                else:
                    inputs = (z, rr, tt)
                    u, du = torch.func.jvp(student, inputs, (v, torch.zeros_like(rr), torch.ones_like(tt)))
                    _, dr = torch.func.jvp(student, inputs, (torch.zeros_like(z), torch.ones_like(rr), torch.zeros_like(tt)))
                    end = z-dt*u
                    e = u+dt*du-v
                    l = u-dt*dr-core.velocity(teacher, end, rr)
                row = [norm2(end-path[k]), norm2(e), norm2(l)]
                if not all(math.isfinite(x) for x in row):
                    raise ValueError((job,k,j,row))
                rows.append(dict(r=TIME[k], t=t, map_error=row[0], emd_residual=row[1], lmd_residual=row[2]))
        core.dump(file, dict(identity=ident, sampler=sampler, seed=seed, step=5000, samples=N, rows=rows))
        print("complete", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare","worker"])
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    core.setup()
    net = core.load_teacher()
    if args.mode == "prepare":
        prepare(net)
    else:
        evaluate(net, args.gpu)
