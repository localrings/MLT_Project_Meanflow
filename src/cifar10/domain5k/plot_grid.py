"""Render the paired 5000-update checkpoint diagnostics from the raw evaluations."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

OUT = Path(__file__).resolve().parent / "results"
SAMPLERS = ["data", "beta_left", "uniform", "beta_right", "noise"]
IDS = ["EMD", "LMD"]
METRICS = {"map_error": "Flow map error", "emd_residual": "Eulerian residual",
           "lmd_residual": "Lagrangian residual"}


def table(filename, rows):
    with (OUT / filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    records = []
    means = []
    grids = {metric: np.full((2,5,11,11), np.nan) for metric in METRICS}
    pairs = [(r,t) for t in range(11) for r in range(t+1)]
    for i, ident in enumerate(IDS):
        for s, sampler in enumerate(SAMPLERS):
            seeds = []
            for k in range(3):
                run = json.loads((OUT / f"{ident}_{sampler}_seed{k}.json").read_text())
                assert (run["step"],run["samples"],run["identity"],run["sampler"],run["seed"]) == (5000,16,ident,sampler,k)
                assert [(round(10*v["r"]),round(10*v["t"])) for v in run["rows"]] == pairs
                seeds.append(run["rows"])
                for row in run["rows"]:
                    assert all(np.isfinite(row[m]) and row[m]>=0 for m in METRICS)
                    if row["r"] == row["t"]:
                        assert row["map_error"] == 0 and row["emd_residual"] == row["lmd_residual"]
                    rec = dict(identity=ident,sampler=sampler,seed=k,**row)
                    rec.update({m+"_per_coordinate":row[m]/3072 for m in METRICS})
                    records.append(rec)
            for j,(r,t) in enumerate(pairs):
                row = dict(identity=ident,sampler=sampler,r=r/10,t=t/10)
                for m in METRICS:
                    v = np.array([seed[j][m] for seed in seeds])
                    grids[m][i,s,t,r] = row[m] = v.mean()
                    row[m+"_seed_sd"] = v.std(ddof=1)
                    row[m+"_per_coordinate"] = v.mean()/3072
                means.append(row)
    table("grid_per_seed.csv",records)
    table("grid_means.csv",means)
    for m,grid in grids.items():
        fig,axes = plt.subplots(2,5,figsize=(13,5.7),sharex=True,sharey=True,layout="constrained")
        norm = PowerNorm(.35,vmin=0,vmax=np.nanmax(grid))
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#f0f0f0")
        for i,ident in enumerate(IDS):
            for s,sampler in enumerate(SAMPLERS):
                ax = axes[i,s]
                im = ax.imshow(grid[i,s],origin="lower",extent=(-.05,1.05,-.05,1.05),
                               norm=norm,cmap=cmap,interpolation="nearest")
                if i==0:
                    ax.set_title(sampler.replace("_","-").capitalize())
                if i==1:
                    ax.set_xlabel("r (destination)")
                if s==0:
                    ax.set_ylabel(f"{ident} student\nt (source)")
                ax.set(xticks=[0,.5,1],yticks=[0,.5,1])
        fig.colorbar(im,ax=axes,label="Mean squared norm",shrink=.85)
        fig.suptitle(f"CIFAR-10   |   {METRICS[m]}   |   5,000 updates\n"
                     "3 training seeds   /   16 shared teacher trajectories",fontsize=14)
        fig.savefig(OUT/(m+".png"),dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    main()
