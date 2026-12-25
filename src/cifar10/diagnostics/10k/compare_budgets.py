"""Compute within-seed diagnostic changes without conflating generation and training steps."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"cifar10_diagnostics_5k"
KEY=["identity","sampler","seed"]
SERIES={
    "nfe": (["nfe"], ["map_mse","fid_real"]),
    "distribution": (["nfe"], ["pixel_mse","feature_mse","fid_teacher","fid_real"]),
    "regions": (["region"], ["map_mse","eulerian","lagrangian"]),
    "grid": (["r","t"], ["map_mse","eulerian","lagrangian","velocity_mse"]),
    "boundary_integrals": (["field","side"], ["integrated_sq"]),
    "semigroup": (["s"], ["consistency","direct_mse","composed_mse"]),
    "emd_characteristic": (["intervals"], ["relative_l2","actual_mse","integral_mse"]),
}


def compare(name, dimensions, metrics):
    keys=KEY+dimensions
    columns=keys+metrics
    old=pd.read_csv(OLD/f"{name}_per_seed.csv")[columns]
    new=pd.read_csv(ROOT/f"{name}_per_seed.csv")[columns]
    paired=old.merge(new,on=keys,how="outer",validate="one_to_one",indicator=True,suffixes=("_5k","_10k"))
    assert paired["_merge"].eq("both").all(),name
    paired=paired.drop(columns="_merge")
    for field in metrics:
        paired[field+"_delta"]=paired[field+"_10k"]-paired[field+"_5k"]
    paired.to_csv(ROOT/f"{name}_budget_paired.csv",index=False)
    summary=paired.groupby(KEY[:2]+dimensions).agg({c:["mean","std"] for c in paired.columns if c not in keys})
    summary.columns=["_".join(pair) for pair in summary.columns]
    summary.reset_index().to_csv(ROOT/f"{name}_budget_summary.csv",index=False)
    return paired


def main():
    paired={name:compare(name,*spec) for name,spec in SERIES.items()}
    nfe=paired["nfe"]
    assert len(nfe)==120
    names=["data","beta_left","uniform","beta_right","noise"]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for col,identity in enumerate(("EMD","LMD")):
        data=nfe[nfe.identity==identity]
        for row,metric in enumerate(("map_mse","fid_real")):
            ax=axes[row,col]
            for j,sampler in enumerate(names):
                means=data[data.sampler==sampler].groupby("nfe").mean(numeric_only=True)
                ax.plot(means.index,means[metric+"_10k"],"o-",color=f"C{j}",label=sampler)
                ax.plot(means.index,means[metric+"_5k"],":",color=f"C{j}")
            ax.set(xlabel="NFE",ylabel=metric,title=identity,xticks=[1,2,4,8])
            ax.grid(alpha=.2)
    axes[0,1].legend(fontsize=8)
    fig.suptitle("CIFAR-10, 10k (solid) and 5k (dotted) / three paired seeds")
    for ext in ("png","pdf"): fig.savefig(ROOT/f"nfe_5k_vs_10k.{ext}",dpi=170)
    plt.close(fig)
    lines=["# CIFAR-10 diagnostics at 10k","",
           "The primary results use the 30 audited 10k checkpoints. The 5k comparison uses the same fixed Teacher, evaluation noise, time grid and FID statistics.","",
           "| NFE | Lowest Map MSE at 10k | Lowest FID-5K at 10k |","|---:|---|---|"]
    for steps,group in nfe.groupby("nfe"):
        means=group.groupby(KEY[:2]).mean(numeric_only=True)
        cells=[]
        for metric in ("map_mse","fid_real"):
            col=means[metric+"_10k"]
            cells.append(f"{' + '.join(col.idxmin())}, {col.min():.5g}")
        lines.append(f"| {steps} | {' | '.join(cells)} |")
    lines+=["","[Full 10k diagnostics](SUMMARY.md) · [Paired NFE comparison](nfe_budget_paired.csv) · [NFE figure](nfe_5k_vs_10k.png)"]
    (ROOT/"BUDGET_COMPARISON.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
