"""Summarize all six diagnostic experiments and regenerate every figure."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
SAMPLERS=["data","beta_left","uniform","beta_right","noise"]
IDS=["EMD","LMD"]
KEY=["identity","sampler","seed"]
NFE=json.loads((ROOT/"config.json").read_text())["nfe"]


def read(path):
    return json.loads(path.read_text())


def table(name,df):
    df.to_csv(ROOT/(name+".csv"), index=False)


def summarize(name,df,extra,metrics):
    table(name+"_per_seed",df)
    mean=df.groupby(KEY[:2]+extra)[metrics].agg(["mean","std"])
    mean.columns=["_".join(col) for col in mean.columns]
    table(name+"_mean_sd",mean.reset_index())


def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(ROOT/(name+"."+ext),dpi=165,bbox_inches="tight")
    plt.close(fig)


def lines(df,x,fields,name,logx=False):
    fig,axes=plt.subplots(len(fields),2,figsize=(11,3.6*len(fields)),squeeze=False,layout="constrained")
    for axrow,field in zip(axes,fields):
        for ax,identity in zip(axrow,IDS):
            for s in SAMPLERS:
                part=df[(df.identity==identity)&(df.sampler==s)].groupby(x)[field]
                mu=part.mean()
                sd=part.std()
                ax.plot(mu.index,mu,"o-",label=s,ms=4)
                ax.fill_between(mu.index.to_numpy(),(mu-sd).to_numpy(),(mu+sd).to_numpy(),alpha=.09)
            if logx:
                ax.set_xscale("log",base=2)
                ax.set_xticks(NFE,labels=NFE)
            ax.set(xlabel=x,ylabel=field,title=identity)
            ax.grid(alpha=.2)
    axes[0,1].legend(fontsize=8)
    save(fig,name)


def heatmap(grid,field):
    means=grid.groupby(["identity","sampler","t","r"])[field].mean()
    norm=PowerNorm(.35,vmin=0,vmax=means.max())
    fig,axes=plt.subplots(2,5,figsize=(13,5.6),sharex=True,sharey=True,layout="constrained")
    for i,identity in enumerate(IDS):
        for j,s in enumerate(SAMPLERS):
            vals=means.loc[identity,s].unstack("r").sort_index()
            ax=axes[i,j]
            im=ax.imshow(vals,origin="lower",extent=(-.05,1.05,-.05,1.05),norm=norm,cmap="viridis",interpolation="nearest")
            ax.set(xticks=[0,.5,1],yticks=[0,.5,1])
            if i==0: ax.set_title(s)
            if i==1: ax.set_xlabel("r (destination)")
            if j==0: ax.set_ylabel(identity+" / t (source)")
    fig.colorbar(im,ax=axes,label="Per-coordinate mean square",shrink=.85)
    fig.suptitle("CIFAR-10  /  5000 updates  /  256 teacher trajectories  /  "+field)
    save(fig,"heatmap_"+field)


def main():
    nfe=[]; grid=[]; semigroup=[]; quad=[]
    for i in IDS:
        for s in SAMPLERS:
            for k in range(3):
                unit=ROOT/"raw"/f"{i}_{s}_seed{k}"
                assert read(unit/"done.json")==dict(job=[i,s,k],step=5000)
                tag=dict(identity=i,sampler=s,seed=k)
                for n in NFE:
                    nfe.append(dict(**tag,**read(unit/f"nfe_{n}.json")))
                for file,dst in [("grid",grid),("semigroup",semigroup)]+([("characteristic",quad)] if i=="EMD" else []):
                    dst.extend(dict(**tag,**r) for r in read(unit/(file+".json")))
    b,g,e,q=map(pd.DataFrame,(nfe,grid,semigroup,quad))
    assert (len(b),len(g),len(e),len(q))==(30*len(NFE),1980,270,75)
    summarize("nfe",b,["nfe"],["map_mse","fid_real","inference_seconds","ms_per_image"])
    summarize("distribution",b,["nfe"],["pixel_mse","feature_mse","fid_teacher","fid_real"])
    summarize("grid",g,["r","t"],["map_mse","eulerian","lagrangian","velocity_mse"])
    summarize("semigroup",e,["s"],["consistency","direct_mse","composed_mse"])
    summarize("emd_characteristic",q,["intervals"],["actual_mse","integral_mse","vector_difference_mse","relative_l2","cosine"])
    a=read(ROOT/"teacher_audit.json")
    table("teacher_reference",pd.DataFrame([a]))
    fig,ax=plt.subplots(figsize=(5,5),layout="constrained")
    ax.imshow(plt.imread(ROOT/"teacher_samples.png"),interpolation="nearest")
    ax.axis("off")
    ax.set_title(f"Frozen FM teacher  /  RK4-{a['steps']}  /  FID-5K {a['teacher_fid5k']:.2f}")
    save(fig,"teacher_samples_labeled")
    d=g[g.r<g.t]
    diagonal=g[g.r==g.t]
    assert (diagonal.map_mse==0).all() and diagonal.velocity_mse.notna().all()
    summarize("velocity_diagonal",diagonal,["t"],["velocity_mse"])
    region=[]
    for name,selection in dict(full=(d.r==0)&(d.t==1),data=d.r==0,noise=d.t==1,
                               interior=(d.r>0)&(d.t<1),all=d.r<d.t).items():
        region.append(d[selection].groupby(KEY)[["map_mse","eulerian","lagrangian"]].mean().reset_index().assign(region=name))
    reg=pd.concat(region,ignore_index=True)
    summarize("regions",reg,["region"],["map_mse","eulerian","lagrangian"])
    full=g.groupby(KEY)[["eulerian","lagrangian"]].mean().reset_index()
    summarize("residual_full_grid",full,[],["eulerian","lagrangian"])
    bounds=[]
    for key,sub in g.groupby(KEY):
        for field in ("eulerian","lagrangian"):
            for side in ("data","noise"):
                series=(sub[sub.r==0].set_index("t") if side=="data" else sub[sub.t==1].set_index("r")).sort_index()[field]
                matched="data" if field=="eulerian" else "noise"
                bounds.append(dict(zip(KEY,key))|dict(field=field,side=side,role="matched" if side==matched else "mismatched",
                              training_boundary="matched" if side==("data" if key[0]=="EMD" else "noise") else "mismatched",
                              integrated_sq=float(np.trapz(series.to_numpy(),series.index.to_numpy()))))
    bounds=pd.DataFrame(bounds)
    summarize("boundary_integrals",bounds,["field","side","role"],["integrated_sq"])
    corr=[]
    def correlations(df,field,label):
        df=df.merge(b[b.nfe==1][KEY+["map_mse"]].rename(columns={"map_mse":"one_step"}),on=KEY,validate="one_to_one")
        for cohort,sub in [("all",df)]+list(df.groupby("identity")):
            rho=spearmanr(sub[field],sub.one_step).statistic
            corr.append(dict(cohort=cohort,metric=label,n=len(sub),spearman=rho,pearson=sub[field].corr(sub.one_step)))
    for field in ("eulerian","lagrangian"):
        correlations(full,field,"full_grid_"+field)
        for area in reg.region.unique():
            correlations(reg[reg.region==area],field,area+"_"+field)
        for side in ("data","noise"):
            correlations(bounds[(bounds.field==field)&(bounds.side==side)],"integrated_sq",field+"_integral_"+side)
    table("residual_map_correlations",pd.DataFrame(corr))
    # Per-seed contrasts preserve pairing both across NFE and across samplers.
    contrasts=[]
    for (i,k),sub in b.groupby(["identity","seed"]):
        vals=sub.set_index(["sampler","nfe"])
        for s in SAMPLERS:
            for n in NFE:
                anchor="data" if i=="EMD" else "noise"
                for field in ("map_mse","fid_real","pixel_mse","feature_mse","fid_teacher"):
                    value=vals.loc[(s,n),field]
                    for contrast,reference in (("minus_one_nfe",vals.loc[(s,1),field]),
                                              ("minus_matched_anchor",vals.loc[(anchor,n),field]),
                                              ("gain_vs_anchor",(vals.loc[(s,1),field]-vals.loc[(anchor,1),field])+vals.loc[(anchor,n),field])):
                        contrasts.append(dict(identity=i,sampler=s,seed=k,nfe=n,metric=field,contrast=contrast,delta=value-reference))
    summarize("paired_contrasts",pd.DataFrame(contrasts),["nfe","metric","contrast"],["delta"])
    for field in ("map_mse","eulerian","lagrangian"):
        heatmap(g,field)
    lines(b,"nfe",["map_mse","fid_real"],"nfe_comparison",True)
    lines(e,"s",["consistency","composed_mse","direct_mse"],"semigroup_curves")
    lines(diagonal,"t",["velocity_mse"],"diagonal_velocity")
    lines(b,"nfe",["pixel_mse","feature_mse","fid_teacher","fid_real"],"distribution_curves",True)
    fig,ax=plt.subplots(layout="constrained")
    for s in SAMPLERS:
        qq=q[q.sampler==s].groupby("intervals").relative_l2.mean()
        ax.plot(qq.index,qq,"o-",label=s)
    ax.set(xscale="log",yscale="log",xlabel="Trapezoidal subintervals",ylabel="Relative vector L2 discrepancy")
    ax.legend()
    save(fig,"characteristic_refinement")
    means=b.groupby(["identity","sampler","nfe"]).mean(numeric_only=True)
    lines_out=["# CIFAR-10 历史 5k checkpoint 诊断","","## 实测结果","",
        f"全部 30 个模型、{len(b)} 个 NFE 配置完成。Teacher FID-5K = {a['teacher_fid5k']:.3f}。固定 16 个噪声上，历史 RK4 与步数加倍后的逐坐标 MSE 为 {a['coarse_refined_mse']:.4g}。",
        "","|训练目标|采样|1→8 NFE 的 Map MSE|1→8 NFE 的 FID-5K|","|---|---|---:|---:|"]
    for i in IDS:
        for s in SAMPLERS:
            x,y=means.loc[(i,s,1)],means.loc[(i,s,8)]
            lines_out.append(f"|{i}|{s}|{x.map_mse:.5f} → {y.map_mse:.5f}|{x.fid_real:.2f} → {y.fid_real:.2f}|")
    lines_out+=["","## 数据支持的结论",""]
    for i in IDS:
        for metric in ("map_mse","fid_real"):
            x=means.loc[i][metric].unstack("nfe")
            change=x[8]-x[1]
            lines_out.append(f"- {i} 的 {metric} 在 1 NFE 时以 {x[1].idxmin()} 最低，8 NFE 时以 {x[8].idxmin()} 最低。Uniform 的配对平均变化为 {change['uniform']:+.5g}，理论匹配端点为 {change['data' if i=='EMD' else 'noise']:+.5g}。")
    fine=q[q.intervals==640]
    lines_out.append(f"- EMD 特征线积分在 640 个子区间的相对向量误差范围为 {fine.relative_l2.min():.4g}–{fine.relative_l2.max():.4g}。各模型加密收敛情况见 emd_characteristic_per_seed.csv。")
    for i in IDS:
        region_mean=reg[(reg.region=="interior") & (reg.identity==i)].groupby("sampler").map_mse.mean()
        lines_out.append(f"- {i} 内部区间的平均 Map MSE 以 {region_mean.idxmin()} 最低（{region_mean.min():.5g}）。")
        midway=e[(e.identity==i)&(e.s==.5)].groupby("sampler")[["consistency","composed_mse","direct_mse"]].mean()
        better=list(midway.index[midway.composed_mse<midway.direct_mse])
        lines_out.append(f"- {i} 在 s=0.5 分两段后平均 Teacher 误差降低的采样组为 {', '.join(better) or '无'}。")
    lines_out+=["","|1 NFE 配置|配对 Pixel MSE|配对 Feature MSE|FID-to-Teacher|FID-to-Real|","|---|---:|---:|---:|---:|"]
    for i,s in [("EMD","data"),("EMD","beta_left"),("LMD","data"),("LMD","uniform")]:
        row=means.loc[i,s,1]
        lines_out.append(f"|{i}/{s}|{row.pixel_mse:.5g}|{row.feature_mse:.5g}|{row.fid_teacher:.3f}|{row.fid_real:.3f}|")
    lines_out+=["","## 机制假设","","内部区间覆盖可能影响反复组合后的误差。逐段调用也改变了输入分布；因果归因需要进一步干预。训练残差、teacher 拟合误差和样本分布指标分别报告。",
      "","## 评价口径和限制","","三种训练种子，共享固定评测噪声。NFE Map MSE 用 128 个历史 reference，时间网格用 256 条轨迹，FID 及配对像素/特征误差用 5,000 个样本。FID 比较使用同一真实训练集统计量。特征线积分检验用 16 条轨迹。",
      "非对角边界均值包含完整区间。Interior 为 0<r<t<1。残差边界积分使用包括对角端点的梯形公式。不同模型的残差相关系数为描述性统计。Anchor Mixture 缺少对应历史模型。推理耗时仅含学生生成调用与 CUDA 同步。"]
    (ROOT/"SUMMARY.md").write_text("\n".join(lines_out)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
