# Implementation guide

[Overview](../README.md) · [Training commands](../docs/reproduction.md) · [Result tables](../results/README.md)

## From the equations to the code

The student predicts average velocity $u_\theta(z,r,t)$ and maps $z$ at time $t$ to $z-(t-r)u_\theta(z,r,t)$ at time $r$. The two objectives use the same parameterization and different derivatives. Both differentiate through the full residual with a fixed teacher.

Start with [gmm/identity_sampling.py](gmm/identity_sampling.py). The functions `times` and `residual` contain the five location samplers and both objectives. The input order for each Jacobian–vector product is $(z,r,t)$.

| Objective | Direction | Teacher velocity evaluated at |
| --- | --- | --- |
| Eulerian (EMD) | $(v(z,t),0,1)$ | Input $z$ at time $t$ |
| Lagrangian (LMD) | $(0,1,0)$ | Predicted destination $z-(t-r)u_\theta$ at time $r$ |

[Residual definitions](../report/main.tex) · [Error propagation](../report/theory.tex) · [Sampling diagram](../docs/geometry.png)

## Experiments

Use [run.py](run.py) from the repository root. Its `init` stage copies the training code into a separate workspace and prepares the reference tensors. The stage names below correspond to the [reproduction guide](../docs/reproduction.md#2-set-up-training-on-linux).

| Experiment | Stages | Implementation |
| --- | --- | --- |
| GMM sampler comparison | `gmm10`, `gmm50` | [Analytic teacher and student](gmm/toy.py) · [10k training](gmm/identity_sampling.py) · [50k continuation](gmm/identity_budget.py) |
| GMM replacement experiment | `intervention` | [Matched and uniform replacement masks](gmm/boundary_coverage.py) |
| CIFAR-10 training | `fetch`, `preflight`, `cifar5`, `beta5`, `cifar10` | [Teacher and residuals](cifar10/core.py) · [Beta samplers](cifar10/beta5k/core.py) · [10k continuation](cifar10/budget10k/continue_run.py) |
| CIFAR-10 evaluation | `eval5`, `eval10` | [Map and FID metrics](cifar10/evaluation.py) · [5k diagnostics](cifar10/diagnostics/5k/) · [10k diagnostics](cifar10/diagnostics/10k/) |

For the interior-target experiment, [verify.py](verify.py) reads the [archived grids](../results/README.md#counting-wins-for-interior-targets) in `relocation` and ranks paths in `check_followup`. The [follow-up snapshot](../results/rerun-2026-12-25/) contains the run records. The launcher covers the original GMM and CIFAR-10 stages.

## Working with saved models

- [verify.py](verify.py) runs [GMM inference weights](../models/) against the [reference inputs](../data/) using NumPy.
- [restore.py](restore.py) downloads [training states](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) for [continuation](../docs/reproduction.md#continue-a-published-run).
- [render.py](render.py) builds the offline GMM lab and [companion plots](figures.py). The [report figures](../report/figures/) are supplied as PDFs.
