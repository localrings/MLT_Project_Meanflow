# Objective-Aligned Time Sampling for Flow Map Distillation

[Report (PDF)](report/main.pdf) · [Code](src/README.md) · [Results by figure](results/README.md) · [Reproduction guide](docs/reproduction.md) · [Checkpoints](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1)

**When learning a one-step map, where should shorter training intervals lie?**

We compared two ways of distilling the same teacher map from noise to data. Eulerian map distillation (EMD) achieved its lowest map error with intervals **ending at data** ($r=0$). Lagrangian map distillation (LMD) favored intervals **starting at noise** ($t=1$).

<p align="center">
  <img src="docs/final-crossover.png" width="820" alt="Across five samplers, EMD has its lowest one-step map error at Data and LMD at Noise on both the Gaussian mixture and CIFAR-10.">
</p>

All five samplers use the same distribution of interval lengths. Beta-L and Beta-R concentrate intervals near Data and Noise, respectively. The Data–Noise reversal held in all eight paired seeds on the Gaussian mixture (GMM) and all three on CIFAR-10.

## Does the preference follow the target?

Consider a map from **0.8 to 0.2**. The [error analysis](report/theory.tex) identifies two paths along which training residuals control the error of this map.

- **EMD** fixes the destination at $r=0.2$. The map error equals the negative integral of the residual along a teacher trajectory.
- **LMD** fixes the source at $t=0.8$. A weighted integral of residual norms bounds the error, accounting for amplification by the velocity field.

We tested three GMM targets of length 0.6. Each heatmap row compares six training paths for one target at 10k updates. Gold outlines mark the predicted paths.

<p align="center">
  <img src="docs/final-relocation.png" width="740" alt="For three GMM targets, the lowest mean errors move from R1 to R3 for EMD and from T1 to T3 for LMD.">
</p>

Across three targets, two objectives and eight seeds, the predicted path beat the perpendicular path through the same target in **48/48** comparisons and ranked first among all six in **47/48**. Both counts held at [10k](results/rerun-2026-12-25/A_grid.csv) and [50k](results/rerun-2026-12-25/A50_grid.csv) updates.

## What changes with more inference steps?

Multi-step generation composes shorter maps. On CIFAR-10, the best EMD sampler shifted from Data to Beta-L and then to Uniform. Noise remained best for LMD at every step count we tested.

| Lowest mean map MSE | 1 step | 2 steps | 4 steps | 8 steps |
| --- | ---: | ---: | ---: | ---: |
| EMD | Data · 24.21 | Beta-L · 26.99 | Uniform · 27.05 | Uniform · 24.72 |
| LMD | Noise · 59.95 | Noise · 73.36 | Noise · 67.22 | Noise · 49.81 |

[Per-coordinate MSE](results/cifar10/10k/nfe_per_seed.csv) in units of $10^{-3}$, averaged over three seeds after 10k updates. [All five samplers and FID-5K](docs/inference_budget.png)

One-step image quality also depends on the sampler. EMD achieved lower FID-5K than LMD under Data (113.8 vs. 353.4), while LMD won under Noise (203.1 vs. 400.9). Even within EMD, switching from Data to Beta-L increased map MSE by 6% but improved FID-5K from 113.8 to 99.7.

## Verify the results

Run from the repository root with Python 3.10 or 3.11.

```bash
python -m pip install numpy==1.26.4
python src/verify.py --all --followup
```

This replays 288 GMM checkpoints on CPU and checks the interior-target and CIFAR-10 results from archived tables. [Train on GPU](docs/reproduction.md#2-set-up-training-on-linux) · [Build the report](docs/reproduction.md#4-build-the-final-report)
