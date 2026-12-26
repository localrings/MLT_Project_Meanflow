# Objective-Aligned Time Sampling for Flow Map Distillation

[Report (PDF)](report/main.pdf) · [Code](src/README.md) · [Results by figure](results/README.md) · [Reproduction guide](docs/reproduction.md) · [Checkpoints](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1)

## Overview

We study how to sample training intervals for a given flow map. Eulerian map distillation (EMD) and Lagrangian map distillation (LMD) learn the same map, but training residuals propagate along different paths.

For a target map from time $b$ to $a$, our [analysis](report/theory.tex) predicts that shorter training intervals should share the **destination** ($r=a$) under EMD and the **source** ($t=b$) under LMD. The preferred intervals should therefore move with the target.

## Main Results

<p align="center">
  <img src="docs/final-crossover.png" width="820" alt="Across five samplers, EMD has its lowest one-step map error at Data and LMD at Noise on both the Gaussian mixture and CIFAR-10.">
</p>

**One-step generation.** We held the distribution of interval lengths fixed across five samplers. EMD achieved the lowest mean map error with Data ($r=0$) and LMD with Noise ($t=1$). The Data–Noise reversal held for all eight paired seeds on the Gaussian mixture (GMM) and all three on CIFAR-10. Beta-L and Beta-R concentrate intervals near Data and Noise, respectively.

<p align="center">
  <img src="docs/final-relocation.png" width="740" alt="For three GMM targets, the lowest mean errors move from R1 to R3 for EMD and from T1 to T3 for LMD.">
</p>

**Interior targets.** On GMM, we tested three target intervals of length 0.6. For the map from 0.8 to 0.2, EMD favored intervals ending at 0.2 and LMD favored intervals starting at 0.8. Gold outlines mark the predicted paths at 10k updates.

Across three targets, two objectives and eight seeds, the predicted path beat its perpendicular counterpart in **48/48** comparisons and ranked first among six candidates in **47/48**. Both counts held at [10k](results/rerun-2026-12-25/A_grid.csv) and [50k](results/rerun-2026-12-25/A50_grid.csv) updates.

**Multi-step inference.** On CIFAR-10, the best EMD sampler shifted from Data to Beta-L and then to Uniform as the number of steps increased. Noise remained best for LMD throughout.

| Lowest mean map MSE | 1 step | 2 steps | 4 steps | 8 steps |
| --- | ---: | ---: | ---: | ---: |
| EMD | Data · 24.21 | Beta-L · 26.99 | Uniform · 27.05 | Uniform · 24.72 |
| LMD | Noise · 59.95 | Noise · 73.36 | Noise · 67.22 | Noise · 49.81 |

[Per-coordinate MSE](results/cifar10/10k/nfe_per_seed.csv) in units of $10^{-3}$, averaged over three seeds after 10k updates. [All five samplers and FID-5K](docs/inference_budget.png)

**Image quality.** With Data sampling, EMD achieved lower one-step FID-5K than LMD (113.8 vs. 353.4). With Noise sampling, LMD achieved lower FID-5K (203.1 vs. 400.9). Within EMD, switching from Data to Beta-L increased map MSE by 6% but improved FID-5K from 113.8 to 99.7.

## Reproducibility

Run from the repository root with Python 3.10 or 3.11.

```bash
python -m pip install numpy==1.26.4
python src/verify.py --all --followup
```

This replays 288 GMM checkpoints on CPU and checks the interior-target and CIFAR-10 results from archived tables. [Train on GPU](docs/reproduction.md#2-set-up-training-on-linux) · [Build the report](docs/reproduction.md#4-build-the-final-report)
