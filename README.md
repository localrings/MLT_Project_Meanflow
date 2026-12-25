# Boundary Sampling in One-Step Flow Map Distillation

[Report](docs/report.pdf) · [Slides](docs/slides.pdf) · [Interactive Lab](https://github.com/localrings/MLT_Project_Meanflow/raw/refs/heads/main/docs/lab.html) · [Checkpoints](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) · [Reproduction](docs/reproduction.md)

## Overview

With interval durations held fixed, Eulerian map distillation (EMD) favours training intervals that share the query destination. Lagrangian map distillation (LMD) favours intervals that share its source. The Data/Noise contrast reverses in eight of eight Gaussian mixture seeds and three of three CIFAR-10 seeds. On the mixture, the preferred training path moves with the target interval.

![One-step generation from all ten GMM students and the teacher](docs/samples.png)

*Shared noise at 10k updates, shown for seed 0. Scores are per-coordinate Map MSE over 4,096 inputs.*

## Method

![Five location distributions, fixed duration, and the propagation paths for an interior target interval](docs/geometry.png)

With duration $\Delta=t-r$, set $r=(1-\Delta)s$ and $t=r+\Delta$. Data and Noise put point mass at $s=0$ and $s=1$. Beta-left, Uniform and Beta-right use continuous distributions over $s$. The five policies share the duration law and diagonal probability. For a query $(a,b)$, the Eulerian residual accumulates along $r=a$ on the teacher trajectory. The Lagrangian residual acts along $t=b$, where the predicted destination feeds back into the velocity field.

## Sampling comparison

![Paired one-step error for five samplers under EMD and LMD on GMM and CIFAR-10](docs/sampling_comparison.png)

*10k updates. Thin lines connect results from the same seed and thick lines give arithmetic means. The panels share a log scale. GMM uses eight seeds and 4,096 inputs. CIFAR-10 uses three seeds and 128 inputs.*

GMM LMD is nonmonotonic across samplers. Beta-left has higher mean error than Data.

[View all ten CIFAR-10 students on four shared noise inputs](docs/cifar10.png). The sample grid uses the published seed-0 predictions at 10k.

## Mechanism

![Mean Map MSE for three interior targets and six training paths under each objective](docs/target_relocation.png)

For each interior target, the best average training path fixes the destination for EMD and the source for LMD. The paired comparison between the two matched paths has the predicted sign for all eight seeds at 10k and 50k. The green outline marks the lowest mean error for each target.

[View the matched-versus-uniform intervention and LMD decomposition](docs/mechanism.png). In the original GMM intervention, replacing 10% of off-diagonal draws from Noise with Data lowered EMD Map MSE by 45.8% relative to uniform replacement. In the corresponding LMD experiment, boundary residual energy fell in eight of eight pairs and endpoint MSE fell in five. The same-trajectory decomposition reports the contributions of the integrated residual, velocity feedback, and their cross term.

## Inference budget

[View the complete EMD/LMD × Map MSE/FID comparison](docs/inference_budget.png). At 10k training updates, the lowest mean EMD Map MSE shifts from Data at one call to Beta-left at two and Uniform at four and eight. EMD Noise has the lowest mean FID at four and eight calls.

## Interactive Lab

[Download the offline Lab](https://github.com/localrings/MLT_Project_Meanflow/raw/refs/heads/main/docs/lab.html) and open it in a browser. The default grid shows the teacher and all five samplers on the same inputs. Change the objective, seed or training budget, or switch to paired comparison and reallocation.

## Reproduction

From the repository root, with Python and NumPy available:

```bash
python src/verify.py --all --followup
```

This replays 288 published GMM students on CPU and checks the follow-up result tables. [Experiment index](results/README.md) links to per-seed data and metric definitions. [Training and restoration](docs/reproduction.md) covers assets, trainer commands and checkpoint continuation. The latest result snapshot provides tables and run records. The checkpoint release covers the historical runs.

## References

[MeanFlow](https://arxiv.org/abs/2505.13447) · [Flow Map Matching](https://arxiv.org/abs/2406.07507) · [Rectified Flow](https://arxiv.org/abs/2209.03003)
