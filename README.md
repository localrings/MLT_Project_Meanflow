# Objective-Aligned Time Sampling for Flow Map Distillation

*Eulerian and Lagrangian Error Propagation*

[Report (PDF)](report/main.pdf) · [LaTeX source](report/main.tex) · [Results (CSVs)](results/README.md) · [Reproduction guide](docs/reproduction.md)

**Which training intervals matter most for a map from time $b$ back to $a$?** The two distillation objectives control map error along orthogonal paths. Eulerian map distillation (EMD) holds the destination fixed at $r=a$, while Lagrangian map distillation (LMD) holds the source fixed at $t=b$.

<p align="center">
  <img src="docs/final-relocation.png" width="640" alt="Three target intervals shift across the time triangle. The lowest errors follow the matching destination for EMD and the matching source for LMD.">
</p>

**Figure 3.** As the target moves, the preferred training path moves with it. On a Gaussian mixture (GMM), the predicted path ranked first among six candidates in **47 of 48** comparisons at each training budget.

## Key findings

- **One step.** With the same distribution of interval lengths, EMD favored Data ($r=0$) and LMD favored Noise ($t=1$) on both GMM and CIFAR-10. The preference also reversed between mirrored Beta samplers.
- **Interior targets.** Across three equal-length intervals, two objectives and eight seeds, the predicted path beat its perpendicular counterpart in **48/48** comparisons at both 10k and 50k updates.
- **Multiple steps.** On CIFAR-10 at 10k updates, EMD achieved its lowest map error with Data at one step, Beta-left at two and Uniform at four and eight. LMD favored Noise throughout. Switching from Data to Noise also reversed the one-step FID-5K ranking of EMD and LMD.

## Report and data

| Report | Files |
| --- | --- |
| Figure 1 · Characteristic paths | [Geometry](report/figures/fig1_geometry.pdf) · [Theory](report/theory.tex) |
| Figure 2 & Table 1 · One-step error | [GMM](results/gmm/history_coordinate.csv) · [CIFAR-10](results/cifar10/10k/nfe_per_seed.csv) |
| Figure 3 · Interior targets | [10k](results/rerun-2026-12-25/A_grid.csv) · [50k](results/rerun-2026-12-25/A50_grid.csv) |
| Figures 4–5 & Table 2 · CIFAR-10 | [Interval grid](results/cifar10/10k/grid_per_seed.csv) · [Multi-step error and FID](results/cifar10/10k/nfe_per_seed.csv) |
| Appendix C · LMD feedback and robustness | [Figure 6 decomposition](results/rerun-2026-12-25/C_terms.csv) · [Robustness checks](results/rerun-2026-12-25/robustness.csv) |

## Quick start

With Python 3.10 or 3.11, replay 288 GMM checkpoints on CPU and verify the Figure 3 counts from the archived CSVs.

```bash
python -m pip install numpy==1.26.4
python src/verify.py --all --followup
```

[GPU training](docs/reproduction.md#2-set-up-training-on-linux) · [Checkpoints](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) · [Offline lab](docs/lab.html)

<details>
<summary>Build the report with pdfLaTeX and BibTeX</summary>

```bash
cd report
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

The build writes `report/main.pdf`. The [earlier manuscript](archive/paper/) is archived separately.

</details>

[Rui Li](https://github.com/localrings) · [Citation](CITATION.cff)
