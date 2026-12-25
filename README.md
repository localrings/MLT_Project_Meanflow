# Objective-Aligned Time Sampling for Flow Map Distillation

*Eulerian and Lagrangian Error Propagation*

[Final report](docs/report.pdf) · [LaTeX source](paper/final/main.tex) · [Experiment results](results/README.md) · [Reproduction](docs/reproduction.md)

Flow map distillation learns to transport a state across a time interval. For a target map from time $b$ back to time $a$, Eulerian map distillation (EMD) controls error through residuals on intervals with destination $a$. Lagrangian map distillation (LMD) uses intervals with source $b$. We hold the interval-duration distribution fixed and vary interval location to test how these two objectives respond to different sampling distributions.

## Moving the target map

![Three interior target maps and their candidate paths above the EMD and LMD error heatmaps](docs/final-relocation.png)

[Figure 3 · Interior target relocation](paper/final/figures/fig3_relocation.pdf) · [Per-seed results at 10k updates](results/rerun-2026-12-25/A_grid.csv) · [Per-seed results at 50k updates](results/rerun-2026-12-25/A50_grid.csv)

On a Gaussian mixture, we train along six candidate paths and evaluate each model on three interior target maps of equal duration. For the map from $0.8$ to $0.2$, EMD favors shorter training intervals ending at $0.2$, while LMD favors intervals starting at $0.8$. When the target moves, the preferred path moves with it. Across three targets, two objectives and eight seeds, the predicted path beats its perpendicular counterpart in all 48 comparisons and ranks first among six candidates in 47. Both counts hold at 10,000 and 50,000 training updates.

## From one step to several

For one-step generation, EMD favors the Data boundary and LMD favors the Noise boundary on both the Gaussian mixture and CIFAR-10. On CIFAR-10, the lowest EMD map error among the tested samplers comes from Data at one step, Beta-left at two steps, and Uniform at four and eight steps. Noise gives the lowest LMD map error at every tested step count. Changing the sampler also reverses the one-step FID ranking of the two objectives. [One-step comparison](docs/sampling_comparison.png) · [Inference step count and FID](docs/inference_budget.png)

A fixed inference schedule gives a starting point for sampler design. Identify each map queried by the schedule, then consider how to allocate training samples along its characteristic path. The interior experiment tests the single-map prediction. How to weight the paths for their joint use in a multistep composition remains open.

## Explore and reproduce

- [Experiment results](results/README.md) maps the report figures to per-seed data and links to the supporting experiments.
- [Offline lab](docs/lab.html) compares trained students on shared inputs. Download the HTML file and open it in a browser.
- [Reproduction guide](docs/reproduction.md) covers CPU verification, training, checkpoint restoration, and building the final report. The [checkpoint release](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) contains the available training states.

With Python and NumPy installed, run this command from the repository root to replay the archived GMM weights and check the follow-up result tables.

```bash
python src/verify.py --all --followup
```
