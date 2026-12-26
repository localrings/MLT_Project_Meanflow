# Data behind the report

[Report (PDF)](../report/main.pdf) · [LaTeX](../report/main.tex) · [Code](../src/README.md) · [Reproduction guide](../docs/reproduction.md)

The main comparisons use 10,000 updates and paired training seeds (eight for GMM, three for CIFAR-10). Map MSE measures per-coordinate error against the teacher on shared inputs. The CSVs store raw errors. For Tables 1 and 2, multiply MSE by 1,000 and leave FID unchanged.

| Report item | Source data | How to read it |
| --- | --- | --- |
| [Fig. 1 · Sampling geometry](../report/figures/fig1_geometry.pdf) | [Definitions](../report/main.tex) · [Derivation](../report/theory.tex) | The map goes from source $t$ to destination $r$. Holding duration fixed isolates interval location. |
| [Fig. 2](../report/figures/fig2_crossover.pdf) · [Table 1](../report/tables/tab1_endpoints.tex) | [GMM](gmm/history_coordinate.csv) · [CIFAR-10](cifar10/10k/nfe_per_seed.csv) | Filter GMM to `step=10000` and CIFAR-10 to `nfe=1`. Report the mean and sample SD of `map_mse` by objective and sampler. |
| [Fig. 3 · Interior targets](../report/figures/fig3_relocation.pdf) | [10k grid](rerun-2026-12-25/A_grid.csv) · [50k grid](rerun-2026-12-25/A50_grid.csv) | The heatmaps show seed means at 10k. Rank the six paths **before** averaging to reproduce the win counts below. |
| [Fig. 4 · Interval errors](../report/figures/fig5_triangle.pdf) | [Time grid](cifar10/10k/grid_per_seed.csv) · [Region averages](cifar10/10k/regions_per_seed.csv) | Compare Beta-L with Data for EMD and Beta-R with Noise for LMD on 256 teacher trajectories. Table 2 uses `region=interior`. |
| [Fig. 5](../report/figures/fig6_nfe.pdf) · [Table 2](../report/tables/tab3_multistep_fid.tex) | [10k](cifar10/10k/nfe_per_seed.csv) · [Earlier 5k checkpoint](cifar10/5k/nfe_per_seed.csv) | Each NFE is one student evaluation. Use `map_mse` on 128 inputs and `fid_real` on 5,000 generations. The report uses one-step FID. |
| [Fig. 6 · LMD feedback](../report/figures/fig_app_lmd_feedback.pdf) | [Decomposition](rerun-2026-12-25/C_terms.csv) · [Intervention](gmm/intervention.csv) | Select `n=4096` and `intervals=256`. Subtract Uniform (`interior`) from matched (`boundary`) within each seed at 10% replacement. |

## Counting wins for interior targets

For each budget, group the grid by `objective`, `target` and `seed`. Each group contains six values of `mse_per_coordinate`, evaluated on 4,096 common inputs. For target $i$, EMD predicts $R_i$ (fixed destination) and LMD predicts $T_i$ (fixed source).

- **48/48 paired wins** compare $R_i$ and $T_i$ for the same target.
- **47/48 first places** require the predicted path to beat all five alternatives.

The counts hold separately at 10k and 50k updates. The [10k](rerun-2026-12-25/A_contrasts.csv) and [50k](rerun-2026-12-25/A50_contrasts.csv) contrast files already aggregate across targets. [The verifier](../src/verify.py) computes both counts from the grids.

## Additional experiments

| Question | Records |
| --- | --- |
| How early does the reversal appear? | [Paired GMM contrasts by training step](gmm/paired_per_seed.csv) |
| How much training mass should move to the matched boundary? | [Starting from the opposite boundary](gmm/intervention.csv) · [Starting from Uniform](rerun-2026-12-25/B_dose.csv) · [Decomposition plot](../docs/mechanism.png) |
| When does the reversal fail? | [Appendix C](../report/appendix.tex) · [Robustness contrasts](rerun-2026-12-25/robustness.csv) · [Per-seed results](rerun-2026-12-25/per_seed.csv) |
| How do mixtures and image interventions perform? | [GMM mixtures](rerun-2026-12-25/GMM_F23/summary.csv) · [13 CIFAR-10 runs](rerun-2026-12-25/cifar10_5k_per_seed.csv) · [E pairs](rerun-2026-12-25/E_pairs_5k_full.csv) · [G pairs](rerun-2026-12-25/G_pairs_5k_full.csv) |
| How accurate are diagonal velocities? | [Eleven-time-point averages](rerun-2026-12-25/I6_diagonal.csv) |

In `gmm/intervention.csv`, use `map_mse_per_coordinate`. Its older `map_mse` field sums both coordinates. The [follow-up snapshot](rerun-2026-12-25/README.md) uses `pixel_mse` for CIFAR-10 map error over 5,000 inputs. Keep those runs separate from the 128-input NFE comparison.
