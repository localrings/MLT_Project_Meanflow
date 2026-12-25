# Experiment results

[Final report](../docs/report.pdf) · [Reproduction guide](../docs/reproduction.md)

## Main experiments

| Research question | Results | Training and evaluation |
| --- | --- | --- |
| Does changing the objective reverse the Data/Noise contrast? | [GMM histories](gmm/history_coordinate.csv), [paired contrasts](gmm/paired_per_seed.csv), [CIFAR-10 at 10k](cifar10/10k/nfe_per_seed.csv) | Fixed duration distribution. Eight GMM seeds and three CIFAR-10 seeds. |
| Does moving the query move the preferred training path? | [10k grid](rerun-2026-12-25/A_grid.csv), [50k grid](rerun-2026-12-25/A50_grid.csv), [10k contrasts](rerun-2026-12-25/A_contrasts.csv), [50k contrasts](rerun-2026-12-25/A50_contrasts.csv) | Three interior target intervals, six training paths, eight seeds, and 4,096 common teacher inputs per target. |
| How do sampler rankings change with inference compute? | [CIFAR-10 at 5k](cifar10/5k/nfe_per_seed.csv), [at 10k](cifar10/10k/nfe_per_seed.csv), [time-pair grid](cifar10/10k/grid_per_seed.csv) | 1, 2, 4 and 8 student evaluations for both objectives and all five samplers. Map MSE in these NFE files uses 128 inputs. FID uses 5,000. |

## Supporting experiments

| Research question | Results | Training and evaluation |
| --- | --- | --- |
| Does targeting the boundary improve over broader coverage? | [From a mismatched boundary](gmm/intervention.csv), [from Uniform](rerun-2026-12-25/B_dose.csv) | Separate GMM protocols at 10k. Both use matched replacement masks within each comparison. |
| How does LMD error decompose on common trajectories? | [Residual and feedback terms](rerun-2026-12-25/C_terms.csv) | The 10% matched and uniform arms. Results include 256 and 4,096 paths and two integration resolutions. |
| How sensitive is the reversal to the setup? | [Robustness contrasts](rerun-2026-12-25/robustness.csv), [per-seed reruns](rerun-2026-12-25/per_seed.csv) | Includes duration and diagonal settings, parametrisation, mixture spread and optimiser variants. |
| How do the follow-up mixtures and image interventions perform? | [GMM F series](rerun-2026-12-25/GMM_F23/summary.csv), [13 CIFAR-10 runs](rerun-2026-12-25/cifar10_5k_per_seed.csv), [E pairs](rerun-2026-12-25/E_pairs_5k_full.csv), [G pairs](rerun-2026-12-25/G_pairs_5k_full.csv) | The GMM F series uses eight seeds at 5k and 10k. The image rerun uses 5k training updates and 5,000 evaluation inputs for both Map MSE and FID. |
| How do diagonal errors relate to generated maps? | [Diagonal diagnostics](rerun-2026-12-25/I6_diagonal.csv) | Descriptive averages over the eleven diagonal time points, linked to historical map and FID records. |

Map MSE is reported per coordinate. Within a matched comparison, negative target-minus-control differences favour the target. The original GMM intervention file also has a legacy `map_mse` column that sums over coordinates. Use `map_mse_per_coordinate` for comparisons with the other tables.

The [follow-up snapshot](rerun-2026-12-25/README.md) contains checksums, run records and protocols. `python src/verify.py --all --followup` replays the historical GMM weights and checks the published numerical results. The follow-up snapshot does not include new weights.
