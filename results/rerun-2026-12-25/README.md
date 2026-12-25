# MeanFlow follow-up experiments, December 25, 2026

This snapshot contains the completed numerical results as of 2026-12-25 23:31 China Standard Time. New runs are stored separately from historical results elsewhere in the repository.

| Files | Contents |
| --- | --- |
| `per_seed.csv`, `paired.csv`, `robustness.csv` | GMM rerun results and paired robustness contrasts |
| `A_grid.csv`, `A50_grid.csv`, `A*_contrasts.csv` | Internal target intervals and matched training paths at 10k and 50k |
| `B_dose.csv`, `C_terms.csv` | Boundary intervention dose comparisons and same-trajectory LMD error decomposition |
| `GMM_F23/` | GMM mixture experiments with 5k and 10k tables, paired comparisons, figure, and reproduction files |
| `gmm-run-records-*.zip` | Per-run GMM configurations, training histories, and final metrics |
| `cifar10_5k_per_seed.csv` | All 13 completed CIFAR-10 runs, each evaluated at 1, 2, 4, and 8 NFE |
| `E_pairs_5k_full.csv`, `G_pairs_5k_full.csv` | Seed-paired CIFAR-10 contrasts. Positive differences indicate higher error for the target arm |
| `cifar10-run-records.zip` | CIFAR-10 training curves, sampling-mask hashes, and evaluation JSON |
| `I6_diagonal.csv` | Diagonal velocity diagnostics derived from the historical tables |
| `protocol/` | Execution guide, actual run scope, GMM job manifest, and CIFAR-10 entry points |

CIFAR-10 `pixel_mse` is per-coordinate Map MSE over 5,000 shared inputs. Map MSE and FID are lower-is-better. E and G each contain three matched seed pairs. F1 has only seed 0. The scope file records the selected training budget.

I4 and I5 were still waiting for historical weight pairs at snapshot time. Model weights and optimizer checkpoints are excluded from this result snapshot. SHA256SUMS covers the snapshot files.
