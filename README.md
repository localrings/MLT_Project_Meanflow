# Boundary Sampling in One-Step Flow Map Distillation

[Paper](docs/report.pdf) · [Slides](docs/slides.pdf) · [Download the interactive lab](https://github.com/localrings/MLT_Project_Meanflow/raw/refs/heads/main/docs/lab.html) · [Method](#method) · [Results](#results) · [Training states](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) · [Checkpoints](#checkpoints) · [Reproduction](docs/reproduction.md)

**Where should a student see training intervals if it only gets one step to turn noise into data?** We held the distribution of interval lengths fixed and moved the intervals along the teacher trajectory. Eulerian map distillation (EMD) learned the most accurate one-step map with intervals ending at data. Lagrangian map distillation (LMD) did best with intervals starting at noise.

The direction reversed in **8 of 8 Gaussian mixture seeds** and **3 of 3 CIFAR-10 seeds**. On the mixture, moving just 10% of nonzero intervals to the data boundary cut EMD error by **45.8%** relative to moving them uniformly.

![One-step samples from ten students trained on the same eight-mode Gaussian mixture](docs/samples.png)

*One step after 10,000 updates, seed 0. Circles mark the eight target modes. Values are per-coordinate map MSE on 4,096 paired inputs. Bold marks the boundary predicted by each objective. For this seed, Beta-right beats Noise under LMD.*

## Try it

Open [docs/lab.html](docs/lab.html) locally after downloading or cloning. Start with **Endpoints**, then switch from EMD to LMD while holding the seed fixed. Select **Reallocation** to compare a matched boundary against uniform replacement on exactly the same draws. The lab runs offline and displays 512 points per panel.

To replay all 288 GMM checkpoints in this checkout on CPU with Python 3.10 or 3.11, run

```bash
git clone https://github.com/localrings/MLT_Project_Meanflow.git
cd MLT_Project_Meanflow
python -m pip install numpy==1.26.4
python src/verify.py --all
```

This checks SHA-256 digests, recomputes one-step predictions for 288 checkpoints against the GMM teacher, and prints paired contrasts. CIFAR-10 summaries use the published per-seed tables. Omit `--all` to replay just the four seed-0 endpoint models.

## Method

![Time triangle showing fixed duration, the fixed data destination for EMD and the fixed noise source for LMD](docs/geometry.png)

The student maps a state at time $t$ to an earlier time $r$ using $\Phi_{r,t}(z)=z-(t-r)u_\theta(z,r,t)$. The one-step query goes from noise at $t=1$ to data at $r=0$.

- **EMD** fixes the destination and moves the source along a teacher trajectory. Its residual accumulates along the blue edge $r=0$.
- **LMD** fixes the source and moves the destination. Its residual propagates along the orange edge $t=1$.

For duration $\Delta=t-r$, we set $r=(1-\Delta)s$ and $t=r+\Delta$. Moving $s$ from 0 to 1 slides an interval from Data to Noise. Half of the draws stay on the diagonal in expectation. Within a seed, the ten conditions share initialization and base random draws. The [paper](docs/report.pdf) derives the error identities and describes the paired design.

## Results

### One-step map accuracy

Mean ± sample standard deviation of **coordinate MSE × 1,000** at 10,000 updates. Lower is better. GMM uses 8 seeds and 4,096 inputs. CIFAR-10 uses 3 seeds and 128 inputs. The teacher for CIFAR-10 is a frozen [Rectified Flow](https://github.com/gnobitab/RectifiedFlow) model.

| Interval location | GMM · EMD | GMM · LMD | CIFAR-10 · EMD | CIFAR-10 · LMD |
|:--|--:|--:|--:|--:|
| Data | **8.57 ± 0.56** | 475.67 ± 93.19 | **24.21 ± 0.70** | 287.61 ± 13.73 |
| Beta-left (1, 5) | 9.92 ± 0.41 | 843.25 ± 427.94 | 25.65 ± 0.61 | 214.62 ± 1.92 |
| Uniform | 16.31 ± 1.36 | 93.10 ± 37.00 | 31.10 ± 0.57 | 191.39 ± 0.05 |
| Beta-right (5, 1) | 89.02 ± 13.43 | 43.67 ± 26.63 | 62.37 ± 1.29 | 189.92 ± 3.30 |
| Noise | 1101.29 ± 103.04 | **32.45 ± 15.43** | 242.80 ± 0.05 | **59.95 ± 3.38** |

[Per-seed GMM history](results/gmm/history_coordinate.csv) · [CIFAR-10 accuracy and FID by inference budget](results/cifar10/10k/nfe_per_seed.csv)

![Five CIFAR-10 students compared with the teacher on eight identical noise inputs](docs/cifar10.png)

*Each column starts from the same noise. The first eight inputs are shown. The scores use all 128. These images were regenerated on CPU from the 10,000-update models for seed 0.*

### What changes the ranking?

![Paired GMM endpoint reversal, matched versus uniform replacement, and CIFAR-10 EMD across inference budgets](docs/mechanism.png)

**A · Endpoint reversal.** At 10,000 updates, the two slopes have opposite signs. Noise minus Data stayed positive for EMD and negative for LMD in all eight GMM pairs at 50,000 updates.

**B · A controlled intervention.** Starting from the less accurate endpoint, we reassigned 10% of off-diagonal draws using the same mask and durations in each pair. Negative differences favor the matched boundary. Intervals are pointwise 95% paired Student t intervals over eight seeds.

| Objective | Replacement | Matched − Uniform MSE | Seeds improved |
|:--|:--|--:|--:|
| EMD | Noise → Data | −0.02001 [−0.02142, −0.01859] | 8/8 |
| LMD | Data → Noise | −0.06871 [−0.15065, 0.01323] | 5/8 |

EMD reached 0.02369 with Data and 0.04369 with uniform replacement. For LMD, boundary residual energy fell in all eight pairs, but the map error interval crosses zero. [All replacement fractions](results/gmm/intervention.csv)

**C · More student calls.** The best CIFAR-10 EMD sampler shifted from Data at one call to Beta-left at two and Uniform at four and eight. Image quality also changes the comparison. Across 5,000 generated images, Data had lower one-step pixel MSE than Beta-left (0.02248 vs 0.02395), while Beta-left had lower FID against real data (99.71 vs 113.84).

## Checkpoints

**Continuing on another machine?** After [environment setup](docs/reproduction.md#2-set-up-training-on-linux), initialize an empty workspace and select one run. The [release](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) contains model parameters and training states. The [restoration guide](docs/reproduction.md#continue-a-published-run) covers evaluation, additional updates and resuming your own branch.

```bash
python src/run.py init ../mf-run
python src/restore.py list
python src/restore.py gmm ../mf-run LMD_boundary_a010_seed0 --budget intervention
```

For CIFAR-10, `list` prints **weights** for inference and **resume** once the matching Adam state and RNG streams are available. Each model is downloaded on demand. [Upstream assets](docs/reproduction.md#cifar-10-assets) are fetched separately.

### Offline GMM inference

[36 NumPy archives](models) each store eight seed-indexed students as named tensors. The 160 main snapshots cover two training budgets for the same 80 runs. Another 128 models cover the intervention. The [GMM reference](data/reference.npz) and [CIFAR-10 reference](data/cifar10_reference.npz) include evaluation noise and teacher outputs.

```python
from src.verify import parameters, predict, reference

noise, teacher = reference()
weights = parameters("intervention_LMD_boundary_a010", seed=0)
estimate = predict(weights, noise, nfe=1)
print(((estimate - teacher) ** 2).mean())
```

## Reproduction

- [Environment, assets and training commands](docs/reproduction.md) cover fresh Linux workspaces, the teacher checksum, CIFAR-10 download and evaluation order.
- [GMM](src/gmm) and [CIFAR-10](src/cifar10) contain the paired trainers and diagnostics. [Configurations](configs) record the historical protocol.
- [Results](results) include per-seed metrics for both budgets. [Paper source](paper) and [figure code](paper/plots.py) rebuild the report from the tables.

The [figure renderer](src/figures.py) reads the released arrays and per-seed results. The [CIFAR-10 preview](data/cifar10_preview.npz) stores the first 16 predictions of all ten seed-0 students, so regenerating the figures takes no GPU or external downloads.
