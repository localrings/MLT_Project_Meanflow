# Reproducing the experiments

[Overview](../README.md) · [Report](report.pdf) · [Protocol](../configs/protocol.json) · [Asset manifest](../configs/assets.json)

## 1. Replay the published results on CPU

Run the commands from the repository root. The offline replay needs Python 3.10 or 3.11 and NumPy. It works without PyTorch, a GPU, or a dataset download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4
python src/verify.py --all
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. [verify.py](../src/verify.py) checks every entry in [SHA256SUMS](../SHA256SUMS), runs the GMM networks on identical inputs, and compares each coordinate MSE to the archived value with absolute tolerance 2e-6 and relative tolerance 2e-5. Expect 288 models, endpoint reversals of 8/8 at both GMM budgets and 3/3 on CIFAR-10, and improvements in 8/8 EMD and 5/8 LMD pairs at 10% replacement. The CIFAR-10 portion summarizes CSVs. Fresh image generation requires the student training stages below.

### Working with individual checkpoints

Each NPZ stores float32 tensors with a leading seed axis. Remove that axis by indexing a seed from 0 to 7. Load arrays with `allow_pickle=False`. The inference parameters exclude optimizer buffers and training state.

| File pattern under [models](../models) | Contents |
|---|---|
| `{10k,50k}_{EMD,LMD}_{data,beta_left,uniform,beta_right,noise}.npz` | 20 archives, 80 students measured at two budgets |
| `intervention_{EMD,LMD}_{boundary,interior}_a{005,010,020,050}.npz` | 16 archives, 128 separately trained students |

For example, the 16 LMD students at 10% are in [boundary](../models/intervention_LMD_boundary_a010.npz) and [interior](../models/intervention_LMD_interior_a010.npz). The latter uses uniform replacement. The 0% and 100% endpoints reuse the main comparison.

```python
from src.verify import parameters, predict, reference
import numpy as np

x, y = reference()
for arm in ("boundary", "interior"):
    name = f"intervention_LMD_{arm}_a010"
    errors = [np.mean((predict(parameters(name, k), x) - y)**2) for k in range(8)]
    print(arm, np.mean(errors))
```

The [GMM archive](../data/reference.npz) contains noise, target samples, RK4 teacher outputs, the time pairs and grid tensors. The [CIFAR-10 archive](../data/cifar10_reference.npz) holds 128 paired float32 arrays of shape 3 × 32 × 32 for noise and teacher predictions, with 64 RK4 steps. Both are converted from the original evaluation caches. The historical hashes in [configs](../configs) describe the original training files. Use SHA256SUMS for the distributed arrays and CSVs.

## 2. Set up training on Linux

Use Python 3.10, Git, curl, a CUDA-capable NVIDIA GPU and a compatible driver. The original experiments used Python 3.10.19, PyTorch 2.11.0.dev20260124+cu128 and torchvision 0.25.0.dev20260124+cu128. The following [stable wheel pair](https://pytorch.org/get-started/previous-versions/) is a rebuild option. Library and hardware changes can shift the training trajectory. Allow space for multiple full Adam checkpoints per CIFAR-10 job.

```bash
python3.10 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python src/run.py init ../mf-run
```

Choose a new path outside the checkout. [The launcher](../src/run.py) copies the source, reconstructs both references on CPU, and records source digests in `snapshot.json`. It uses a workspace lock. For each training stage, supply a single GPU ordinal or UUID assigned to you. The launcher runs both logical worker partitions sequentially on that device. Use the same environment and hardware for continuation. The examples below use device 0.

### Continue a published run

The [training release](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) is separate from the Git checkout. The commands below assume that you already ran `init` once. [restore.py](../src/restore.py) verifies SHA-256 before loading with `weights_only=True`. It uses `../mf-run/assets/released` as a local cache. Use one download process per workspace.

```bash
python src/restore.py list
python src/restore.py gmm ../mf-run EMD_data_seed0
python src/restore.py gmm ../mf-run LMD_noise_seed4 --budget 50k
python src/restore.py gmm ../mf-run LMD_boundary_a010_seed0 --budget intervention
```

The [GMM archive](https://github.com/localrings/MLT_Project_Meanflow/releases/download/training-states-v1/gmm-resume.zip) contains 411 CPU-readable checkpoints. The launcher supports the 288 main and intervention snapshots. It restores Adam, the data and time generators, step count and training history. The other 123 records cover the earlier pilots, ablations and smoke tests. Their model and training dictionaries are available by experiment and seed inside the archive. They use earlier sampling recipes.

To continue the 10% LMD boundary intervention by 1,000 updates, then continue that branch by another 1,000, run

```bash
python src/restore.py gmm ../mf-run LMD_boundary_a010_seed0 --budget intervention --gpu 0 --extra 1000
python src/restore.py gmm ../mf-run LMD_boundary_a010_seed0 --budget intervention --gpu 0 --extra 1000 \
  --from-file ../mf-run/continuations/gmm-intervention-LMD_boundary_a010_seed0/11000/last.pt
```

GMM continuation uses multiples of 1,000 updates. The historical intervention holds the assignment mask fixed across arms. To select the other arm, replace `boundary` with `interior`. Other percentages use `a005`, `a020` and `a050`.

For CIFAR-10, select a name shown by `list`. The release is populated incrementally. **weights** means that the complete parameter file is available. **resume** means the training state has also passed upload verification. The publication plan covers all 30 students at each 1k interval through 10k, with continuation state at the two reported budgets of 5k and 10k. A parameter file is about 247 MB and a matching state is about 495 MB. Both retain the original tensor dtypes.

```bash
# CPU download and verification. The first command only needs a weights file.
python src/restore.py cifar10 ../mf-run EMD_data_seed0 --budget 10k --weights-only
# Use a run marked "resume" for the following commands.
python src/restore.py cifar10 ../mf-run EMD_data_seed0 --budget 10k
python src/run.py fetch ../mf-run
python src/restore.py cifar10 ../mf-run EMD_data_seed0 --budget 10k --gpu 0
python src/restore.py cifar10 ../mf-run EMD_data_seed0 --budget 10k --gpu 0 --extra 500
```

CIFAR-10 evaluation loads the student strictly and recomputes the 128-input one-step map error. Training uses the archived Adam moments, CPU batch generator, global CPU and CUDA RNG states, and original FP32 batch schedule. Each branch writes a fresh output directory under `continuations`. A local checkpoint can be used with `--from-file` and the same original budget and name. Additional steps are counted from the loaded state. Different CUDA builds and hardware may give numerical differences. Keep the original archived file for paired comparisons.

### Gaussian mixture

```bash
python src/run.py gmm10 ../mf-run --gpu 0
python src/run.py intervention ../mf-run --gpu 0
python src/run.py gmm50 ../mf-run --gpu 0
```

`gmm10` checks interval sampling, gradients, CUDA graph training and checkpoint resume before launching 80 fits. Inspect `runs/identity_sampling_v1/checks.json`. The other stages each depend on `gmm10`. The intervention refits from initialization and the longer run continues the 10k optimizer states. Analyses are written to `runs/boundary_coverage_v1` and `runs/identity_sampling_budget_50k`. The synthetic distribution is defined in [toy.py](../src/gmm/toy.py). No external GMM dataset is required.

### CIFAR-10 assets

```bash
python src/run.py fetch ../mf-run
```

This CPU stage uses the following sources. Paths in the table are relative to `../mf-run`. If a host requires manual download, put the corresponding file at the indicated location and rerun `fetch` to verify it.

| Asset | Acquisition and destination |
|---|---|
| [RectifiedFlow source](https://github.com/gnobitab/RectifiedFlow/tree/5a1fd4dd3ea7db764ce370a84ce35f9c8b15fde6) | Clone the pinned revision into `cifar10/RectifiedFlow`. [setup_model.py](../src/cifar10/setup_model.py) builds an isolated interval-conditioned adapter in `cifar10/adapted`. |
| [Official 1-RF CIFAR-10 teacher](https://drive.google.com/file/d/10aPF5KC30SjVwr6rOnNosStpSGXnELXn/view) | `assets/teacher.pth`, SHA-256 `27d1463f573556765d380b1983664d24e00a194853e0778f5af18fcdf34500de` |
| [Inception weights for pytorch-fid](https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth) | `assets/torch-cache/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth`, SHA-256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2` |
| [CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html) | torchvision downloads and verifies the archive under `assets/data`. For manual installation place `cifar-10-python.tar.gz` there. The training split has 50,000 images. |

Use each upstream resource under its own terms. The source checkout excludes upstream binaries, the raw dataset and the full 5,000-image diagnostic cache. Student training states are served separately from the release. To train from scratch and generate FID statistics, teacher trajectories and large caches, follow the full sequence below.

### CIFAR-10 training and evaluation

```bash
python src/run.py preflight ../mf-run --gpu 0
python src/run.py cifar5 ../mf-run --gpu 0
python src/run.py beta5 ../mf-run --gpu 0
python src/run.py eval5 ../mf-run --gpu 0
python src/run.py cifar10 ../mf-run --gpu 0
python src/run.py eval10 ../mf-run --gpu 0
```

1. `preflight` profiles both objectives, checks gradients, and prepares reference statistics. Inspect `cifar10/results/gradient_checks.json` and `protocol.json` before committing to the full sweep.
2. `cifar5` trains the 18 endpoint and uniform runs. `beta5` adds the 12 continuous-sampler runs. Find their checkpoints under `assets/budget5k_fp32`.
3. `eval5` audits all 30 checkpoints, prepares the diagnostic reference and evaluates each model at 1, 2, 4 and 8 student calls.
4. `cifar10` resumes all 30 models with their Adam and random generator states. It writes separate checkpoints under `assets/budget10k_fp32`.
5. `eval10` uses the same 5k diagnostic cache through local symbolic links. Keep the workspace intact. Compare `cifar10/results/cifar10_diagnostics_5k` and `cifar10/results/cifar10_diagnostics_10k`.

Use a new workspace for a changed training recipe. For a custom sampler, modify the sampling code before initialization and update the job lists and checks that assume the five original distributions.

## 3. Interpret the tables

| Archived table | Unit and population |
|---|---|
| [GMM history](../results/gmm/history_coordinate.csv) | Coordinate MSE at each training checkpoint. The legacy trainer also reports squared 2D distance, twice the coordinate MSE. |
| [Intervention](../results/gmm/intervention.csv) | Matched and uniform replacement by objective, seed and percentage of off-diagonal intervals. |
| [5k](../results/cifar10/5k/nfe_per_seed.csv) and [10k](../results/cifar10/10k/nfe_per_seed.csv) CIFAR-10 | Each table has 30 models × 4 inference budgets. `map_mse` uses the first 128 inputs. `pixel_mse` and `fid_real` use 5,000 generations. FID compares Inception features to training-set statistics. |
| [Time grid](../results/cifar10/10k/grid_per_seed.csv) | Diagnostics on 256 shared trajectories. Grid locations, residuals, and one-step sampling answer different questions. |

The report multiplies some MSE values by 1,000 for display. The CSVs retain the unscaled values. Confidence intervals use paired training seeds with fixed evaluation inputs.

## 4. Regenerate the figures and report

Install NumPy and Matplotlib from the requirements above. For the PDF, install a TeX distribution with pdfLaTeX and BibTeX.

```bash
python src/render.py
python paper/plots.py
cd paper
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The first command rebuilds the offline lab, the time geometry diagram, the GMM and CIFAR-10 comparisons and the diagnostic panels. The second builds the paper figures and table fragments from the public results. The typeset output is `paper/main.pdf`. The distributed [paper](report.pdf) and [slides](slides.pdf) can be read without TeX.

## Regenerate the figures and verify the follow-up tables

From the repository root, install NumPy and Matplotlib and run:

```bash
python src/verify.py --all --followup
python src/render.py
python paper/plots.py
```

The first command replays the 288 original GMM checkpoints and checks the follow-up snapshot checksums, target relocation contrasts, LMD term closure and paired CIFAR-10 tables. The second regenerates the homepage artwork and offline Lab. The third regenerates the report figures and TeX tables. Both figure commands use the published arrays and tables and run on CPU.

To build the LaTeX report with a TeX distribution containing the packages in `paper/main.tex`:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The [experiment index](../results/README.md) gives the sample counts and distinguishes the original training states from follow-up result records.
