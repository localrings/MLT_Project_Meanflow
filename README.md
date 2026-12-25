# Boundary Sampling in One-Step Flow Map Distillation

[Report](docs/report.pdf) · [Slides](docs/slides.pdf) · [Interactive Lab](https://github.com/localrings/MLT_Project_Meanflow/raw/refs/heads/main/docs/lab.html) · [Checkpoints](https://github.com/localrings/MLT_Project_Meanflow/releases/tag/training-states-v1) · [Reproduction](docs/reproduction.md)

A one-step generative model must approximate the entire flow from noise to data in a single evaluation, yet it learns from training intervals of many different lengths and locations. Which intervals should we sample?

We study time sampling in flow map distillation using the MeanFlow parameterization and a fixed teacher. Eulerian map distillation (EMD) and Lagrangian map distillation (LMD) characterize the same exact flow map, but their errors propagate along different paths. Through mathematical analysis and experiments on an eight-component Gaussian mixture (GMM) and CIFAR-10, we investigate how these paths inform the choice of training intervals.

![One-step samples from all five training samplers under both objectives, with a shared teacher reference](docs/samples.png)

*GMM, one student evaluation, 10k training updates, seed 0. Map MSE is measured over 4,096 shared inputs.*

## Key findings

- **Objective-dependent sampling.** With the duration distribution held fixed, EMD and LMD favour opposite ends of the time domain.
- **Target-aligned error propagation.** The residual propagation path changes with the target interval. We analyse how sampling support and coverage control map error and verify the predicted paths on interior targets.
- **Sampling and inference trade-offs.** Controlled reallocation supports the benefit of targeting the propagation path. The preferred sampler also depends on the number of student evaluations and whether accuracy is measured by Map MSE or FID.

## Method

![Five interval-location distributions, fixed-duration sampling, and Eulerian and Lagrangian residual propagation for an interior target](docs/geometry.png)

For a flow from noise at $t=1$ to data at $r=0$, the student represents the map from source time $t$ to destination time $r$ by an average velocity:

$$
\widehat{\Phi}_{r,t}(z)=z-(t-r)u_\theta(z,r,t).
$$

To isolate interval location from duration, we sample the duration $\Delta=t-r$ independently of the normalized location $s$:

$$
r=(1-\Delta)s,\qquad t=r+\Delta.
$$

We compare Data ($s=0$), Beta-left ($\operatorname{Beta}(1,5)$), Uniform, Beta-right ($\operatorname{Beta}(5,1)$) and Noise ($s=1$), with the same duration distribution and 50% diagonal sampling probability. Students are trained by minimizing the full squared EMD or LMD residual with a frozen teacher.

### Error propagation

For a target interval $(a,b)$, let $e_{a,b}=\widehat{\Phi}_{a,b}(z_b)-z_a$, where $z_t$ follows the teacher trajectory. The two differential identities give distinct error representations:

**EMD — fixed destination**

$$
e_{a,b}=-\int_a^b R_E(z_t,a,t)\,dt.
$$

**LMD — fixed source**

$$
\|e_{a,b}\|\leq\int_a^b e^{L(r-a)}\|R_L(z_b,r,b)\|\,dr,
$$

where $L$ is a spatial Lipschitz constant for the teacher velocity. The predicted destination enters the LMD velocity evaluation, introducing a feedback term.

These paths suggest supervising intervals that share the relevant endpoint of the target map. The [report](docs/report.pdf) develops the error identities, identifiability analysis and stability bounds for sampling on or near these paths.

## Results

### Sampling preference

![One-step Map MSE for all five samplers under EMD and LMD on GMM and CIFAR-10](docs/sampling_comparison.png)

*10k updates, eight GMM seeds and three CIFAR-10 seeds. Thin lines connect paired runs; thick lines show arithmetic means. Per-coordinate Map MSE uses 4,096 GMM or 128 CIFAR-10 inputs.*

EMD achieves its lowest mean one-step Map MSE with Data sampling, while LMD achieves its lowest with Noise sampling, on both datasets at 10k updates. The Data–Noise preference reverses in all eight GMM seeds and all three CIFAR-10 seeds, and persists in the GMM at 50k updates.

[View the CIFAR-10 generated samples for both objectives and all five samplers](docs/cifar10.png) · [Per-seed results](results/README.md)

### Moving the target interval

![Mean Map MSE for three interior target intervals and six training paths](docs/target_relocation.png)

*GMM, 10k updates, eight seeds. For target $(a_i,b_i)$, $R_i$ fixes the destination at $a_i$ and $T_i$ fixes the source at $b_i$. Outlines indicate the lowest mean error in each row.*

When the target interval moves into the interior of the time triangle, the best mean training path follows the target: $R_i$ for EMD and $T_i$ for LMD. The paired path contrast has the predicted direction in all eight seeds at both 10k and 50k updates, after averaging the three targets within each seed.

### Controlled sampling interventions

Starting from the mismatched boundary, we reallocate the same fraction of off-diagonal intervals either to the matched boundary or to uniform locations, keeping the duration and replacement mask fixed.

- **EMD:** reallocating 10% to Data reduces mean one-step Map MSE by **45.8%** relative to uniform replacement on the GMM, with improvement in all eight seeds.
- **LMD:** the corresponding reallocation to Noise reduces boundary residual energy in all eight seeds, but improves Map MSE in five. Decomposing the error along the same trajectories reveals how velocity feedback and its interaction with the integrated residual contribute to this difference.

[View the dose-response and LMD error decomposition](docs/mechanism.png) · [Additional sampling interventions](results/README.md)

### Inference budget

![CIFAR-10 comparison of Map MSE and FID across one, two, four and eight student evaluations for both objectives and all five samplers](docs/inference_budget.png)

*Three seeds at 10k training updates. Map MSE uses 128 shared inputs; FID uses 5,000 generated images.*

For EMD, the lowest mean Map MSE shifts from Data at one evaluation to Beta-left at two and Uniform at four and eight. For LMD, Noise retains the lowest mean Map MSE across all four budgets.

The FID ranking differs: EMD Noise achieves the lowest mean FID at four and eight evaluations, while LMD Beta-right achieves the lowest mean FID from two to eight. A sampler that reproduces individual teacher outputs most accurately need not yield the best distributional fidelity.

## Interactive Lab

[Download the offline Lab](https://github.com/localrings/MLT_Project_Meanflow/raw/refs/heads/main/docs/lab.html) and open it in a browser. Compare all five sampling strategies on shared noise inputs, switch between EMD and LMD, change the training seed or budget, and explore the reallocation experiment. No installation or GPU is required.

## Reproduction

Replay the 288 published GMM checkpoints on CPU and verify the follow-up result tables:

```bash
git clone https://github.com/localrings/MLT_Project_Meanflow.git
cd MLT_Project_Meanflow
python -m pip install numpy==1.26.4
python src/verify.py --all --followup
```

The offline replay works with Python 3.10 or 3.11. See the [reproduction guide](docs/reproduction.md) for training and checkpoint restoration, and the [experiment index](results/README.md) for the full paired results, protocols and metric definitions.

## References

[MeanFlow](https://arxiv.org/abs/2505.13447) · [Flow Map Matching](https://arxiv.org/abs/2406.07507) · [Rectified Flow](https://arxiv.org/abs/2209.03003)
