# Method and simulator results

## Method

### World model

Every variant is a JEPA latent world model with the same structure:

$$z_t = f_\theta\big(x_{t-H+1..t},\ a_{t-H..t-1}\big), \qquad \hat z_{k+1} = g_\phi(\hat z_k, a_k), \quad \hat z_0 = z_t$$

with $H = 40$ steps of 10 ms (125 for `longer_history`) and a latent of size 64. Training minimizes

$$L = \frac{1}{U}\sum_{k=1}^{U} \big\lVert \hat z_{t+k} - \operatorname{sg}(z_{t+k}) \big\rVert^2 + 20\,\mathrm{SIGReg}(z_t) + 0.1\,\big\lVert W z_t + b - o_t \big\rVert^2$$

where $z_{t+k}$ encodes the window shifted to end at $t+k$, $\operatorname{sg}$ is a stop-gradient, SIGReg keeps the
latents near an isotropic Gaussian, and the last term (state anchor, training only) keeps the newest normalized
observation $o_t$ readable from $z_t$. The rollout length $U$ ramps from 10 to 80 over the first 30% of 40,000 steps
(batch 128, learning rate $10^{-3}$, cosine to $10^{-5}$, 2,000 warm-up steps). The planner reads the latents through
the base repository's whole-body prober (4-member ensemble, `mpc.py train-prober`, 6,000 steps).

| Variant (`model/`) | Encoder | Predictor | Seeds |
|---|---|---|---|
| `tcn_anchor` | TCN over all sensors + TCN over all commands | residual MLP | 0–4 |
| `split_encoder` | one TCN per part (body, joint 1, joint 2, gripper, payload token), attention across parts, a 16-dim latent slice per part group | residual MLP | 0–4 |
| `per_part_predictor_own` | split encoder | one MLP per part block, messages between blocks, each part sees its own commands | 0–1 |
| `per_part_predictor_all` | split encoder | as above, each part sees all commands | 0–1 |
| `hybrid` | 32-dim global TCN slice + four 8-dim part blocks | residual MLP | 0–4 |
| `longer_history` | TCN, 125-step history | residual MLP | 0–2 |

`model/main.py` lists the variants and builds or loads any of them; `config/train/<variant>.yaml` holds each training
config.

### Planner gain

The planner's body-rate model per axis is

$$\dot\omega = \Big(\frac{1}{\tau} + A\Big)(u - \omega) + B\,\ddot q + C\,(q - q_0) + r_\omega$$

with $A, B, C, r_\omega$ predicted by the world model and $\tau$ from the prober's sheet. The response
$1/\tau + A$ that the planner works with is a planner setting, not something the world model can learn well: the
planner flies best when it is far above the real drone's. The wrapper therefore sets, per axis,

$$\tau_{\text{planner}} = \frac{1}{G - \operatorname{median}(A)}$$

with the model's median $A$ along flights (`weights/<variant>/seed<k>/planner.json`), so every model gets the same
response $G$. With `compensation: consistent` each learned pass adds

$$\Big(\frac{1}{\tau_{\text{model}}} - \frac{1}{\tau_{\text{planner}}}\Big)(u - \omega)$$

to $r_\omega$ along the plan it was computed for, so the predicted trajectory along that plan stays the model's own
and only the slope seen by the solver changes. One value of $G$ was found by search in simulation and suits all
variants.

## Experiments

All in the training simulator on the 336-flight suite (or its halves), latency 3 unless noted. "Base model" is the
base repository's architecture and settings trained on the same data.

**World model**

| Experiment | What changed | Outcome |
|---|---|---|
| State anchor | a training-only readout of the newest measurement from the latent, weights 0.1 to 3 | joint angles and payload become readable from the latent and closed-loop tracking stays as without it; 0.1 is used in every variant (`tcn_anchor` is the TCN with it) |
| Per-part encoder | one TCN per part with attention across parts | `split_encoder`; better on randomized plants than the TCN at 1 round, worse at 2 |
| Per-part predictor | one predictor block per part, each part sees its own or all commands | `per_part_predictor_own`, `per_part_predictor_all`; both worse than the hybrid |
| Hybrid encoder | a global TCN slice next to per-part slices | `hybrid`; the best model at 1 round; at 2 rounds ahead of the other variants, level with the base model on randomized plants (−0.10 cm, not significant) and 0.5 cm better on the nominal plant |
| Longer history | 125 instead of 40 steps of history | `longer_history`; level with the TCN at 1 round, better than it at 2 rounds (0.26 cm), 0.14 cm behind the hybrid |
| Seeds | 5 seeds per family (2–3 for the slower ones) | the ranking holds across seeds; the spread is in the results table |

**Planner**

| Experiment | What changed | Outcome |
|---|---|---|
| Time-constant scaling | planner $\tau \times 0.25 / 0.5 / 1 / 2$ on the base model, 1 and 2 rounds | no gain at 1 round; a gain only with 2 or more rounds |
| Response along flights | logged the planner's response $1/\tau + A$ per axis for every model | roll: base model and TCN about $24\ \mathrm{s^{-1}}$, hybrid about $8$, real drone about $7$; models disagree, so the response is set as one planner value instead |
| Response strength | one response $G$ for all models at 5 levels ($24$ to $101\ \mathrm{s^{-1}}$ roll), 2 rounds | a stronger response helps every model; the weakest is about 0.3 cm worse |
| Automatic $G$ search | compass search per family on half of the flights, checked on the other half | shared $G = [136.9,\ 113.4,\ 30.8]$ within 0.03 cm of each family's own best |
| Latency and solver rounds | latency 2 and 3 × 1 and 2 rounds × 4 values of $G$ (base model, TCN, hybrid) | the shared $G$ stays best in every case and latency 2 changes almost nothing; 1 round helps the hybrid by 0.40 cm (base model 0.13 cm worse, TCN level) but loses 1.5–2 times as many boundary flights |
| Other variants at the shared $G$ | every variant and seed at 1 and 2 rounds | the results table below |
| Planner timing | 1 to 3 rounds per model, one x86 core | hybrid about 1.3 times the TCN per replan; 1 round about 3.2 ms (hybrid), 2 rounds about 5.3 ms |
| Base checkpoint | a checkpoint trained with the base repository, its own planner, same flights | the last table below |

## Test setup compared with the base repository

| | Base repository | This repository |
|---|---|---|
| Closed-loop testing | training simulator, Gazebo (circle and figure-eight, 4 seeds), Orin, vehicle hover | training simulator only (no Gazebo, no Orin, no vehicle) |
| Test suite | per configuration 8 randomized, 8 boundary, 5 nominal, 5 push and 8 tuning cases (`results/simulation/`) | 336 flights per model: 6 scenarios × (nominal + 30 randomized + 20 boundary plants), flight seed 17, plus the nominal plant with flight seeds 18–22; 12 s each |
| Latency | 2 in most published simulator runs, 3 in the Orin-timed ones (simulator default 3) | 3; 2 checked as well |
| Solver rounds | 1 | 1 (default) and 2 (`flight_r2*.yaml`) |
| Planner $\tau$ | prober sheet | $1/(G - \operatorname{median}A)$ with one shared $G$ |
| World model training | `JEPA/` trainer, `configs/jepa.yaml` | `training/`, same data and base settings, plus the state anchor and the variant changes |
| Dataset | `./run.sh data` | same generator and `configs/datagen.yaml`, 4 × 5,000 trajectories, seeds 20000–20003 |
| Data split | `datagen.split` | the same split (same rule and seed), computed by the trainer |
| Prober | `mpc.py train-prober` | the same command, through the wrapper |

## Simulator results (shared $G$, latency 3)

Median position error (cm) on the flights every model finished (172 randomized, 75 boundary, 33 nominal), median
over seeds; lost boundary flights out of 120 per model; median planner step time on one x86 CPU core (4 simulations in parallel).

| Model | 1 round: randomized / boundary / nominal | Lost | Step | 2 rounds: randomized / boundary / nominal | Lost | Step |
|---|---|---|---|---|---|---|
| base TCN model, same data | 4.05 / 4.90 / 3.72 | 36 | 3.1 ms | 3.83 / 4.33 / 3.60 | 17 | 4.9 ms |
| `tcn_anchor` | 3.96 / 4.51 / 3.33 | 28–34 | 3.1–3.4 ms | 3.93 / 4.37 / 3.43 | 17–19 | 4.9 ms |
| **`hybrid`** | **3.27 / 4.27 / 2.58** | 35–38 | 3.8–4.2 ms | 3.69 / 4.33 / 2.85 | 20–24 | 6.3 ms |
| `split_encoder` | 3.70 / 4.54 / 3.48 | 28–39 | 3.5–3.6 ms | 4.27 / 4.89 / 4.21 | 16–22 | 5.9 ms |
| `per_part_predictor_own` | 4.62 / 7.44 / 3.94 | 36–38 | 4.1 ms | 4.18 / 5.81 / 4.68 | 17–19 | 7.1 ms |
| `per_part_predictor_all` | 3.81 / 5.00 / 3.72 | 30–31 | 4.0–4.2 ms | 3.76 / 4.44 / 4.28 | 16–20 | 7.1 ms |
| `longer_history` | 4.01 / 4.61 / 3.46 | 28–32 | 3.5–3.7 ms | 3.57 / 4.86 / 3.49 | 14–20 | 6.1 ms |

The hybrid with 1 round is the best setup: 0.53 cm better than the base model on randomized plants and 0.85 cm on the
nominal one, paired over the same flights, with every seed better. With 1 round every model loses about twice as many
boundary flights as with 2. The Orin timing is not measured yet.

### A base-repository checkpoint in the same suite

A checkpoint trained with the base repository (24 inputs, 40,000 steps), flown with its own planner, next to this
repository's models, on the same 180 randomized and 120 boundary flights (latency 3, 1 round unless noted):

| Model, planner | Randomized | Lost boundary | Step |
|---|---|---|---|
| base checkpoint, base planner | 4.58 | 19 | 3.2 ms |
| base model trained here, base planner | 4.86 | 17 | 3.2 ms |
| base model trained here, shared $G$ | 4.18 | 36 | 3.1 ms |
| `hybrid` seed 0, shared $G$ | 3.11 | 36 | 3.8 ms |
| `hybrid` seed 0, shared $G$, 2 rounds | 3.74 | 22 | 6.3 ms |

Paired over the same flights the hybrid is 1.27 cm [1.02, 1.42] better than the base checkpoint on randomized plants
with 1 round and 0.91 cm [0.71, 1.08] with 2 rounds; on the boundary plants both finish, the two are level with
2 rounds.
