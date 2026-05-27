# DisPPO: Distributional PPO with Quantile Critic

This recipe contains the official release implementation of **DisPPO** (ICML 2026 submission),
built on top of `verl v0.5.0` + the DAPO recipe.

## What it adds

DisPPO replaces the standard scalar-value critic in PPO with a **non-parametric quantile-regression
critic** and introduces **DGAE** (Distributional Generalized Advantage Estimation):

- **Quantile critic** (`verl/utils/distributional_critic_model.py`):
  predicts `N` quantiles per token by composing a *center head* (β) with a *delta head* (φ → α)
  via a non-negative softplus transform, guaranteeing non-crossing
  (`q_{i+1} > q_i`) and bounded output to `[reward_min, reward_max]`.
- **DGAE estimator** (`verl/trainer/ppo/core_algos.py::compute_distributional_gae_advantage_return`):
  aggregates per-quantile values into a scalar via `risk_mode ∈ {mean, median, cvar}`
  for advantage GAE, while propagating per-quantile TD(λ) returns for the critic loss.
- **Quantile Huber loss with PPO-style value clipping**
  (`verl/trainer/ppo/core_algos.py::compute_quantile_value_loss`).
- **Optional DLTV exploration bonus**: variance of upper-half quantiles, clipped relative
  to `|A_t|` and decayed as `c·sqrt(log(t+1)/(t+1))`.
- **Worker integration**
  (`verl/workers/critic/distributional_critic.py` + `fsdp_workers.py` patch):
  routes the distributional critic through the existing FSDP critic worker
  with output key `quantile_values: [B, L, N]`.

## Files

```
recipe/disppo/
├── run_qwen2-7b_distrl_nc_w_group.sh   # main DGAE experiment entry (Qwen2.5-Math-7B + DAPO + DGAE)
├── run_qwen2-7b-ppo.sh                 # PPO baseline (scalar critic + GAE)
├── run_qwen2-7b-dapo.sh                # DAPO baseline (GRPO + filter_groups, no critic)
├── reward_function_batch.py            # batch reward manager for math problems
├── eval_grader.py                      # math equivalence grader (sympy / math_eval)
├── eval_parser.py                      # LaTeX / answer extraction
└── eval_utils.py                       # eval helpers

verl/utils/distributional_critic_model.py        # delta-head quantile value model
verl/workers/critic/distributional_critic.py     # DistributionalDataParallelPPOCritic
```

## Patched core verl files (relative to v0.5.0)

| File | Purpose | Lines |
|---|---|---|
| `verl/trainer/ppo/core_algos.py` | DGAE enum + `compute_distributional_gae_advantage_return` + `compute_quantile_value_loss` | +242 |
| `verl/trainer/ppo/ray_trainer.py` | DGAE branch in `compute_advantage()` and `use_critic` | +30 |
| `verl/trainer/ppo/metric_utils.py` | `critic/quantile_var/*` and `critic/quantile_std/*` metrics | +23 |
| `verl/workers/fsdp_workers.py` | Load distributional value head + bind `DistributionalDataParallelPPOCritic` + emit `quantile_values` key | +56/-5 |
| `verl/workers/critic/__init__.py` | Export `DistributionalDataParallelPPOCritic` | +1 |

## How to run

```bash
cd ICML2026/verl

# Main DGAE experiment (DisPPO, ours)
bash recipe/disppo/run_qwen2-7b_distrl_nc_w_group.sh

# PPO baseline (scalar critic + GAE)
bash recipe/disppo/run_qwen2-7b-ppo.sh

# DAPO baseline (GRPO + filter_groups)
bash recipe/disppo/run_qwen2-7b-dapo.sh
```

All three scripts share the same base model (`Qwen2.5-Math-7B`), training data
(`dapo_17k`), validation set (`aime24/25/26`), reward function
(`reward_function_batch.py::compute_score_batch`), batch sizes, learning rates,
node count (`NNODES=2`, 8 GPUs/node), and rollout settings — they differ only in
the algorithm-level configuration so that the comparison is apples-to-apples.

### Paper experiment ↔ script mapping

| Paper baseline | Script | Key flags |
|---|---|---|
| **PPO** | `run_qwen2-7b-ppo.sh` | `algorithm.adv_estimator=gae`, scalar critic |
| **DAPO** | `run_qwen2-7b-dapo.sh` | `algorithm.adv_estimator=grpo` + `algorithm.filter_groups.enable=True` |
| **DisPPO (Ours)** | `run_qwen2-7b_distrl_nc_w_group.sh` | `algorithm.adv_estimator=dgae` + `critic.use_distributional_critic=True` + DAPO filter_groups |

## Key configuration knobs

These are added on the Hydra command line via `+algorithm.*` and `+critic.*`:

```yaml
algorithm:
  adv_estimator: dgae        # picks DGAE branch in compute_advantage
  use_dltv: false            # optional DLTV exploration bonus
  dltv_c: 1.0                # base DLTV coefficient
  risk_mode: mean            # {mean, median, cvar} for value aggregation
  cvar_alpha: 0.25           # CVaR fraction (only if risk_mode=cvar)

critic:
  use_distributional_critic: true   # enables the quantile critic worker + value head
  num_quantiles: 51                 # N
  nonneg_transform: softplus        # φ -> α, guarantees non-crossing
  reward_min: 0.0                   # lower output bound
  reward_max: 1.0                   # upper output bound
  v_head_init_strategy: normal
  v_head_initializer_range: 0.2
  dropout_prob: 0.1

reward_model:
  reward_manager: batch             # batch reward manager from this recipe

custom_reward_function:
  path: recipe/disppo/reward_function_batch.py
  name: compute_score_batch
```

## Citation

If you use this code, please cite:

```
@inproceedings{disppo2026,
  title={Distributional PPO for Large Language Models},
  author={...},
  booktitle={ICML 2026},
  year={2026}
}
```

## License

Apache-2.0, identical to upstream verl.
