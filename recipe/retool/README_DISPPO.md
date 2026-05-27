# DisPPO ReTool — Multi-turn Tool-Augmented Reasoning

This recipe contains the multi-turn tool-augmented reasoning experiments from
the DisPPO paper (ICML 2026 submission, §Multi-turn Tool-Augmented Reasoning).

## What this recipe does

The agent is trained to solve math problems (DAPO-Math-17k) by interleaving
**code-execution tool calls** with reasoning. Each rollout is a multi-turn
conversation:

1. user asks a math problem,
2. assistant emits Python code in a tool-call,
3. SandboxFusion runs the code and returns stdout,
4. assistant either keeps refining or emits a final ``\boxed{...}`` answer.

The setup follows ReTool ([Feng et al. 2025](https://arxiv.org/abs/2504.11536))
for fair comparison.

## Files

```
recipe/retool/
├── retool.py                              # CustomRLHFDataset + CustomSandboxFusionTool
│                                          # + reward functions (compute_score_wtool_neg)
├── retool_sft_preprocess.py               # Convert ReTool-SFT dataset to multi-turn format
├── retool_multi_turn_sft_preprocess.py    # Alternative SFT preprocess (multi-turn split)
├── sandbox_fusion_tool_config.yaml        # Tool config: edit `sandbox_fusion_url`
├── run_qwen2-32b_sft.sh                   # SFT step (upstream, 32B)
├── run_qwen2.5_{7b,32b}_sp{4,8}.sh        # SFT step alternates (upstream)
│
├── run_qwen2-7b_disppo.sh                 # DisPPO main: DGAE + NC-QR-DQN critic
├── run_qwen2-7b_ppo.sh                    # PPO baseline: scalar critic + GAE
└── run_qwen2-7b_dapo.sh                   # DAPO baseline: GRPO, no critic
```

## Algorithm differences

| Recipe | adv_estimator | Critic | Notes |
|---|---|---|---|
| **DisPPO (Ours)** | `dgae` | NC-QR-DQN distributional head, 51 quantiles | `q_i = β + α·ψ(u_i)`, `α = Softplus(·)`, `ψ` monotone — structurally guarantees `q_1 < ... < q_N` |
| PPO | `gae` | scalar value head | standard PPO with critic_lr=2e-6 |
| DAPO | `grpo` | (none — group-relative baseline) | aligned with ReTool §667: no dynamic sampling |

> **Note on the head choice for DisPPO ReTool**: The paper's main method
> (§method) describes the **delta** distributional head (used by the math
> recipes in `recipe/disppo/`). The multi-turn experiments in this recipe
> instead use the **NC-QR-DQN** head, an ablation with unbounded-output
> structurally-monotonic quantiles. Both are implemented in
> `verl/utils/distributional_critic_model.py`; selection is via
> `+critic.distributional_type=delta|nc_qr_dqn`.

## Reward function

All three scripts use ``compute_score_wtool_neg`` from `retool.py`:

- Base correctness from `math_dapo.compute_score(..., incorrect_score=-1)`
  (wrong answer → ``-1``).
- Tool-call shaping bonus ``(num_turns - 2) / 2 * 0.1``:
  * if wrong, the bonus is added but **capped at 0** (only reduces
    the magnitude of the penalty);
  * if correct and the agent actually used the tool, give ``+1`` extra.

## How to run

### 0. Prerequisites

1. **SFT base model**: this recipe assumes a Qwen2.5-7B-Instruct checkpoint
   that has been SFT-tuned on the ReTool-SFT dataset. Default path:
   `${BASE_MODEL_DIR}/qwen2.5-7b-instruct-sft/global_step_372_merge`.
   To regenerate it, run `run_qwen2-32b_sft.sh` after preparing the SFT data
   via `python3 recipe/retool/retool_sft_preprocess.py` (adapt the model
   path to 7B).
2. **SandboxFusion service**: edit `sandbox_fusion_tool_config.yaml` and
   replace `sandbox_fusion_url` with the URL of your sandbox service. You
   can also override it at runtime via the ``SANDBOX_FUSION_URL`` env var.
3. **Datasets**: download to `${BASE_DATA_DIR}/`:
   - `BytedTsinghua-SIA/DAPO-Math-17k` (training)
   - `Maxwell-Jia/AIME_2024` and `yentinglin/aime_2025` (evaluation)
4. Set `BASE_DATA_DIR / BASE_MODEL_DIR / BASE_CHECKPOINT_DIR` env-style
   variables in the scripts (defaults point at the AWS path layout used to
   run the paper experiments).

### 1. Train

```bash
cd ICML2026/verl
bash recipe/retool/run_qwen2-7b_ppo.sh        # PPO baseline
bash recipe/retool/run_qwen2-7b_dapo.sh       # DAPO baseline
bash recipe/retool/run_qwen2-7b_disppo.sh     # DisPPO (Ours)
```

### 2. Validation only

```bash
MODE=val bash recipe/retool/run_qwen2-7b_disppo.sh
```

This runs validation on the AIME-2024/2025 test sets with 64 samples per
prompt for unbiased pass@k / avg@k estimation.

## (Optional) Train your own SFT base model

The three RL scripts assume the base policy has already been supervised-fine-tuned
to emit Hermes-style tool calls (the ReTool format). The paper uses the
publicly available **ReTool-SFT** checkpoint
([JoeYing/ReTool-SFT on HuggingFace](https://huggingface.co/JoeYing/ReTool-SFT))
as a drop-in starting point, which is the simplest path.

If you want to reproduce or replace the SFT step from scratch, this recipe
also ships the upstream SFT pipeline (preserved from
[verl/recipe/retool@v0.5.0](https://github.com/volcengine/verl/tree/v0.5.0/recipe/retool)):

```bash
# 1) Build the SFT dataset (chat-formatted, with tool-call schema)
python recipe/retool/retool_sft_preprocess.py \
    --output_dir ${BASE_DATA_DIR}/retool_sft

# Alternative: multi-turn split format
python recipe/retool/retool_multi_turn_sft_preprocess.py \
    --output_dir ${BASE_DATA_DIR}/retool_sft_multiturn

# 2) Run SFT (pick the script matching your model size / sequence-parallel budget)
bash recipe/retool/run_qwen2.5_7b_sp4.sh        # Qwen2.5-7B-Instruct, SP=4
bash recipe/retool/run_qwen2-32b_sft.sh         # Qwen2.5-32B-Instruct
bash recipe/retool/run_qwen2.5_32b_sp8.sh       # Qwen2.5-32B-Instruct, SP=8
bash recipe/retool/run_qwen3_4b_sp4.sh          # Qwen3-4B, SP=4
```

After SFT finishes, point `MODEL_PATH` in the RL scripts
(`run_qwen2-7b_{disppo,ppo,dapo}.sh`) at the merged SFT checkpoint, e.g.
`${BASE_CHECKPOINT_DIR}/retool-sft/.../global_step_NNN_merge`.

These SFT scripts come from upstream verl unchanged and are independent of
the DisPPO additions — they only train the base policy on tool-formatted data,
not the RL algorithm itself.

## Hyperparameters (shared across the three scripts)

| Knob | Value |
|---|---|
| NNODES × GPUS | 2 × 8 |
| max_prompt_length | 2048 |
| max_response_length | 16384 |
| max_turns (user / assistant) | 8 / 8 |
| train_batch_size | 128 |
| ppo_mini_batch_size | 32 (actor), 64 (critic for DisPPO/PPO) |
| n_resp_per_prompt | 16 |
| actor_lr | 1e-6 |
| critic_lr | 5e-5 (DisPPO), 2e-6 (PPO), n/a (DAPO) |
| total_epochs | 1 |

DisPPO-specific:
- num_quantiles = 51
- distributional_type = nc_qr_dqn
- psi_type = identity
- alpha_init = 1.0, beta_init = 0.0
- use_dltv = False (DLTV exploration bonus disabled)

## Citation

```bibtex
@inproceedings{disppo2026,
  title={Distributional PPO for Large Language Models},
  author={...},
  booktitle={ICML 2026},
  year={2026}
}

@article{feng2025retool,
  title={ReTool: Reinforcement Learning for Strategic Tool Use in LLMs},
  author={Feng et al.},
  journal={arXiv:2504.11536},
  year={2025}
}
```
