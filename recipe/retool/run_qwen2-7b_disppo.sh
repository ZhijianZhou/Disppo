#!/bin/bash
# DisPPO ReTool main experiment (multi-turn tool-augmented reasoning).
#
# Algorithm   : DGAE (Distributional GAE) with NC-QR-DQN quantile critic head
# Base model  : Qwen2.5-7B-Instruct + multi-turn SFT (ReTool-SFT)
# Train data  : DAPO-Math-17k
# Eval data   : AIME 2024 / 2025
# Tool        : SandboxFusion code interpreter (Python)
#
# Paper: §Multi-turn Tool-Augmented Reasoning in DisPPO (ICML 2026 submission).

set -x

# ================= MODE =================
MODE="${MODE:-train}"
if [ "$MODE" = "val" ]; then
    val_only=True
    val_n_samples=64
    echo "[VALIDATION MODE] using ${val_n_samples} samples"
elif [ "$MODE" = "train" ]; then
    val_only=False
    val_n_samples=30
    echo "[TRAINING MODE] using ${val_n_samples} samples for periodic validation"
else
    echo "ERROR: invalid MODE='$MODE'. Must be 'train' or 'val'."
    exit 1
fi

export VLLM_USE_V1=1
export PYTHONPATH=$PWD:$PYTHONPATH
export NCCL_AVOID_RECORD_STREAMS=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export HYDRA_FULL_ERROR=1

# ================= secrets (replace with your own) =================
# huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential
# wandb login "${WANDB_KEY}"

# ================= gpus =================
NNODES=2
GPUS_PER_NODE=8

# ================= data/model/tool =================
BASE_DATA_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/datasets
BASE_MODEL_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/Model
BASE_CHECKPOINT_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints

dapo_math_17k="${BASE_DATA_DIR}/BytedTsinghua-SIA/DAPO-Math-17k"
aime_2024="${BASE_DATA_DIR}/Maxwell-Jia/AIME_2024"
aime_2025="${BASE_DATA_DIR}/yentinglin/aime_2025"

train_files="['$dapo_math_17k']"
test_files="['$aime_2024','$aime_2025']"

# Path to the SandboxFusion tool config; edit
# ``recipe/retool/sandbox_fusion_tool_config.yaml`` to point at your sandbox
# service URL.
tool_config_path="${PWD}/recipe/retool/sandbox_fusion_tool_config.yaml"

# Multi-turn SFT base model (qwen2.5-7b-instruct + ReTool-SFT, see
# ``recipe/retool/retool_sft_preprocess.py`` for SFT data preparation).
MODEL_PATH="${BASE_MODEL_DIR}/qwen2.5-7b-instruct-sft/global_step_372_merge"
critic_model_path=$MODEL_PATH

# wandb / checkpoint
project_name=retool
experiment_name=qwen2.5-7b_disppo_retool
default_local_dir=$BASE_CHECKPOINT_DIR/$project_name/$experiment_name
mkdir -p ${default_local_dir}

# ================= algorithm =================
adv_estimator=dgae

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

# DGAE distributional critic configuration. NC-QR-DQN head: q_i = β + α·ψ(u_i)
# with α = Softplus(·) and ψ monotone, structurally guaranteeing non-crossing
# quantiles (paper §method describes the delta variant; this multi-turn
# experiment uses the NC-QR-DQN variant — see README_DISPPO.md).
use_distributional_critic=True
distributional_type=nc_qr_dqn
num_quantiles=51
psi_type=identity
alpha_init=1.0
beta_init=0.0
use_dltv=False
dltv_c=1.0

# ================= rollout / training =================
max_turns=8
max_prompt_length=2048
max_response_length=16384
actor_lr=1e-6
critic_lr=5e-5
gae_gamma=1.0
gae_lam=1.0
critic_warmup=30

train_batch_size=128
ppo_mini_batch_size=32
n_resp_per_prompt=16

# ================= performance =================
infer_tp=1
train_sp=2
offload=True

actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 1 ))
critic_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 2 ))
log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 4 ))

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$adv_estimator \
    algorithm.use_kl_in_reward=$use_kl_in_reward \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    algorithm.gamma=$gae_gamma \
    algorithm.lam=$gae_lam \
    +algorithm.use_dltv=$use_dltv \
    +algorithm.dltv_c=$dltv_c \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.return_raw_chat=True \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.custom_cls.path=recipe/retool/retool.py \
    data.custom_cls.name=CustomRLHFDataset \
    custom_reward_function.path=recipe/retool/retool.py \
    custom_reward_function.name=compute_score_wtool_neg \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.use_kl_loss=$use_kl_loss \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_max_token_len_per_gpu \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$train_sp \
    actor_rollout_ref.actor.fsdp_config.param_offload=$offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$offload \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$log_prob_max_token_len_per_gpu \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$val_n_samples \
    +critic.use_distributional_critic=$use_distributional_critic \
    +critic.distributional_type=$distributional_type \
    +critic.num_quantiles=$num_quantiles \
    +critic.psi_type=$psi_type \
    +critic.alpha_init=$alpha_init \
    +critic.beta_init=$beta_init \
    critic.ppo_mini_batch_size=64 \
    critic.ppo_epochs=2 \
    critic.optim.lr=$critic_lr \
    critic.model.use_remove_padding=True \
    critic.model.path=$critic_model_path \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_max_token_len_per_gpu=$critic_max_token_len_per_gpu \
    critic.ulysses_sequence_parallel_size=$train_sp \
    critic.model.fsdp_config.param_offload=$offload \
    critic.model.fsdp_config.optimizer_offload=$offload \
    trainer.critic_warmup=$critic_warmup \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=$GPUS_PER_NODE \
    trainer.val_before_train=False \
    trainer.val_only=$val_only \
    trainer.log_val_generations=4 \
    trainer.nnodes=$NNODES \
    trainer.save_freq=10 \
    trainer.default_local_dir=$default_local_dir \
    trainer.rollout_data_dir=$default_local_dir/rollout \
    trainer.validation_data_dir=$default_local_dir/validation \
    trainer.test_freq=10 \
    trainer.total_epochs=1
