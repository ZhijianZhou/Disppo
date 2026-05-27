#!/bin/bash

set -x

# ================= EXPERIMENT INDEX =================
# 用于并行实验标识，通过环境变量传入: INDEX=1 bash run_qwen2-7b_distrl_nc_w_group.sh
INDEX="${INDEX:-0}"

# ================= MODE CONFIGURATION =================
MODE="${MODE:-train}"

if [ "$MODE" = "val" ]; then
    val_only=True
    val_n_samples=256
    echo "🔍 [VALIDATION MODE] Using 256 samples for validation"
elif [ "$MODE" = "train" ]; then
    val_only=False
    val_n_samples=32
    echo "🚀 [TRAINING MODE] Using 32 samples for validation"
else
    echo "❌ ERROR: Invalid MODE='$MODE'. Must be 'train' or 'val'"
    exit 1
fi
# ================= END MODE CONFIGURATION =================

export VLLM_USE_V1=1
export PYTHONPATH=$PWD:$PYTHONPATH
export NCCL_AVOID_RECORD_STREAMS=1
export NCCL_P2P_DISABLE=1

# Set HF_TOKEN / WANDB_KEY via env vars before running (do NOT hardcode):
#   export HF_TOKEN="hf_xxx"; export WANDB_KEY="xxx"

# huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential

# wandb login "${WANDB_KEY}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1

export HYDRA_FULL_ERROR=1
# ================= gpus =================
NNODES=2
echo "login_shell=$(shopt -q login_shell && echo yes || echo no), interactive=$([[ $- == *i* ]] && echo yes || echo no), sourced_bashrc=$(grep -c 'PS1' ~/.bashrc)"

GPUS_PER_NODE=8

# ================= data/model =================
BASE_DATA_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/datasets
BASE_MODEL_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/Model
BASE_CHECKPOINT_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints

dapo_math_17k="${BASE_DATA_DIR}/dapo_17k/train.parquet"
aime_2024="${BASE_DATA_DIR}/aime24/test.parquet"
aime_2025="${BASE_DATA_DIR}/aime25/test.parquet"
aime_2026="${BASE_DATA_DIR}/aime26/test.parquet"
TRAIN_FILE="['$dapo_math_17k']"
TEST_FILE="['$aime_2025','$aime_2024','$aime_2026']"
pip install math-verify

experiment_name=qwen2.5-7b-distrl-nc-w-group-dapo-${INDEX}
MODEL_PATH="${BASE_MODEL_DIR}/Qwen/Qwen2.5-Math-7B"
critic_model_path=$MODEL_PATH

# wandb
project_name=vapo
default_local_dir=$BASE_CHECKPOINT_DIR/$project_name/$experiment_name
mkdir -p ${default_local_dir}


# ================= algorithm =================
adv_estimator=dgae  # Use DGAE (Distributional GAE) for advantage estimation

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

max_turns=8
actor_lr=1e-6
critic_lr=2e-6
gae_gamma=1.0
gae_lam=1.0

# ================= DGAE (Distributional GAE) =================
use_distributional_critic=True
num_quantiles=51
nonneg_transform=softplus
reward_min=0
reward_max=1.0
use_dltv=False
dltv_c=1.0

# ================= sequence length =================
max_prompt_length=$((1024 * 1))
max_response_length=$((1024 * 3))

enable_overlong_buffer=False
overlong_buffer_len=$((1024 * 1))
overlong_penalty_factor=1.0

loss_agg_mode="token-mean"

enable_filter_groups=True
filter_groups_metric=acc
max_num_gen_batches=10
train_prompt_bsz=512
gen_prompt_bsz=$((train_prompt_bsz * 2))
n_resp_per_prompt=16
n_resp_per_prompt_val=32
train_prompt_mini_bsz=32

temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_top_p=1.0
val_temperature=0.65
critic_warmup=30

# ================= performance =================
gen_tp=1 # vllm
sp_size=1 # train
use_dynamic_bsz=True
offload=True
actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 1 ))
critic_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 4 ))
log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 4 ))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))

NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET FI_LOG_LEVEL=info python3 -m recipe.disppo.main_dapo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.return_raw_chat=True \
    data.prompt_key=prompt \
    data.truncation='left' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.train_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.gamma=${gae_gamma} \
    algorithm.lam=${gae_lam} \
    +algorithm.use_dltv=${use_dltv} \
    +algorithm.dltv_c=${dltv_c} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    algorithm.filter_groups.metric=${filter_groups_metric} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_max_token_len_per_gpu} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=${actor_lr} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.90 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=${val_n_samples} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    +critic.use_distributional_critic=$use_distributional_critic \
    +critic.num_quantiles=$num_quantiles \
    +critic.nonneg_transform=$nonneg_transform \
    +critic.reward_min=$reward_min \
    +critic.reward_max=$reward_max \
    critic.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    critic.ppo_epochs=1 \
    critic.optim.lr=$critic_lr \
    critic.model.use_remove_padding=True \
    critic.model.path=$critic_model_path \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_max_token_len_per_gpu=$critic_max_token_len_per_gpu \
    critic.ulysses_sequence_parallel_size=${sp_size} \
    critic.use_dynamic_bsz=True \
    critic.model.fsdp_config.param_offload=$offload \
    critic.model.fsdp_config.optimizer_offload=$offload \
    reward_model.reward_manager=batch \
    custom_reward_function.path=recipe/disppo/reward_function_batch.py \
    custom_reward_function.name=compute_score_batch \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    trainer.critic_warmup=$critic_warmup \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${experiment_name}" \
    trainer.n_gpus_per_node=$GPUS_PER_NODE \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=False \
    trainer.val_only=${val_only} \
    trainer.test_freq=10 \
    trainer.save_freq=30 \
    trainer.total_epochs=50 \
    trainer.default_local_dir="${default_local_dir}" \
    trainer.rollout_data_dir="${default_local_dir}/rollout" \
    trainer.validation_data_dir="${default_local_dir}/validation" \
    trainer.resume_mode="auto"
