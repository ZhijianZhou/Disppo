#!/bin/bash

set -x

# ================= MODE CONFIGURATION =================
# Set MODE=train for training or MODE=val for validation
MODE="${MODE:-train}"  # 默认训练模式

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
export NCCL_NET_PLUGIN=ofi

# export HF_HOME=/cfs_turbo/beauzbhe/huggingface

# Set HF_TOKEN / WANDB_KEY via env vars before running (do NOT hardcode):
#   export HF_TOKEN="hf_xxx"; export WANDB_KEY="xxx"

# huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential

# wandb login "${WANDB_KEY}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1

# Ray configuration
export HYDRA_FULL_ERROR=1



# ================= gpus =================
NNODES=2
GPUS_PER_NODE=8

# ================= data/model =================
BASE_DATA_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/datasets
BASE_MODEL_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/Model
BASE_CHECKPOINT_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints

dapo_math_17k="${BASE_DATA_DIR}/dapo_17k/train.parquet"
aime_2024="${BASE_DATA_DIR}/aime24/test.parquet"
aime_2025="${BASE_DATA_DIR}/aime25/test.parquet"
aime_2026="${BASE_DATA_DIR}/aime26/test.parquet"
other_datasets="${BASE_DATA_DIR}/combined.parquet"
TRAIN_FILE="['$dapo_math_17k']"
TEST_FILE="['$aime_2025','$aime_2024','$aime_2026']"
# TEST_FILE="['$aime_2025','$aime_2024','$aime_2026','$other_datasets']"
pip install math-verify
experiment_name=qwen2.5-7b-dapo-aws
MODEL_PATH="${BASE_MODEL_DIR}/Qwen/Qwen2.5-Math-7B"

# wandb
project_name=dapo
default_local_dir=$BASE_CHECKPOINT_DIR/$project_name/$experiment_name
mkdir -p ${default_local_dir}

# ================= logging =================
LOG_DIR="${default_local_dir}/log"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/$(date '+%Y-%m-%d_%H-%M-%S').log"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "============================================"
echo "Log file: ${LOG_FILE}"
echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

# ================= algorithm (DAPO specific) =================
adv_estimator=grpo  # Use GRPO for DAPO (from test_dapo_7b.sh)

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

# ================= sequence length =================
max_prompt_length=$((1024 * 1))  # DAPO uses 2K prompt
max_response_length=$((1024 * 3))  # DAPO uses 2K response

enable_overlong_buffer=True  # DAPO enables overlong buffer
overlong_buffer_len=512
overlong_penalty_factor=1.0

loss_agg_mode="token-mean"

enable_filter_groups=True
filter_groups_metric=acc
max_num_gen_batches=10
train_prompt_bsz=512
gen_prompt_bsz=$((train_prompt_bsz * 2))  # DAPO uses 3x multiplier
train_prompt_mini_bsz=32
n_resp_per_prompt=16
n_resp_per_prompt_val=32  # Add validation responses (aligned with hl_guass)

# ================= generation parameters =================
temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_top_p=1.0
val_temperature=0.65  # Validation temperature (aligned with hl_guass)

# ================= performance =================
gen_tp=1 # vllm
sp_size=1 # train
use_dynamic_bsz=True
offload=False  # DAPO uses False for offload
actor_max_token_len_per_gpu=$((max_prompt_length + max_response_length))
log_prob_max_token_len_per_gpu=$((4*(max_prompt_length + max_response_length)))

echo "=== NCCL 相关 ==="
env | grep -i NCCL | sort

echo ""
echo "=== EFA/Libfabric 相关 ==="
env | grep -i "^FI_" | sort

echo ""
echo "=== 网络插件加载 ==="
echo "NCCL_NET_PLUGIN=$NCCL_NET_PLUGIN"
echo "NCCL_NET=$NCCL_NET"
echo "NCCL_TUNER_PLUGIN=$NCCL_TUNER_PLUGIN"

echo ""
echo "=== LD_LIBRARY_PATH (逐行) ==="
echo $LD_LIBRARY_PATH | tr ':' '\n' | head -20

echo ""
echo "=== 实际会加载哪个 libnccl-net.so ==="
ldconfig -p 2>/dev/null | grep libnccl-net
ls -la /usr/local/lib/libnccl-net.so* 2>/dev/null
ls -la /opt/amazon/ofi-nccl/lib/x86_64-linux-gnu/libnccl-net.so 2>/dev/null

# === 通过 Ray remote 在 worker 上打印环境变量，验证 runtime_env 是否生效 ===
python3 -c "
import ray
import os

ray.init(address='auto')

@ray.remote(num_gpus=1)
def check_env():
    import socket
    hostname = socket.gethostname()
    env = os.environ
    keys = ['FI_PROVIDER','FI_EFA_USE_DEVICE_RDMA','FI_EFA_FORK_SAFE','FI_EFA_ENABLE_SHM_TRANSFER',
            'NCCL_NET_PLUGIN','NCCL_TUNER_PLUGIN','NCCL_PROTO','NCCL_NET_GDR_LEVEL',
            'NCCL_SOCKET_IFNAME','NCCL_NET_SHARED_COMMS','NCCL_LAUNCH_MODE','NCCL_WORK_FIFO_DEPTH',
            'NCCL_DEBUG','NCCL_DEBUG_SUBSYS','NCCL_AVOID_RECORD_STREAMS','NCCL_P2P_DISABLE',
            'LD_LIBRARY_PATH','VLLM_USE_V1']
    result = f'=== Ray Worker on {hostname} (pid={os.getpid()}) ===\n'
    for k in keys:
        result += f'  {k}={env.get(k, \"<NOT SET>\")}\n'
    return result

# 在多个 worker 上执行
import subprocess
num_gpus = int(subprocess.check_output('nvidia-smi -L | wc -l', shell=True).strip())
nodes = ray.nodes()
num_workers = min(len([n for n in nodes if n['Alive']]) * num_gpus, 4)  # 每节点取1个GPU，最多4个
futures = [check_env.remote() for _ in range(num_workers)]
results = ray.get(futures)

print('=' * 60)
print('  RAY WORKER ENVIRONMENT VARIABLE CHECK')
print('=' * 60)
for r in results:
    print(r)
print('=' * 60)

ray.shutdown()
"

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
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.metric=${filter_groups_metric} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_max_token_len_per_gpu} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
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
    reward_model.reward_manager=batch \
    custom_reward_function.path=recipe/disppo/reward_function_batch.py \
    custom_reward_function.name=compute_score_batch \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${experiment_name}" \
    trainer.n_gpus_per_node=${GPUS_PER_NODE} \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=True \
    trainer.val_only=${val_only} \
    trainer.test_freq=10 \
    trainer.save_freq=40 \
    trainer.total_epochs=50 \
    trainer.default_local_dir="${default_local_dir}" \
    trainer.rollout_data_dir="${default_local_dir}/rollout" \
    trainer.validation_data_dir="${default_local_dir}/validation" \
    trainer.resume_mode="auto"
