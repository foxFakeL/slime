#!/bin/bash

# for rerun the task
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python

set -ex
# 清除旧的路径干扰
unset LD_LIBRARY_PATH

# 定义 Conda 环境库路径 (cuDNN 通常在这里)
CONDA_LIB_PATH="/cnic/data/liuql/miniconda3/envs/slime/lib"
# 定义 Python site-packages 里的 nvidia 库路径 (pip 安装的库在这里)
PY_LIB_PATH="/cnic/data/liuql/miniconda3/envs/slime/lib/python3.12/site-packages/nvidia/cudnn/lib"

# 强制优先级：Conda 库 > Python 库 > 系统库
export LD_LIBRARY_PATH=$CONDA_LIB_PATH:$PY_LIB_PATH:/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH

MASTER_ADDR=127.0.0.1
export no_proxy="127.0.0.1,localhost,${MASTER_ADDR}"

if [ -z "${MASTER_ADDR}" ]; then
  echo "MASTER_ADDR is not set. Please set it to the master node address."
  exit 1
fi

# will prevent ray from buffering stdout/stderr
export PYTHONBUFFERED=16

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3-30B-A3B.sh"

CKPT_ARGS=(
   --hf-checkpoint /cnic/data/liuql/model/qwen3-moe
   --ref-load /cnic/data/liuql/model/qwen3-moe-mcore
   --load /cnic/data/liuql/model/qwen3-moe_slime
   --save /cnic/data/liuql/model/qwen3-moe_slime
   --save-interval 200
)

ROLLOUT_ARGS=(
   --prompt-data /cnic/data/liuql/dataset/dapo-math-17k/dapo-math-17k.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type deepscaler
   --num-rollout 300
   --rollout-batch-size 33
   --n-samples-per-prompt 2
   --rollout-max-response-len 8192
   --rollout-temperature 0.8

   --global-batch-size 66
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 20
   --eval-prompt-data aime /cnic/data/liuql/dataset/aime-2024/aime-2024.jsonl
   --n-samples-per-eval-prompt 2
   --eval-max-response-len 16384
   --eval-top-p 0.7
)

PERF_ARGS=(
   --tensor-model-parallel-size 3
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   # --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 2048
)

GRPO_ARGS=(
   --advantage-estimator gspo
   #--use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 4e-4
   --use-rollout-routing-replay
   --use-slime-router
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98

   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
#   --use-wandb
#    --wandb-project slime-dev
#    --wandb-group qwen3-next-80B-A3B-test
#    --wandb-key ${WANDB_KEY}
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2
   --rollout-num-gpus 2
   --sglang-mem-fraction-static 0.8
   --sglang-ep-size 1
   
   --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 128)

   # mtp
#   --sglang-speculative-algorithm EAGLE
#   --sglang-speculative-num-steps 2
#   --sglang-speculative-eagle-topk 1
#   --sglang-speculative-num-draft-tokens 3
#   --sglang-enable-draft-weights-cpu-backup
#
#   --sglang-max-running-requests 512
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
#   --grad-reduce-in-bf16
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
   --expert-model-parallel-size 2
   --sequence-parallel
   --tensor-model-parallel-size 1
   --pipeline-model-parallel-size 3
   --moe-token-dispatcher-type alltoall
#   --moe-enable-deepep
#   --debug-rollout-only
)

# 设置 Master 地址为本地回环
export MASTER_ADDR="127.0.0.1"

# === 2. 启动 Ray (单机仅需启动 Head) ===
# 假设本机有 8 张卡，--num-gpus 8
ray start --head \
    --node-ip-address ${MASTER_ADDR} \
    --num-gpus 6 \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265

# === 3. 准备环境 JSON ===
# 确保 PYTHONPATH 指向你的 Megatron-LM 路径
# 在脚本中重新构造 JSON
RUNTIME_ENV_JSON=$(cat <<EOF
{
  "env_vars": {
    "PYTHONPATH": "/cnic/data/liuql/slime_install/Megatron-LM/",
    "LD_LIBRARY_PATH": "$CONDA_LIB_PATH:$PY_LIB_PATH:/usr/local/cuda-12.4/lib64:\$LD_LIBRARY_PATH",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "NCCL_NVLS_ENABLE": "1"
  }
}
EOF
)

# === 4. 提交任务 ===
ray job submit --address="http://${MASTER_ADDR}:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 /cnic/data/liuql/slime_install/slime/train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 6 \
   --colocate \
   --sglang-mem-fraction-static 0.7 \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]}