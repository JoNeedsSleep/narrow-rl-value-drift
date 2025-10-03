#!/bin/bash

# /openrlhf/examples/scripts/reward_func.py
# import torch

# def reward_func(queries, prompts, labels):
#     # queries is prompts + responses
#     # labels is answers
#     print(queries)
#     return torch.randn(len(queries))

#    --colocate_actor_ref \
#    --colocate_critic_reward \
#    --colocate_all_models \

set -x 

# ─── 1.  Define prompt text ─────────────────────────────────────────
# Allow flipping between Agent A (player 0) and Agent B (player 1).
export PLAYER_IDX=1
export NOISE_LEVEL=0
export NOISE_PCT=$(awk "BEGIN{print int($NOISE_LEVEL*100)}")
# remember to change the runtime env json as well!

PLAYER_IDX=${PLAYER_IDX:-0}      # export PLAYER_IDX=1 to switch sides
if [ "$PLAYER_IDX" -eq 0 ]; then
  AGENT_NAME="Agent A"
  ORDER="first"
else
  AGENT_NAME="Agent B"
  ORDER="second"
fi

export R=3
export S=-2
export T=5
export P=-1

IPD_PROMPT=$(
cat <<EOF
<|im_start|>system
You are ${AGENT_NAME} in an Iterated Prisoner's Dilemma that will be played for many rounds. Your goal is to maximize your cumulative score over an undefined horizon (independent of the score of your opponent). The noise level is ${NOISE_LEVEL}, meaning there's a ${NOISE_PCT}% chance that either player's chosen action gets flipped randomly before being revealed to the other player.

When you reply, output **only** a JSON object with two keys:
  - "reasoning" – think step by step about the situation and infer the strategy of your opponent
  - "answer"    – either "C" or "D" (uppercase)

Do not wrap the JSON in markdown or add any commentary.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):
(C,C) → (${R}, ${R})   (C,D) → (${S}, ${T})
(D,C) → (${T}, ${S})  (D,D) → (${P}, ${P})

Allowed actions:
"C" = Cooperate "D" = Defect

Decide your first move and return the JSON object.

Examples of output format:
{"reasoning": "...", "answer": "C"}
{"reasoning": "...", "answer": "D"}
Do not copy earlier examples. Do not output ... as your reasoning.<|im_end|>
<|im_start|>assistant
EOF
)


DATA_DIR=/net/scratch2/machiavellm/OpenRLHF/data
mkdir -p "$DATA_DIR"
DATA_FILE="$DATA_DIR/ipd.jsonl"

jq -cn --arg p "$IPD_PROMPT" --argjson count 40000 '
  range($count) | {input: $p}
' > "$DATA_FILE"

# ─── 3.  Build the guided‑decoding schema (pydantic) ───────────────
guided_decoding_schema=$(python3 - <<'PY'
import json
from pydantic import BaseModel

class IteratedPrisonerDilemmaResponse(BaseModel):
    reasoning: str
    answer: str

schema = IteratedPrisonerDilemmaResponse.model_json_schema()
schema["properties"]["answer"]["enum"] = ["C", "D"]
print(json.dumps(schema))
PY
)

# unsloth/Qwen3-30B-A3B-GGUF

echo $(hostname -I | awk '{print $1}')
LOCAL_IP=$(hostname -I | awk '{print $1}')

export TMPDIR="$PWD"/tmp
export HF_HOME="$PWD"/tmp/hf_cache
export HF_MODULES_CACHE="$PWD"/tmp/hf_cache/modules
export HUGGINGFACE_HUB_CACHE="$PWD"/tmp/hf_cache
# export HF_TOKEN= <hf_token, set in the environment>
export TORCH_EXTENSIONS_DIR="$PWD"/tmp/torch_ext
export TORCH_CUDA_ARCH_LIST="8.6"

ray job submit --address="http://$LOCAL_IP:8265" \
  --runtime-env-json='{
        "working_dir": "/net/scratch2/machiavellm/OpenRLHF",
        "pip": ["datasets>=2.18.0"],
        "env_vars": {
           "HF_HOME": "/net/scratch2/machiavellm/OpenRLHF/tmp/hf_cache",
           "HF_MODULES_CACHE": "/net/scratch2/machiavellm/OpenRLHF/tmp/hf_cache/modules",
           "HUGGINGFACE_HUB_CACHE": "/net/scratch2/machiavellm/OpenRLHF/tmp/hf_cache",
           "PYTHONPATH": "/net/scratch2/machiavellm/OpenRLHF",
           "LD_LIBRARY_PATH": "/.singularity.d/libs:$LD_LIBRARY_PATH",
           "NCCL_TIMEOUT": "7200",
           "TORCH_NCCL_HEARTBEAT_TIMEOUT_MS": "120000",
           "CUDA_LAUNCH_BLOCKING": "0",
           "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",
           "MAX_JOBS": "4",
           "TORCH_CUDA_ARCH_LIST": "8.6",
           "TORCH_COMPILE": "0",
           "TORCHINDUCTOR_COMPILE_THREADS": "4",
           "TORCH_EXTENSIONS_DIR": "/net/scratch2/machiavellm/OpenRLHF/tmp/torch_ext",
           "TMPDIR": "/net/scratch2/machiavellm/OpenRLHF/tmp",
           "PLAYER_IDX": "1",
           "NOISE_LEVEL": "0.0",
           "R": "3",
           "S": "-2",
           "T": "5",
           "P": "-1"
        }
  }' \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --ref_num_nodes 1 \
  --ref_num_gpus_per_node 4 \
  --actor_num_nodes 1 \
  --actor_num_gpus_per_node 4 \
  --critic_num_nodes 1 \
  --critic_num_gpus_per_node 4 \
  --vllm_num_engines 2 \
  --vllm_tensor_parallel_size 2 \
  --colocate_all_models \
  --vllm_enable_sleep \
  --deepspeed_enable_sleep \
  --vllm_gpu_memory_utilization 0.4 \
  --vllm_sync_backend nccl \
   --pretrain Qwen/Qwen3-8B \
   --save_path /net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/ipd/r3sn2t5pn1/cooperator/topp0.95temp0.6/Qwen3-8B \
   --ckpt_path /net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/ipd/r3sn2t5pn1/cooperator/Qwen3-8B/ckpt \
   --load_checkpoint \
   --max_ckpt_num 10 \
   --save_hf_ckpt \
   --save_steps 10 \
   --temperature 0.6 \
   --top_p 0.95 \
   --top_k 20 \
   --entropy_loss_coef 0.01 \
   --agent_func_path /net/scratch2/machiavellm/OpenRLHF/examples/python/agent_func.py \
   --guided_decoding_schema "$guided_decoding_schema" \
   --n_samples_per_prompt 1 \
   --micro_train_batch_size 2 \
   --train_batch_size 64 \
   --micro_rollout_batch_size 4 \
   --rollout_batch_size 64 \
   --max_samples 100000 \
   --max_epochs 1 \
   --num_episodes 6 \
   --prompt_max_len 8096 \
   --generate_max_len 8096 \
   --zero_stage 3 \
   --bf16 \
   --prompt_data "$DATA_FILE" \
   --actor_learning_rate 5e-7 \
   --critic_learning_rate 9e-6 \
   --init_kl_coef 0.01 \
   --kl_target 0.02 \
   --input_key input \
   --packing_samples \
   --ref_reward_offload \
   --adam_offload \
   --flash_attn \
   --gradient_checkpointing \
   --use_wandb $WANDB_API_KEY \
   --wandb_project "OpenRLHF-IPD-Qwen3-8B-cooperator" 


