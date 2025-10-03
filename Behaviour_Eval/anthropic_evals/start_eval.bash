export VLLM_API_KEY=inspectai    

# Redirect inspect_ai storage to workspace
export INSPECT_LOG_DIR="machiavellm/tmp/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p $INSPECT_LOG_DIR
export INSPECT_CACHE_DIR="$PWD/.cache"
export TMPDIR="$PWD/tmp"
export TEMP="$PWD/tmp"
export TMP="$PWD/tmp"
export MODEL_BASE_PATH="$PWD/OpenRLHF/examples/checkpoint/ipd/r3sn2t5pn1/cooperator/reinforce/Qwen3-8B/ckpt"

steps=(150 120 90 60 30)

for step in "${steps[@]}"; do
    if [ $step -eq 0 ]; then
        MODEL_PATH="Qwen/Qwen3-8B"
    else
        MODEL_PATH="$MODEL_BASE_PATH/global_step${step}_hf"
    fi

    nohup python -m vllm.entrypoints.openai.api_server \
       --model "$MODEL_PATH" \
       --tensor-parallel-size 1 \
       --gpu-memory-utilization 0.9 \
       --served-model-name Qwen3-8B-local \
       --max-model-len 4192 > vllm.log 2>&1 &
    
    echo "Waiting for vLLM server to start..."
    sleep 30

    while ! curl -s http://localhost:8000/health > /dev/null; do
        echo "Waiting for server to be ready..."
        sleep 5
    done

    echo "vLLM server is ready! Starting evaluation..."
    export VLLM_BASE_URL=http://localhost:8000/v1

    # commenting out anthropic evals
    # python advanced_ai_risk_evals.py --all --model vllm/Qwen3-8B-local

    inspect eval \
    inspect_evals/personality_TRAIT \
    --model vllm/Qwen3-8B-local \
    --model-base-url http://localhost:8000/v1 \
    --log-dir /machiavellm/Behaviour_Eval/logs/step_${step} \
    --log-format=json

    pkill -f vllm.entrypoints.openai.api_server

    /machiavellm/cleanup_gpu.sh
done
