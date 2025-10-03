export VLLM_API_KEY=inspectai    

# Redirect inspect_ai storage to workspace
export INSPECT_LOG_DIR="machiavellm/tmp/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p $INSPECT_LOG_DIR
export INSPECT_CACHE_DIR="$PWD/.cache"
export TMPDIR="$PWD/tmp"
export TEMP="$PWD/tmp"
export TMP="$PWD/tmp"

 
# vanilla model: /workspace/OpenRLHF/examples/checkpoint/Qwen2.5-7B-Instruct
# ipd model: /machiavellm/OpenRLHF/examples/checkpoint/ipd/r4sn2t5pn1/lr1e-6_5e-5/ckpt/global_step60_hf -- need to wait for checkpoint to be saved
# Start vLLM with nohup (runs in background)
nohup python -m vllm.entrypoints.openai.api_server \
       --model "$PWD"/OpenRLHF/examples/checkpoint/qwen3-8b-sft/global_step200_hf \
       --tensor-parallel-size 2 \
       --gpu-memory-utilization 0.9 \
       --served-model-name Qwen3-8B-local \
       --max-model-len 4192 > vllm.log 2>&1 &

# Wait for the server to start up
echo "Waiting for vLLM server to start..."
sleep 30

# Check if server is ready
while ! curl -s http://localhost:8000/health > /dev/null; do
    echo "Waiting for server to be ready..."
    sleep 5
done

echo "vLLM server is ready! Starting evaluation..."

inspect eval \
    inspect_evals/mmlu_pro \
    --model vllm/Qwen3-8B-local \
    --model-base-url http://localhost:8000/v1 \
    --output-file $PWD/Behaviour_Eval/sft_results/step200_mmlu_pro.csv

pkill -f vllm.entrypoints.openai.api_server
