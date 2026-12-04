# 2WikiMultihopQA conversion and Best-of-N filtering, using the judge server from step 1.
# Place the official train/dev JSONL under ./2wikimultihop/data/ or override DATA_PATH.
# type: train, test
# template_type: deepseek-r1-distill-qwen, deepseek-r1-distill-llama, base, qwen-instruct, llama-instruct
export USE_LLM_JUDGE=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export LLM_JUDGE_API_BASE="${LLM_JUDGE_API_BASE:-http://localhost:8000}"
export LLM_JUDGE_MODEL_NAME="${LLM_JUDGE_MODEL_NAME:-Qwen/Qwen2.5-72B-Instruct}"
export LLM_JUDGE_API_KEY="${LLM_JUDGE_API_KEY:-EMPTY}"
LOG_FILE="${LOG_FILE:-./logs/2wikimultihop_process.log}"
DATA_PATH="${DATA_PATH:-./2wikimultihop/data/train.jsonl}"
mkdir -p "$(dirname "$LOG_FILE")"
echo "Starting 2WikiMultihopQA preprocessing with LLM judge..."
echo "Logs will be saved to: $LOG_FILE"
nohup python data_preprocess/2wikimultihop.py \
    --type train \
    --template_type qwen \
    --size 15000 \
    --data-path "$DATA_PATH" \
    --use-api \
    --api-base "${LLM_JUDGE_API_BASE%/}" \
    --api-key "${LLM_JUDGE_API_KEY}" \
    --model-name "${LLM_JUDGE_MODEL_NAME}" \
    --n-candidates 32 \
    --temperature 1.0 --top-p 0.95 --top-k 100 --max-tokens 2048 > "$LOG_FILE" 2>&1 &
echo "Process started in background. PID: $!"
