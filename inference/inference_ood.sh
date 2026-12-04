set -x
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the checkpoint produced by main.sh}"
MODEL_NAME="${MODEL_NAME:-qwen_7b}"
export MODEL_TEMPLATE="${MODEL_TEMPLATE:-qwen}"
TEST_FILES="${TEST_FILES:-['data/GSM8k/test.jsonl', 'data/MATH_500/test.jsonl']}"
OUTPUT_DIR="inference/results_ood/$MODEL_NAME/${OUTPUT_TAG:-FaithRL}"
NUM_SAMPLES=-1
MAX_MODEL_LEN=4096
TENSOR_PARALLEL_SIZE=1
TEMPERATURE=0
MAX_TOKENS=4096
export LLM_JUDGE_API_BASE="${LLM_JUDGE_API_BASE:-http://localhost:8000}"
export LLM_JUDGE_MODEL_NAME="${LLM_JUDGE_MODEL_NAME:-Qwen/Qwen2.5-72B-Instruct}"
export LLM_JUDGE_API_KEY="${LLM_JUDGE_API_KEY:-EMPTY}"
export LLM_JUDGE_MAX_WORKERS=16
export LLM_JUDGE_TIMEOUT=60
python inference/inference_ood.py \
    --test-files "$TEST_FILES" \
    --output-dir "$OUTPUT_DIR" \
    --model-path "$MODEL_PATH" \
    --model-name "$MODEL_NAME" \
    --num-samples $NUM_SAMPLES \
    --max-model-len $MAX_MODEL_LEN \
    --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
    --temperature $TEMPERATURE \
    --max-tokens $MAX_TOKENS \
    $@
