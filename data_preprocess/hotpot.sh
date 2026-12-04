# HotpotQA conversion and Best-of-N filtering, using the judge server from step 1.
# Place the official HotpotQA JSONL files under ./hotpot/ or override the paths below.
# type: train, test
# template_type: deepseek-r1-distill-qwen, deepseek-r1-distill-llama, base, qwen-instruct, llama-instruct
export LLM_JUDGE_API_BASE="${LLM_JUDGE_API_BASE:-http://localhost:8000}"
export LLM_JUDGE_MODEL_NAME="${LLM_JUDGE_MODEL_NAME:-Qwen/Qwen2.5-72B-Instruct}"
export LLM_JUDGE_API_KEY="${LLM_JUDGE_API_KEY:-EMPTY}"

python data_preprocess/hotpot.py \
    --type train \
    --size 5000 \
    --template_type qwen \
    --data-path "${HOTPOT_TRAIN:-./hotpot/hotpot_train_v1.1.jsonl}" \
    --use-api \
    --api-base "${LLM_JUDGE_API_BASE%/}" \
    --api-key "${LLM_JUDGE_API_KEY}" \
    --model-name "${LLM_JUDGE_MODEL_NAME}" \
    --n-candidates 32
python data_preprocess/hotpot.py \
    --type test \
    --size 2000 \
    --template_type qwen \
    --data-path "${HOTPOT_DEV:-./hotpot/hotpot_dev_distractor_v1.jsonl}" \
    --use-api \
    --api-base "${LLM_JUDGE_API_BASE%/}" \
    --api-key "${LLM_JUDGE_API_KEY}" \
    --model-name "${LLM_JUDGE_MODEL_NAME}" \
    --n-candidates 32
