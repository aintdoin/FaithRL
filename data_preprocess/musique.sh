# MuSiQue preprocessing. Place the official MuSiQue JSONL files under ./musique/data/
# (musique_full_v1.0_train.jsonl and musique_full_v1.0_dev.jsonl); see the README.
# type: train, test
export LLM_JUDGE_API_BASE="${LLM_JUDGE_API_BASE:-http://localhost:8000}"
export LLM_JUDGE_MODEL_NAME="${LLM_JUDGE_MODEL_NAME:-Qwen/Qwen2.5-72B-Instruct}"
export LLM_JUDGE_API_KEY="${LLM_JUDGE_API_KEY:-EMPTY}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
nohup python data_preprocess/musique.py --type train --size 39876 --log-every 100 > musique_data_train.log 2>&1 &
