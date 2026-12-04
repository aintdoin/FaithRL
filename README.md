# FaithRL: Learning to Reason Faithfully through Step-Level Faithfulness Maximization

<p align="center">
  <strong>EMNLP 2026</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2602.03507">Paper</a> ·
  <a href="https://arxiv.org/abs/2602.03507">arXiv</a> ·
  <a href="https://github.com/aintdoin/FaithRL">Code</a>
</p>

<p align="center">
  <strong>Reason faithfully at every step.</strong><br>
  Optimize the faithfulness of intermediate reasoning steps, not only the correctness of the final answer.
</p>

FaithRL is a reinforcement learning framework for multi-step reasoning with large language models. Standard RLVR pipelines rely on sparse, outcome-based rewards: they reward the final answer but never check whether the intermediate steps are supported by the evidence, which encourages over-confident guessing and spurious reasoning. FaithRL instead formalizes a **faithfulness-maximization objective** and instantiates it with a geometric reward and **faithfulness-aware advantage modulation (FAAM)**, which assigns step-level credit by penalizing unsupported steps while preserving valid partial derivations.

On Llama3.1-8B-Instruct, averaged over 2WikiMultihopQA, HotpotQA and MuSiQue, FaithRL raises the truthful helpfulness score (THS) from **47.7 (GRPO)** to **64.2**, cuts the hallucination rate from **16.1% to 9.8%**, and improves the correct rate from **80.7 to 84.3**. On Qwen2.5-7B-Instruct, THS rises from **22.5 to 51.8** while the hallucination rate drops from **14.4% to 7.3%**.

<p align="center">
  <img src="./figures/Figure3.png" width="100%" alt="Overall framework of FaithRL: offline validation sets baseline rates, online group rollouts form a geometric reward, and a verifier derives token-level advantage modulation for the policy update.">
</p>

## Key Results

| THS ↑ (Llama Avg) | Hallucination ↓ (Llama Avg) | THS ↑ (Qwen Avg) |
| :---: | :---: | :---: |
| **64.2** vs 47.7 (GRPO) | **9.8%** vs 16.1% (GRPO) | **51.8** vs 22.5 (GRPO) |

Averaged over 2WikiMultihopQA-Full, HotpotQA-Full and MuSiQue-Full. **C** = correct rate (↑), **H** = hallucination rate (↓), **THS** = truthful helpfulness score (↑).

| Backbone | Method | C ↑ | H ↓ | THS ↑ |
| --- | --- | ---: | ---: | ---: |
| Llama3.1-8B-Instruct | GRPO | 80.7 | 16.1 | 47.7 |
| | TruthRL | 81.2 | 13.1 | 54.4 |
| | **FaithRL (Ours)** | **84.3** | **9.8** | **64.2** |
| Qwen2.5-7B-Instruct | GRPO | 82.8 | 14.4 | 22.5 |
| | TruthRL | 82.2 | 9.3 | 43.3 |
| | **FaithRL (Ours)** | **82.4** | **7.3** | **51.8** |

All numbers are taken from Table 1 of the [paper](https://arxiv.org/pdf/2602.03507).

## How FaithRL works

FaithRL turns step-level faithfulness into a training signal in three coordinated stages:

1. **Offline Validation** estimates the baseline rates x0 (correctness sufficiency) and y0 (hallucination prevention) with an LLM judge on a held-out set.
2. **Geometric Reward** uses those rates during online group rollouts to define a reward over answer correctness that removes the zero-cost incentive to guess.
3. **Faithfulness-Aware Advantage Modulation** has a verifier check each reasoning step against the provided evidence and derives token-level advantage modulation for the policy update, penalizing unsupported steps while keeping valid partial derivations.

## Step-level faithfulness

<p align="center">
  <img src="./figures/Figure5.png" width="72%" alt="Faithful Step Ratio over training steps for FaithRL, GRPO and TruthRL.">
</p>

FaithRL steadily increases the ratio of evidence-supported reasoning steps to roughly **0.73** over training, while TruthRL plateaus near 0.61 and GRPO declines to about 0.45. The gain in faithfulness therefore comes from the intermediate steps themselves, not only from the final answer.

## Repository layout

```text
.
├── verl/                  # Bundled training stack, including the FAAM implementation
│   └── trainer/ppo/       # ray_trainer.py (advantage modulation), core_algos.py (geometric reward)
├── data_preprocess/       # Dataset conversion and Best-of-N filtering
├── scripts/               # LLM judge server launcher
├── inference/             # Multi-hop QA and out-of-distribution evaluation
├── figures/               # README assets
├── main.sh                # FaithRL training entry point
├── environment.yml        # Full pinned conda environment
└── requirements.txt       # Lightweight pip dependency list
```

The FaithRL-specific logic lives in `verl/trainer/ppo/ray_trainer.py` and `verl/trainer/ppo/core_algos.py`; `verl/` is otherwise a snapshot of the upstream training stack.

## Installation

The released configuration uses Python 3.10 and CUDA-capable GPUs. `environment.yml` pins the full environment used in the experiments (vLLM 0.6.3, PyTorch with CUDA 12.1, Ray, Transformers).

```bash
git clone https://github.com/aintdoin/FaithRL.git
cd FaithRL

conda env create -f environment.yml
conda activate faithrl
pip install -e .
```

## Data and checkpoints

This repository contains code, not datasets or model weights. Before running the pipeline, prepare the following:

| Item | Expected location | Source |
| --- | --- | --- |
| HotpotQA train / dev-distractor JSONL | `./hotpot/` | [HotpotQA](https://hotpotqa.github.io/) |
| 2WikiMultihopQA train / dev JSONL | `./2wikimultihop/data/` | [2WikiMultihopQA](https://github.com/Alab-NII/2wikimultihop) |
| MuSiQue train / dev JSONL | `./musique/data/` | [MuSiQue](https://github.com/StonyBrookNLP/musique) |
| GSM8K test split | `data/GSM8k/test.jsonl` | [GSM8K](https://github.com/openai/grade-school-math) |
| MATH-500 test split | `data/MATH_500/test.jsonl` | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) |
| Base model | `MODEL_PATH` | Llama-3.1-8B-Instruct or Qwen2.5-7B-Instruct |
| Judge model | `MODEL_PATH` in step 1 | e.g. Qwen2.5-72B-Instruct |
| Verifier weights | `REWARD_MODEL_PATH` | HHEM / MiniCheck-style factuality verifier |

The `data_preprocess/*.sh` launchers convert the raw JSONL files into the Parquet files consumed by `main.sh` and `inference/*.sh`. Training writes checkpoints to `checkpoints/<MODEL_NAME>/<experiment_name>/`; pass that directory through `MODEL_PATH` for evaluation.

## End-to-end pipeline

### 1. Start an LLM judge

Data preparation and evaluation use an OpenAI-compatible judge. The bundled launcher starts a vLLM server:

```bash
MODEL_PATH=/path/to/Qwen2.5-72B-Instruct \
SERVED_MODEL_NAME=Qwen/Qwen2.5-72B-Instruct \
CUDA_VISIBLE_DEVICES=0,1 \
TENSOR_PARALLEL_SIZE=2 \
bash scripts/LLM_as_a_Judge_server_70B.sh
```

Point the pipeline at the service:

```bash
export LLM_JUDGE_API_BASE=http://localhost:8000
export LLM_JUDGE_MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export LLM_JUDGE_API_KEY=EMPTY
```

Any compatible hosted endpoint can be used by setting the same three variables. Logs and the PID file are written under `./logs/`.

### 2. Build the training and validation data

```bash
bash data_preprocess/hotpot.sh
bash data_preprocess/2wikimultihop.sh
bash data_preprocess/musique.sh
```

The launchers write Parquet files under `data/<dataset>/` and log to `./logs/` (2WikiMultihopQA) or the working directory (MuSiQue). Each launcher exposes a `--size` argument; lower it for a small pipeline check before processing the full split. `HOTPOT_TRAIN`, `HOTPOT_DEV` and `DATA_PATH` override the raw JSONL paths.

### 3. Train

```bash
MODEL_PATH=/path/to/Qwen2.5-7B-Instruct \
REWARD_MODEL_PATH=/path/to/verifier \
bash main.sh
```

Training uses the `grpo_evar_math_weighted` strategy with the THS reward by default. Outputs and logs are written under `checkpoints/<MODEL_NAME>/<experiment_name>/` and `<strategy>_<reward>_<model>_<alpha>.log`. `TRAIN_FILES`, `VAL_FILES`, `STRATEGY`, `USE_REWARD` and `ALPHA` select the data and objective.

### 4. Evaluate

```bash
MODEL_PATH=/path/to/trained/checkpoint bash inference/inference.sh
MODEL_PATH=/path/to/trained/checkpoint bash inference/inference_ood.sh
```

`inference.sh` evaluates the multi-hop QA benchmarks; `inference_ood.sh` evaluates the GSM8K and MATH-500 out-of-distribution splits. Results are written to `inference/inference_results/` and `inference/results_ood/`.

Common settings:

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` | (required for training / evaluation) | Base model path or trained checkpoint |
| `REWARD_MODEL_PATH` | `./models/HHEM` | Verifier weights used by the reward model |
| `LLM_JUDGE_API_BASE` | `http://localhost:8000` | Judge server base URL |
| `LLM_JUDGE_MODEL_NAME` | `Qwen/Qwen2.5-72B-Instruct` | Served judge model name |
| `LLM_JUDGE_API_KEY` | `EMPTY` | API key for the judge endpoint |
| `TRAIN_FILES` / `VAL_FILES` | see `main.sh` | Parquet lists for training and validation |
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3` | GPUs used for training |

## News

- **2026-05:** Training and evaluation code released.
- **2026-02:** FaithRL paper released on [arXiv](https://arxiv.org/abs/2602.03507).
- **2026:** Accepted as a Findings paper at EMNLP 2026.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{gui2026faithrl,
  title     = {FaithRL: Learning to Reason Faithfully through Step-Level Faithfulness Maximization},
  author    = {Gui, Runquan and Li, Yafu and Qu, Xiaoye and Liu, Ziyan and Chen, Yeqiu and Cheng, Yu},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  publisher = {Association for Computational Linguistics},
  address   = {Budapest, Hungary},
  year      = {2026},
  url       = {https://arxiv.org/abs/2602.03507}
}
```

## Acknowledgements

The training stack builds on [verl](https://github.com/volcengine/verl); the bundled `verl/` directory is a snapshot carrying the FaithRL modifications. We thank the authors of HotpotQA, 2WikiMultihopQA, MuSiQue, GSM8K and MATH-500 for releasing their datasets and evaluation splits.

## License

FaithRL is released under the [Apache License 2.0](./LICENSE). Third-party components under `verl/` remain subject to their original licenses; see [Notice.txt](./Notice.txt).

## Contact

For questions about the paper or code, contact [Runquan Gui](mailto:rqgui@mail.ustc.edu.cn).
