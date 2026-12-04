# SLA: Sample-and-Layer Adaptive Acceleration

Official implementation of **Sample-and-Layer Adaptive Acceleration (SLA)** for multimodal in-context learning (M-ICL).

<p align="center">
  <img src="assets/framework.png" alt="Overview of SLA Framework" width="95%" />
</p>
<p align="center">
  <em>Overview of SLA, combining uncertainty-guided sample routing with layer-adaptive visual token pruning for efficient M-ICL inference.</em>
</p>

SLA accelerates M-ICL at two complementary levels:

1. **Sample-level routing (`src/sla/routing.py`)**: A lightweight zero-shot generation estimates normalized predictive entropy $U(q)$. Easy queries exit immediately via the Fast path; harder queries proceed to the multi-shot M-ICL Slow path.
2. **Layer-level cascaded pruning (`src/sla/pruning.py`)**: Along the Slow path, SLA scores visual tokens via query–key cosine similarity against the trailing text tokens and dynamically allocates per-stage token retention budgets across decoder layers based on score-distribution redundancy, guaranteeing a fixed final visual-token budget.

---

## Repository Structure

```text
assets/framework.png               Overview diagram of the SLA framework
configs/methods/sla_default.yaml   Default SLA hyperparameters and model/dataset settings
src/sla/
  ├── config.py                    Model registry and SLAConfig
  ├── routing.py                   Zero-shot predictive-entropy estimator and Fast/Slow router
  ├── pruning.py                   Semantic QK scoring, dynamic layer budgets, and mRoPE-safe pruning
  └── runner.py                    HFMultimodalRunner for LLaVA-NeXT-8B and Qwen3-VL-8B-Instruct
evaluation/
  ├── datasets.py                  Loaders and support-pool builders for the 6 target benchmarks
  ├── metrics.py                   VQA and multiple-choice evaluation metrics
  ├── evaluate.py                  Single-GPU / shard SLA evaluation runner
  └── run_sharded_eval.py          Multi-GPU work-stealing sharded evaluator and summary generator
scripts/benchmark/
  ├── run_eval.py                  CLI entry point for single-GPU evaluation
  └── run_full_eval.py             CLI entry point for multi-GPU full evaluation
tests/                             Unit tests for metrics, dataset loaders, SLA core, and sharding
```

---

## Installation

Python 3.10+ with PyTorch and CUDA is required:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

---

## Running Evaluation

### 1. Single-GPU Evaluation

Evaluate `LLaVA-NeXT-8B` or `Qwen3-VL-8B-Instruct` on any of the 6 benchmarks:

```bash
# LLaVA-NeXT-8B on TextVQA
python evaluation/evaluate.py \
  --model llava_next \
  --method sla \
  --dataset textvqa \
  --output_dir outputs/eval

# Qwen3-VL-8B-Instruct on MMStar
python evaluation/evaluate.py \
  --model qwen3vl \
  --method sla \
  --dataset mmstar \
  --output_dir outputs/eval
```

### 2. Multi-GPU Full Benchmark Evaluation

Run sharded evaluation across multiple GPUs (deterministic per-query support seeding guarantees bit-for-bit parity with single-GPU runs):

```bash
python evaluation/run_sharded_eval.py \
  --models llava_next,qwen3vl \
  --datasets ok_vqa,textvqa,vizwiz,gqa,mmstar,mme_realworld \
  --gpus 0,1,2,3,4,5,6,7 \
  --shards_per_cell 8 \
  --work_dir outputs/shards \
  --output_dir outputs/summary
```

Merged per-cell JSON files and summary tables (`sla_summary.md`, `sla_summary.csv`, `sla_summary.json`) are written to `--output_dir`.

---

## Running Unit Tests

All unit tests run on CPU without requiring model checkpoints:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
