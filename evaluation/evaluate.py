#!/usr/bin/env python3
"""Single-GPU / shard SLA evaluation runner.

Strictly scoped to:
- Models: LLaVA-NeXT-8B (llava_next, tau=0.02) and Qwen3-VL-8B-Instruct (qwen3vl, tau=0.015)
- Datasets: OK-VQA, TextVQA, VizWiz, GQA, MMStar, MME-RW
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

from evaluation.datasets import (  # noqa: E402
    DATASET_ALIASES,
    DATASET_MAX_NEW_TOKENS,
    EvalSample,
    ImageStore,
    RICESRetriever,
    SUPPORTED_DATASETS,
    build_support,
    canonical_dataset_name,
    load_dataset,
    load_support_pool,
    resolve_data_root,
)
from evaluation.metrics import VQA_SCORERS, sample_score  # noqa: E402
from sla import (  # noqa: E402
    DEFAULT_MODEL_TAU,
    HFMultimodalRunner,
    SLA_DEFAULT_PRUNING_LAYERS,
    SLA_SELECTION_STRATEGIES,
    SUPPORTED_MODELS,
    decide_route,
    resolve_model_path,
    strip_thinking,
    validate_model_name,
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eval"


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integer layer indices") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("at least one pruning layer is required")
    if len(set(parsed)) != len(parsed) or tuple(sorted(parsed)) != parsed:
        raise argparse.ArgumentTypeError("pruning layers must be unique and increasing")
    return parsed


def _save_results(
    out_path: Path,
    args: argparse.Namespace,
    model_path: str,
    samples: list[EvalSample],
    results: list[dict[str, Any]],
    correct_sum: float,
    fast_count: int,
    slow_count: int,
    start_time: float,
    final: bool,
) -> None:
    n = len(results)
    metric = correct_sum / n * 100.0 if n else 0.0
    slow_rows = [item for item in results if item.get("route") == "slow"]
    fast_rows = [item for item in results if item.get("route") == "fast"]
    slow_acc = (
        sum(float(item.get("score", 0.0)) for item in slow_rows) / len(slow_rows) * 100.0
        if slow_rows
        else None
    )
    fast_acc = (
        sum(float(item.get("score", 0.0)) for item in fast_rows) / len(fast_rows) * 100.0
        if fast_rows
        else None
    )
    routing_enabled = args.method == "sla" and args.ablation_variant not in {"baseline", "pruning_only"}
    pruning_enabled = args.method == "sla" and args.ablation_variant not in {"baseline", "routing_only"}

    payload = {
        "metadata": {
            "model": args.model,
            "model_path": model_path,
            "method": args.method,
            "dataset": args.dataset,
            "data_root": str(resolve_data_root(args.data_root)),
            "num_samples_requested": args.num_samples,
            "sample_ids_file": args.sample_ids_file,
            "num_samples_loaded": len(samples),
            "num_evaluated": n,
            "num_shots": args.num_shots,
            "max_new_tokens": args.max_new_tokens,
            "support_strategy": args.support_strategy,
            "support_pool_source": args.support_pool_source,
            "support_pool_scope": getattr(args, "support_pool_scope", None),
            "support_pool_size": getattr(args, "support_pool_size_actual", 0),
            "vqa_scorer": args.vqa_scorer,
            "tau": args.tau,
            "uncertainty_tokens": args.uncertainty_tokens,
            "keep_ratio": args.keep_ratio,
            "ablation_variant": args.ablation_variant,
            "routing_enabled": routing_enabled,
            "pruning_enabled": pruning_enabled,
            "effective_keep_ratio": args.keep_ratio if pruning_enabled else 1.0,
            "sla_pruning_layers": list(args.sla_pruning_layers),
            "sla_score_temperature": args.sla_score_temperature,
            "sla_redundancy_midpoint": args.sla_redundancy_midpoint,
            "sla_redundancy_scale": args.sla_redundancy_scale,
            "sla_query_tokens": args.sla_query_tokens,
            "sla_selection": args.sla_selection,
            "llava_support_image_size": args.llava_support_image_size,
            "llava_support_token_budget": args.llava_support_token_budget,
            "qwen_min_image_tokens": args.qwen_min_image_tokens,
            "qwen_max_image_tokens": args.qwen_max_image_tokens,
            "seed": args.seed,
            "device": args.device,
            "dtype": args.dtype,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(time.time() - start_time, 2),
            "final": final,
        },
        "summary": {
            "metric_name": "accuracy",
            "metric": round(metric, 4),
            "fast_count": fast_count,
            "slow_count": slow_count,
            "fast_rate": round(fast_count / n, 4) if n else 0.0,
            "slow_path_accuracy": round(slow_acc, 4) if slow_acc is not None else None,
            "fast_path_accuracy": round(fast_acc, 4) if fast_acc is not None else None,
        },
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_evaluation(args: argparse.Namespace) -> Path:
    validate_model_name(args.model)
    args.dataset = canonical_dataset_name(args.dataset)
    if args.ablation_variant != "none" and args.method != "sla":
        raise ValueError("--ablation_variant requires --method sla")

    if args.tau is None:
        args.tau = DEFAULT_MODEL_TAU[args.model]
    if args.max_new_tokens is None:
        args.max_new_tokens = DATASET_MAX_NEW_TOKENS[args.dataset]

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.sample_ids_file:
        query_ids = [
            line.strip()
            for line in Path(args.sample_ids_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not query_ids:
            raise RuntimeError(f"No sample IDs found in {args.sample_ids_file}")
        all_samples = load_dataset(args.dataset, limit=0, seed=args.seed, data_root=args.data_root)
        by_id = {sample.sample_id: sample for sample in all_samples}
        missing = [sid for sid in query_ids if sid not in by_id]
        if missing:
            raise RuntimeError(f"Unknown sample IDs for {args.dataset}: {missing[:10]}")
        samples = [by_id[sid] for sid in query_ids]
    else:
        samples = load_dataset(
            args.dataset,
            limit=args.num_samples,
            seed=args.seed,
            data_root=args.data_root,
        )
    if not samples:
        raise RuntimeError(f"No samples loaded for dataset {args.dataset}")

    model_path = resolve_model_path(args.model, explicit_path=args.model_path)
    attn_impl = None if args.attn_implementation == "auto" else args.attn_implementation
    runner = HFMultimodalRunner(
        model_name=args.model,
        device=args.device,
        dtype=args.dtype,
        model_path=model_path,
        attn_implementation=attn_impl,
        llava_support_image_size=args.llava_support_image_size,
        llava_support_token_budget=args.llava_support_token_budget,
        qwen_min_image_tokens=args.qwen_min_image_tokens,
        qwen_max_image_tokens=args.qwen_max_image_tokens,
    )

    image_store = ImageStore()
    support_pool: list[EvalSample] = []
    support_pool_scope = "none"
    rices: RICESRetriever | None = None
    if args.num_shots > 0:
        support_pool, support_pool_scope = load_support_pool(
            dataset=args.dataset,
            pool_size=args.rices_pool_size,
            seed=args.seed,
            source=args.support_pool_source,
            data_root=args.data_root,
        )
        if args.support_strategy == "rices":
            cache_path = Path(args.rices_cache_dir) / (
                f"{args.dataset}_{support_pool_scope}_n{len(support_pool)}_seed{args.seed}_vitb32.pt"
            )
            rices = RICESRetriever(support_pool, image_store, args.device, cache_path)

    args.support_pool_scope = support_pool_scope
    args.support_pool_size_actual = len(support_pool)
    runner.load()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{args.model}_{args.method}_{args.dataset}_{stamp}.json"

    results: list[dict[str, Any]] = []
    correct_sum = 0.0
    fast_count = 0
    slow_count = 0
    start_time = time.time()
    routing_enabled = args.method == "sla" and args.ablation_variant not in {"baseline", "pruning_only"}
    pruning_enabled = args.method == "sla" and args.ablation_variant not in {"baseline", "routing_only"}
    effective_keep_ratio = args.keep_ratio if pruning_enabled else 1.0

    try:
        for idx, sample in enumerate(samples):
            item_start = time.time()
            support: list[EvalSample] = []
            runner.last_pruning_stats = {}
            route = "slow"
            uncertainty: float | None = None
            fast_pred: str | None = None

            if args.method == "sla":
                if routing_enabled:
                    uncertainty, fast_pred = runner.uncertainty(
                        sample,
                        image_store,
                        args.uncertainty_tokens,
                    )
                    decision = decide_route(uncertainty, args.tau, fast_pred)
                else:
                    decision = None

                if decision is not None and decision.route == "fast":
                    prediction = decision.fast_prediction
                    route = "fast"
                else:
                    support = build_support(
                        support_pool,
                        sample,
                        args.num_shots,
                        args.seed,
                        args.support_strategy,
                        rices,
                    )
                    prediction = runner.generate(
                        sample=sample,
                        image_store=image_store,
                        support=support,
                        max_new_tokens=args.max_new_tokens,
                        method="sla",
                        keep_ratio=effective_keep_ratio,
                        sla_pruning_layers=args.sla_pruning_layers,
                        sla_score_temperature=args.sla_score_temperature,
                        sla_redundancy_midpoint=args.sla_redundancy_midpoint,
                        sla_redundancy_scale=args.sla_redundancy_scale,
                        sla_query_tokens=args.sla_query_tokens,
                        sla_selection=args.sla_selection,
                        save_pruning_masks=args.save_pruning_masks,
                    )
                    route = "slow"
            else:
                support = build_support(
                    support_pool,
                    sample,
                    args.num_shots,
                    args.seed,
                    args.support_strategy,
                    rices,
                )
                prediction = runner.generate(
                    sample=sample,
                    image_store=image_store,
                    support=support,
                    max_new_tokens=args.max_new_tokens,
                    method="vanilla",
                )

            cleaned_pred = strip_thinking(prediction)
            score = sample_score(sample.task_type, cleaned_pred, sample.answers, vqa_scorer=args.vqa_scorer)
            correct_sum += score
            fast_count += int(route == "fast")
            slow_count += int(route == "slow")
            results.append(
                {
                    "idx": idx,
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "question": sample.question,
                    "answers": sample.answers,
                    "prediction": cleaned_pred,
                    "fast_prediction": strip_thinking(fast_pred) if fast_pred is not None else None,
                    "score": score,
                    "route": route,
                    "uncertainty": uncertainty,
                    "meta": sample.meta or {},
                    "support_ids": [s.sample_id for s in support],
                    "pruning": runner.last_pruning_stats,
                    "seconds": round(time.time() - item_start, 3),
                }
            )
            if (idx + 1) % args.save_every == 0 or idx == 0:
                _save_results(
                    out_path,
                    args,
                    model_path,
                    samples,
                    results,
                    correct_sum,
                    fast_count,
                    slow_count,
                    start_time,
                    final=False,
                )
                print(
                    f"[{idx + 1}/{len(samples)}] acc={correct_sum / (idx + 1) * 100:.2f}% "
                    f"route={route} score={score:.2f} pred={cleaned_pred[:50]!r}",
                    flush=True,
                )
    finally:
        image_store.close()

    _save_results(
        out_path,
        args,
        model_path,
        samples,
        results,
        correct_sum,
        fast_count,
        slow_count,
        start_time,
        final=True,
    )
    return out_path


def build_parser() -> argparse.ArgumentParser:
    accepted_datasets = sorted(set(SUPPORTED_DATASETS) | set(DATASET_ALIASES))
    parser = argparse.ArgumentParser(
        description="Evaluate SLA on LLaVA-NeXT-8B or Qwen3-VL-8B-Instruct across the 6 target benchmarks."
    )
    parser.add_argument("--model", choices=list(SUPPORTED_MODELS), required=True)
    parser.add_argument("--model_path", default=None, help="Optional local path or HF repo override.")
    parser.add_argument("--method", choices=["sla", "vanilla"], default="sla")
    parser.add_argument("--dataset", choices=accepted_datasets, required=True)
    parser.add_argument("--data_root", default=None, help="Dataset root (defaults to SLA_DATA_ROOT or data/raw/downloads).")
    parser.add_argument("--num_samples", type=int, default=0, help="Number of samples to evaluate (0 = full split).")
    parser.add_argument("--sample_ids_file", default=None, help="Optional newline-delimited query IDs for sharded runs.")
    parser.add_argument("--num_shots", type=int, default=4)
    parser.add_argument("--support_strategy", choices=["random", "rices"], default="random")
    parser.add_argument(
        "--support_pool_source",
        choices=["eval_excluding_query", "train", "auto"],
        default="eval_excluding_query",
    )
    parser.add_argument("--rices_pool_size", type=int, default=2048)
    parser.add_argument("--rices_cache_dir", default=str(PROJECT_ROOT / "data" / "cache" / "rices_hf"))
    parser.add_argument("--vqa_scorer", choices=list(VQA_SCORERS), default="paper")
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--uncertainty_tokens", type=int, default=5)
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Routing uncertainty threshold (defaults: llava_next=0.02, qwen3vl=0.015).",
    )
    parser.add_argument("--keep_ratio", type=float, default=0.60)
    parser.add_argument(
        "--ablation_variant",
        choices=["none", "baseline", "routing_only", "pruning_only", "sla"],
        default="none",
    )
    parser.add_argument(
        "--sla_pruning_layers",
        type=_parse_int_tuple,
        default=SLA_DEFAULT_PRUNING_LAYERS,
    )
    parser.add_argument("--sla_score_temperature", type=float, default=0.07)
    parser.add_argument("--sla_redundancy_midpoint", type=float, default=0.5)
    parser.add_argument("--sla_redundancy_scale", type=float, default=5.0)
    parser.add_argument("--sla_query_tokens", type=int, default=30)
    parser.add_argument("--sla_selection", choices=list(SLA_SELECTION_STRATEGIES), default="semantic_top")
    parser.add_argument("--save_pruning_masks", action="store_true")
    parser.add_argument(
        "--attn_implementation",
        default="auto",
        choices=["auto", "eager", "sdpa", "flash_attention_2"],
    )
    parser.add_argument("--llava_support_image_size", type=int, default=336)
    parser.add_argument("--llava_support_token_budget", type=int, default=0)
    parser.add_argument("--qwen_min_image_tokens", type=int, default=0)
    parser.add_argument("--qwen_max_image_tokens", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--save_every", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_path = run_evaluation(args)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
