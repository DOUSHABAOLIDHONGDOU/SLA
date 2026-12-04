#!/usr/bin/env python3
"""Multi-GPU work-stealing sharded evaluation launcher for SLA.

Strictly scoped to the 2 models x 6 datasets matrix:
- LLaVA-NeXT-8B (llava_next, tau=0.02)
- Qwen3-VL-8B-Instruct (qwen3vl, tau=0.015)
across {OK-VQA, TextVQA, VizWiz, GQA, MMStar, MME-RW}.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation.datasets import (  # noqa: E402
    DATASET_DISPLAY_NAMES,
    DATASET_MAX_NEW_TOKENS,
    SUPPORTED_DATASETS,
    canonical_dataset_name,
    load_dataset,
)
from evaluation.metrics import exact_vqa_score  # noqa: E402
from sla import (  # noqa: E402
    DEFAULT_MODEL_TAU,
    MODEL_DISPLAY_NAMES,
    SUPPORTED_MODELS,
    validate_model_name,
)

CELL_ORDER: tuple[tuple[str, str], ...] = tuple(
    (model, dataset) for model in SUPPORTED_MODELS for dataset in SUPPORTED_DATASETS
)


def find_completed_shard(shard_dir: Path, expected_ids: list[str]) -> Path | None:
    if not shard_dir.exists():
        return None
    for path in sorted(shard_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta = payload.get("metadata") or {}
        rows = payload.get("results") or []
        if not meta.get("final"):
            continue
        actual_ids = [str(r.get("sample_id")) for r in rows]
        if actual_ids == expected_ids:
            return path
    return None


def merge_cell(
    model: str,
    dataset: str,
    ordered_ids: list[str],
    shard_specs: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    merged_rows: list[dict[str, Any]] = []
    first_meta: dict[str, Any] = {}
    total_elapsed = 0.0
    for spec in shard_specs:
        payload = json.loads(Path(spec["result_json"]).read_text(encoding="utf-8"))
        if not first_meta:
            first_meta = dict(payload.get("metadata") or {})
        total_elapsed += float((payload.get("metadata") or {}).get("elapsed_seconds", 0.0))
        merged_rows.extend(payload.get("results") or [])

    by_id = {str(r["sample_id"]): r for r in merged_rows}
    if len(by_id) != len(ordered_ids) or set(by_id) != set(ordered_ids):
        raise RuntimeError(
            f"Merged shard mismatch for {model}/{dataset}: got {len(by_id)}, expected {len(ordered_ids)}"
        )

    ordered_rows: list[dict[str, Any]] = []
    for idx, sid in enumerate(ordered_ids):
        row = dict(by_id[sid])
        row["idx"] = idx
        ordered_rows.append(row)

    n = len(ordered_rows)
    correct_sum = sum(float(r.get("score", 0.0)) for r in ordered_rows)
    exact_sum = 0.0
    for r in ordered_rows:
        if dataset in {"mmstar", "mme_realworld"}:
            exact_sum += float(r.get("score", 0.0))
        else:
            exact_sum += exact_vqa_score(str(r.get("prediction", "")), r.get("answers") or [])

    fast_rows = [r for r in ordered_rows if r.get("route") == "fast"]
    slow_rows = [r for r in ordered_rows if r.get("route") == "slow"]
    metric = correct_sum / n * 100.0 if n else 0.0
    exact_metric = exact_sum / n * 100.0 if n else 0.0
    fast_acc = (
        sum(float(r.get("score", 0.0)) for r in fast_rows) / len(fast_rows) * 100.0
        if fast_rows
        else None
    )
    slow_acc = (
        sum(float(r.get("score", 0.0)) for r in slow_rows) / len(slow_rows) * 100.0
        if slow_rows
        else None
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model}_sla_{dataset}_merged.json"
    merged_meta = dict(first_meta)
    merged_meta.update(
        {
            "sample_ids_file": None,
            "num_samples_requested": 0,
            "num_samples_loaded": n,
            "num_evaluated": n,
            "sharded_merge": True,
            "num_shards": len(shard_specs),
            "sum_shard_elapsed_seconds": round(total_elapsed, 2),
            "final": True,
        }
    )
    summary = {
        "metric_name": "accuracy",
        "metric": round(metric, 4),
        "exact_match_metric": round(exact_metric, 4),
        "tau": DEFAULT_MODEL_TAU[model],
        "num_evaluated": n,
        "fast_count": len(fast_rows),
        "slow_count": len(slow_rows),
        "fast_rate": round(len(fast_rows) / n, 4) if n else 0.0,
        "fast_path_accuracy": round(fast_acc, 4) if fast_acc is not None else None,
        "slow_path_accuracy": round(slow_acc, 4) if slow_acc is not None else None,
    }
    out_path.write_text(
        json.dumps(
            {"metadata": merged_meta, "summary": summary, "results": ordered_rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "model": model,
        "model_display": MODEL_DISPLAY_NAMES[model],
        "dataset": dataset,
        "dataset_display": DATASET_DISPLAY_NAMES[dataset],
        "merged_path": str(out_path),
        **summary,
    }


def write_reports(cell_summaries: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    order = {pair: idx for idx, pair in enumerate(CELL_ORDER)}
    rows = sorted(cell_summaries, key=lambda r: order.get((r["model"], r["dataset"]), 999))

    json_path = out_dir / "sla_summary.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "sla_summary.csv"
    fieldnames = [
        "model",
        "model_display",
        "tau",
        "dataset",
        "dataset_display",
        "num_evaluated",
        "metric",
        "exact_match_metric",
        "fast_rate",
        "fast_count",
        "slow_count",
        "fast_path_accuracy",
        "slow_path_accuracy",
        "merged_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})

    md_lines = [
        "# SLA Evaluation Summary",
        "",
        "| Model | Dataset | N | SLA Accuracy (%) | Strict Exact (%) | Fast Rate (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model_display']} (tau={r['tau']}) | {r['dataset_display']} | "
            f"{r['num_evaluated']} | {r['metric']:.2f} | {r['exact_match_metric']:.2f} | "
            f"{r['fast_rate'] * 100:.1f} |"
        )
    (out_dir / "sla_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="llava_next,qwen3vl")
    ap.add_argument("--datasets", default=",".join(SUPPORTED_DATASETS))
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--shards_per_cell", type=int, default=8)
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    ap.add_argument(
        "--support_pool_source",
        choices=["eval_excluding_query", "train"],
        default="eval_excluding_query",
    )
    ap.add_argument("--vqa_scorer", choices=["paper", "exact"], default="paper")
    ap.add_argument("--qwen_mmerw_max_image_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work_dir", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--no_resume", action="store_false", dest="resume", default=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    models = [validate_model_name(x.strip()) for x in args.models.split(",") if x.strip()]
    datasets = [canonical_dataset_name(x.strip()) for x in args.datasets.split(",") if x.strip()]
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / "live_status.json"

    cells: dict[tuple[str, str], dict[str, Any]] = {}
    work_q: "queue.Queue[dict[str, Any]]" = queue.Queue()

    for model in models:
        for dataset in datasets:
            samples = load_dataset(dataset, limit=0, seed=args.seed, data_root=args.data_root)
            ordered_ids = [str(s.sample_id) for s in samples]
            k = min(args.shards_per_cell, len(ordered_ids))
            shard_specs = []
            for s_idx in range(k):
                shard_ids = ordered_ids[s_idx::k]
                shard_dir = args.work_dir / model / dataset / f"shard_{s_idx:02d}"
                shard_dir.mkdir(parents=True, exist_ok=True)
                ids_file = shard_dir / "sample_ids.txt"
                ids_file.write_text("\n".join(shard_ids) + "\n", encoding="utf-8")
                existing = find_completed_shard(shard_dir, shard_ids) if args.resume else None
                spec = {
                    "model": model,
                    "dataset": dataset,
                    "shard_idx": s_idx,
                    "num_shards": k,
                    "shard_ids": shard_ids,
                    "ids_file": str(ids_file),
                    "shard_dir": str(shard_dir),
                    "log_file": str(shard_dir / "run.log"),
                    "status": "completed" if existing else "pending",
                    "result_json": str(existing) if existing else None,
                    "gpu": None,
                }
                shard_specs.append(spec)
                if existing is None:
                    work_q.put(spec)
            cells[(model, dataset)] = {
                "ordered_ids": ordered_ids,
                "shards": shard_specs,
                "merged": None,
            }

    lock = threading.Lock()
    completed_summaries: list[dict[str, Any]] = []

    def update_status() -> None:
        with lock:
            all_shards = [s for c in cells.values() for s in c["shards"]]
            for (m, d), cell in cells.items():
                if cell["merged"] is None and all(s["status"] == "completed" for s in cell["shards"]):
                    summary = merge_cell(m, d, cell["ordered_ids"], cell["shards"], args.output_dir)
                    cell["merged"] = summary
                    completed_summaries.append(summary)
                    write_reports(completed_summaries, args.output_dir)
                    print(
                        f"[CELL DONE] {m}/{d}: accuracy={summary['metric']:.2f}% "
                        f"(fast_rate={summary['fast_rate'] * 100:.1f}%)",
                        flush=True,
                    )
            state = {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "total_shards": len(all_shards),
                "completed_shards": sum(s["status"] == "completed" for s in all_shards),
                "running_shards": sum(s["status"] == "running" for s in all_shards),
                "failed_shards": sum(s["status"] == "failed" for s in all_shards),
                "pending_shards": sum(s["status"] == "pending" for s in all_shards),
                "completed_cells": completed_summaries,
            }
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(status_path)

    update_status()
    runner_script = PROJECT_ROOT / "evaluation" / "evaluate.py"

    def worker(gpu: int) -> None:
        while True:
            try:
                spec = work_q.get_nowait()
            except queue.Empty:
                return
            with lock:
                spec["status"] = "running"
                spec["gpu"] = gpu
            update_status()

            model = spec["model"]
            dataset = spec["dataset"]
            cmd = [
                args.python,
                "-u",
                str(runner_script),
                "--model",
                model,
                "--method",
                "sla",
                "--dataset",
                dataset,
                "--sample_ids_file",
                spec["ids_file"],
                "--num_shots",
                "4",
                "--support_strategy",
                "random",
                "--support_pool_source",
                args.support_pool_source,
                "--vqa_scorer",
                args.vqa_scorer,
                "--max_new_tokens",
                str(DATASET_MAX_NEW_TOKENS[dataset]),
                "--uncertainty_tokens",
                "5",
                "--tau",
                str(DEFAULT_MODEL_TAU[model]),
                "--keep_ratio",
                "0.60",
                "--dtype",
                args.dtype,
                "--seed",
                str(args.seed),
                "--device",
                "cuda:0",
                "--save_every",
                "50",
                "--output_dir",
                spec["shard_dir"],
            ]
            if args.data_root:
                cmd.extend(["--data_root", str(args.data_root)])
            if model == "qwen3vl" and dataset == "mme_realworld" and args.qwen_mmerw_max_image_tokens > 0:
                cmd.extend(["--qwen_max_image_tokens", str(args.qwen_mmerw_max_image_tokens)])

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONUNBUFFERED"] = "1"
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

            t0 = time.time()
            with open(spec["log_file"], "w", encoding="utf-8") as log_f:
                proc = subprocess.run(
                    cmd,
                    cwd=PROJECT_ROOT,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=env,
                )

            found = (
                find_completed_shard(Path(spec["shard_dir"]), spec["shard_ids"])
                if proc.returncode == 0
                else None
            )
            with lock:
                if found is not None:
                    spec["status"] = "completed"
                    spec["result_json"] = str(found)
                    print(
                        f"[SHARD OK] gpu={gpu} {model}/{dataset} shard {spec['shard_idx'] + 1}/{spec['num_shards']} "
                        f"({len(spec['shard_ids'])} items, {time.time() - t0:.1f}s)",
                        flush=True,
                    )
                else:
                    spec["status"] = "failed"
                    print(
                        f"[SHARD FAIL] gpu={gpu} {model}/{dataset} shard {spec['shard_idx'] + 1}/{spec['num_shards']} "
                        f"rc={proc.returncode} log={spec['log_file']}",
                        flush=True,
                    )
            update_status()
            work_q.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=False) for gpu in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    update_status()
    all_shards = [s for c in cells.values() for s in c["shards"]]
    failed = [s for s in all_shards if s["status"] != "completed"]
    if failed:
        print(f"[ERROR] {len(failed)} shards failed.", file=sys.stderr)
        return 1
    print(f"All {len(cells)} SLA evaluations completed! Summary: {args.output_dir / 'sla_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
