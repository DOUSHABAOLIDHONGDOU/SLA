"""Dataset loaders and support-pool selection for the 6 SLA benchmarks.

Supported datasets ONLY:
- OK-VQA (ok_vqa)
- TextVQA (textvqa)
- VizWiz (vizwiz)
- GQA (gqa)
- MMStar (mmstar)
- MME-RW (mme_realworld / mme_rw)
"""

from __future__ import annotations

import ast
import base64
import json
import os
import random
import re
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_DATASETS: tuple[str, ...] = (
    "ok_vqa",
    "textvqa",
    "vizwiz",
    "gqa",
    "mmstar",
    "mme_realworld",
)

DATASET_ALIASES: dict[str, str] = {
    "okvqa": "ok_vqa",
    "ok-vqa": "ok_vqa",
    "mme_rw": "mme_realworld",
    "mme-rw": "mme_realworld",
}

DATASET_DISPLAY_NAMES: dict[str, str] = {
    "ok_vqa": "OK-VQA",
    "textvqa": "TextVQA",
    "vizwiz": "VizWiz",
    "gqa": "GQA",
    "mmstar": "MMStar",
    "mme_realworld": "MME-RW",
}

DATASET_MAX_NEW_TOKENS: dict[str, int] = {
    "ok_vqa": 12,
    "textvqa": 12,
    "vizwiz": 12,
    "gqa": 8,
    "mmstar": 8,
    "mme_realworld": 8,
}


def canonical_dataset_name(name: str) -> str:
    normalized = name.strip().lower()
    canonical = DATASET_ALIASES.get(normalized, normalized)
    if canonical not in SUPPORTED_DATASETS:
        supported = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(f"Unsupported dataset {name!r}. Supported datasets: {supported}")
    return canonical


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    if data_root is not None:
        return Path(data_root).expanduser()
    return Path(
        os.environ.get("SLA_DATA_ROOT", str(PROJECT_ROOT / "data" / "raw" / "downloads"))
    ).expanduser()


@dataclass
class EvalSample:
    sample_id: str
    dataset: str
    question: str
    image_ref: Any
    task_type: str
    answers: list[str]
    choices: list[str] | None = None
    meta: dict[str, Any] | None = None


class ImageStore:
    """Lazy image reader supporting local file paths, base64 strings, and zip archives."""

    def __init__(self) -> None:
        self._zip_cache: dict[Path, zipfile.ZipFile] = {}

    def close(self) -> None:
        for zf in self._zip_cache.values():
            zf.close()
        self._zip_cache.clear()

    def load(self, ref: Any) -> Image.Image:
        kind = ref[0]
        if kind == "path":
            with Image.open(ref[1]) as img:
                return img.convert("RGB")
        if kind == "base64":
            return Image.open(BytesIO(base64.b64decode(ref[1]))).convert("RGB")
        if kind == "zip":
            zip_path = Path(ref[1])
            inner = ref[2]
            zf = self._zip_cache.get(zip_path)
            if zf is None:
                zf = zipfile.ZipFile(zip_path)
                self._zip_cache[zip_path] = zf
            with zf.open(inner) as f:
                return Image.open(f).convert("RGB")
        raise ValueError(f"Unknown image ref kind: {kind}")


def _select_indices(n: int, limit: int | None, seed: int) -> list[int]:
    if limit is None or limit <= 0 or limit >= n:
        return list(range(n))
    rng = random.Random(seed)
    return sorted(rng.sample(range(n), limit))


def _resolve_coco_split_dir(okvqa_root: Path, raw_root: Path, split_name: str) -> Path:
    explicit = os.environ.get("SLA_OKVQA_IMAGE_DIR")
    if explicit:
        explicit_path = Path(explicit).expanduser()
        if (explicit_path / split_name).exists():
            return explicit_path / split_name
        if explicit_path.name == split_name and explicit_path.exists():
            return explicit_path
    candidates = (
        okvqa_root / split_name,
        raw_root / "coco" / split_name,
        raw_root / split_name,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_ok_vqa(
    limit: int | None = None,
    seed: int = 42,
    data_root: str | Path | None = None,
) -> list[EvalSample]:
    raw_root = resolve_data_root(data_root)
    root = raw_root / "ok_vqa"
    with open(root / "OpenEnded_mscoco_val2014_questions.json", encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    with open(root / "mscoco_val2014_annotations.json", encoding="utf-8") as f:
        annotations = json.load(f)["annotations"]

    image_dir = _resolve_coco_split_dir(root, raw_root, "val2014")
    n = min(len(questions), len(annotations))
    indices = _select_indices(n, limit, seed)
    samples: list[EvalSample] = []
    for i in indices:
        q = questions[i]
        a = annotations[i]
        image_id = int(q["image_id"])
        image_path = image_dir / f"COCO_val2014_{image_id:012d}.jpg"
        answers = [str(x.get("answer", "")) for x in a.get("answers", [])]
        samples.append(
            EvalSample(
                sample_id=str(q["question_id"]),
                dataset="ok_vqa",
                question=str(q["question"]),
                image_ref=("path", str(image_path)),
                task_type="vqa",
                answers=answers,
                meta={"image_id": image_id},
            )
        )
    return samples


def load_textvqa(
    limit: int | None = None,
    seed: int = 42,
    data_root: str | Path | None = None,
) -> list[EvalSample]:
    raw_root = resolve_data_root(data_root)
    root = raw_root / "textvqa"
    with open(root / "TextVQA_0.5.1_val.json", encoding="utf-8") as f:
        data = json.load(f)["data"]
    image_dir = root / "train_images" if (root / "train_images").exists() else root / "val_images"
    indices = _select_indices(len(data), limit, seed)
    samples: list[EvalSample] = []
    for i in indices:
        item = data[i]
        samples.append(
            EvalSample(
                sample_id=str(item["question_id"]),
                dataset="textvqa",
                question=str(item["question"]),
                image_ref=("path", str(image_dir / f"{item['image_id']}.jpg")),
                task_type="vqa",
                answers=[str(x) for x in item.get("answers", [])],
                meta={"image_id": item["image_id"]},
            )
        )
    return samples


def load_vizwiz(
    limit: int | None = None,
    seed: int = 42,
    data_root: str | Path | None = None,
) -> list[EvalSample]:
    raw_root = resolve_data_root(data_root)
    root = raw_root / "vizwiz"
    with open(root / "val.json", encoding="utf-8") as f:
        data = json.load(f)
    indices = _select_indices(len(data), limit, seed)
    zip_path = root / "val.zip"
    use_zip = zip_path.exists()
    samples: list[EvalSample] = []
    for i in indices:
        item = data[i]
        answers = [
            str(x.get("answer", ""))
            for x in item.get("answers", [])
            if x.get("answer_confidence", "yes") in {"yes", "maybe"}
        ]
        image_name = str(item["image"])
        image_ref = (
            ("zip", str(zip_path), f"val/{image_name}")
            if use_zip
            else ("path", str(root / "val" / image_name))
        )
        samples.append(
            EvalSample(
                sample_id=str(i),
                dataset="vizwiz",
                question=str(item["question"]),
                image_ref=image_ref,
                task_type="vqa",
                answers=answers,
                meta={"image": image_name},
            )
        )
    return samples


def load_gqa(
    limit: int | None = None,
    seed: int = 42,
    data_root: str | Path | None = None,
) -> list[EvalSample]:
    raw_root = resolve_data_root(data_root)
    root = raw_root / "gqa"
    with open(root / "testdev_balanced_questions.json", encoding="utf-8") as f:
        questions = json.load(f)
    keys = sorted(questions.keys())
    indices = _select_indices(len(keys), limit, seed)
    samples: list[EvalSample] = []
    for i in indices:
        key = keys[i]
        item = questions[key]
        samples.append(
            EvalSample(
                sample_id=key,
                dataset="gqa",
                question=str(item["question"]),
                image_ref=("path", str(root / "images" / f"{item['imageId']}.jpg")),
                task_type="vqa",
                answers=[str(item["answer"])],
                meta={"image_id": item["imageId"]},
            )
        )
    return samples


def format_mmstar_question(row: Any) -> str:
    import pandas as pd

    question = str(row["question"]).strip()
    if re.search(r"(?i)\boptions\s*:", question):
        return question

    if "options" in row and pd.notna(row["options"]):
        raw_options = str(row["options"]).strip()
        if raw_options:
            try:
                parsed = ast.literal_eval(raw_options)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, (list, tuple)) and parsed:
                formatted = ", ".join(
                    f"{chr(ord('A') + idx)}: {str(opt).strip()}"
                    for idx, opt in enumerate(parsed)
                    if str(opt).strip()
                )
                if formatted:
                    return f"{question}\nOptions: {formatted}"
            return f"{question}\nOptions: {raw_options}"

    option_pairs = []
    for letter in ("A", "B", "C", "D", "E"):
        if letter in row and pd.notna(row[letter]):
            val = str(row[letter]).strip()
            if val and val.lower() != "nan":
                option_pairs.append(f"{letter}: {val}")
    if option_pairs:
        return f"{question}\nOptions: {', '.join(option_pairs)}"
    return question


def load_mmstar(
    limit: int | None = None,
    seed: int = 42,
    data_root: str | Path | None = None,
) -> list[EvalSample]:
    import pandas as pd

    raw_root = resolve_data_root(data_root)
    df = pd.read_csv(raw_root / "mmstar" / "MMStar.tsv", sep="\t")
    indices = _select_indices(len(df), limit, seed)
    samples: list[EvalSample] = []
    for i in indices:
        row = df.iloc[i]
        samples.append(
            EvalSample(
                sample_id=str(row["index"]),
                dataset="mmstar",
                question=format_mmstar_question(row),
                image_ref=("base64", str(row["image"])),
                task_type="multiple_choice",
                answers=[str(row["answer"])],
                meta={"category": row.get("category", ""), "bench": row.get("bench", "")},
            )
        )
    return samples


def load_mme_realworld(
    limit: int | None = None,
    seed: int = 42,
    data_root: str | Path | None = None,
) -> list[EvalSample]:
    raw_root = resolve_data_root(data_root)
    manifest_value = os.environ.get("SLA_MME_RW_MANIFEST")
    image_root_value = os.environ.get("SLA_MME_RW_IMAGE_ROOT")
    if bool(manifest_value) != bool(image_root_value):
        raise ValueError("SLA_MME_RW_MANIFEST and SLA_MME_RW_IMAGE_ROOT must be set together")

    if not manifest_value and not (raw_root / "mme_rw_base64" / "mme_realworld_lite.tsv").exists():
        fallback_manifest = raw_root / "mme_realworld" / "mme_realworld_lite.json"
        fallback_images = raw_root / "mme_realworld" / "images"
        if fallback_manifest.exists() and fallback_images.exists():
            manifest_value = str(fallback_manifest)
            image_root_value = str(fallback_images)

    if manifest_value and image_root_value:
        manifest_path = Path(manifest_value).expanduser()
        image_root = Path(image_root_value).expanduser()
        with open(manifest_path, encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list):
            raise ValueError(f"MME-RealWorld manifest must contain a JSON list: {manifest_path}")
        indices = _select_indices(len(records), limit, seed)
        samples: list[EvalSample] = []
        marker = "mme_realworld_lite/"
        for i in indices:
            item = records[i]
            old_image_path = str(item["image_path"]).replace("\\", "/")
            relative_image_path = (
                old_image_path.split(marker, 1)[1] if marker in old_image_path else old_image_path.lstrip("/")
            )
            text = re.sub(
                r"\n+\s*Answer with only the letter of the correct option\.?\s*\Z",
                "",
                str(item["text"]),
                flags=re.IGNORECASE,
            )
            choices = re.findall(r"(?m)^\s*\([A-E]\)\s*(.+?)\s*$", text)
            samples.append(
                EvalSample(
                    sample_id=str(item["question_id"]),
                    dataset="mme_realworld",
                    question=text,
                    image_ref=("path", str(image_root / relative_image_path)),
                    task_type="multiple_choice",
                    answers=[str(item["label"])],
                    choices=choices or None,
                    meta={
                        "source_id": str(item.get("source_id", "")),
                        "category": str(item.get("category", "")),
                    },
                )
            )
        return samples

    import pandas as pd

    tsv_path = raw_root / "mme_rw_base64" / "mme_realworld_lite.tsv"
    df = pd.read_csv(tsv_path, sep="\t")
    indices = _select_indices(len(df), limit, seed)
    samples = []
    for i in indices:
        row = df.iloc[i]
        options = ast.literal_eval(row["multi-choice options"])
        question = f"{row['question']}\nOptions:\n" + "\n".join(options)
        samples.append(
            EvalSample(
                sample_id=str(row["index"]),
                dataset="mme_realworld",
                question=question,
                image_ref=("base64", str(row["image"])),
                task_type="multiple_choice",
                answers=[str(row["answer"])],
                choices=[str(x) for x in options],
                meta={"category": row.get("category", ""), "l2_category": row.get("l2-category", "")},
            )
        )
    return samples


DATASET_LOADERS: dict[str, Callable[..., list[EvalSample]]] = {
    "ok_vqa": load_ok_vqa,
    "textvqa": load_textvqa,
    "vizwiz": load_vizwiz,
    "gqa": load_gqa,
    "mmstar": load_mmstar,
    "mme_realworld": load_mme_realworld,
}


def load_dataset(
    dataset: str,
    limit: int | None = None,
    seed: int = 42,
    data_root: str | Path | None = None,
) -> list[EvalSample]:
    canonical = canonical_dataset_name(dataset)
    return DATASET_LOADERS[canonical](limit=limit, seed=seed, data_root=data_root)


def _limit_support_pool(samples: list[EvalSample], pool_size: int, seed: int) -> list[EvalSample]:
    if pool_size <= 0 or len(samples) <= pool_size:
        return samples
    rng = random.Random(seed)
    return [samples[index] for index in sorted(rng.sample(range(len(samples)), pool_size))]


def load_support_pool(
    dataset: str,
    pool_size: int = 2048,
    seed: int = 42,
    source: str = "eval_excluding_query",
    data_root: str | Path | None = None,
) -> tuple[list[EvalSample], str]:
    """Load the M-ICL demonstration pool for one of the 6 supported benchmarks."""
    canonical = canonical_dataset_name(dataset)
    if source not in {"eval_excluding_query", "train", "auto"}:
        raise ValueError(f"Unsupported support pool source: {source!r}")

    raw_root = resolve_data_root(data_root)
    if source == "eval_excluding_query" or canonical in {"mmstar", "mme_realworld"}:
        pool = DATASET_LOADERS[canonical](limit=0, seed=seed, data_root=raw_root)
        scope = "eval_excluding_query"
    elif canonical == "ok_vqa":
        root = raw_root / "ok_vqa"
        with open(root / "OpenEnded_mscoco_train2014_questions.json", encoding="utf-8") as f:
            questions = json.load(f)["questions"]
        with open(root / "mscoco_train2014_annotations.json", encoding="utf-8") as f:
            annotations = json.load(f)["annotations"]
        annotation_by_id = {str(item["question_id"]): item for item in annotations}
        train_img_dir = _resolve_coco_split_dir(root, raw_root, "train2014")
        selected = [questions[idx] for idx in _select_indices(len(questions), pool_size, seed)]
        pool = []
        for q in selected:
            qid = str(q["question_id"])
            ann = annotation_by_id.get(qid, {})
            image_id = int(q["image_id"])
            pool.append(
                EvalSample(
                    sample_id=f"train:{qid}",
                    dataset="ok_vqa",
                    question=str(q["question"]),
                    image_ref=("path", str(train_img_dir / f"COCO_train2014_{image_id:012d}.jpg")),
                    task_type="vqa",
                    answers=[str(item.get("answer", "")) for item in ann.get("answers", [])],
                    meta={"image_id": image_id, "support_split": "train"},
                )
            )
        scope = "train"
    elif canonical == "textvqa":
        root = raw_root / "textvqa"
        with open(root / "TextVQA_0.5.1_train.json", encoding="utf-8") as f:
            items = json.load(f)["data"]
        selected = [items[idx] for idx in _select_indices(len(items), pool_size, seed)]
        pool = [
            EvalSample(
                sample_id=f"train:{item['question_id']}",
                dataset="textvqa",
                question=str(item["question"]),
                image_ref=("path", str(root / "train_images" / f"{item['image_id']}.jpg")),
                task_type="vqa",
                answers=[str(answer) for answer in item.get("answers", [])],
                meta={"image_id": item["image_id"], "support_split": "train"},
            )
            for item in selected
        ]
        scope = "train"
    elif canonical == "vizwiz":
        root = raw_root / "vizwiz"
        with open(root / "train.json", encoding="utf-8") as f:
            items = json.load(f)
        selected = [items[idx] for idx in _select_indices(len(items), pool_size, seed)]
        zip_path = root / "train.zip"
        use_zip = zip_path.exists()
        pool = [
            EvalSample(
                sample_id=f"train:{idx}",
                dataset="vizwiz",
                question=str(item["question"]),
                image_ref=(
                    ("zip", str(zip_path), f"train/{item['image']}")
                    if use_zip
                    else ("path", str(root / "train" / str(item["image"])))
                ),
                task_type="vqa",
                answers=[
                    str(answer.get("answer", ""))
                    for answer in item.get("answers", [])
                    if answer.get("answer_confidence", "yes") in {"yes", "maybe"}
                ],
                meta={"image": item["image"], "support_split": "train"},
            )
            for idx, item in enumerate(selected)
        ]
        scope = "train"
    elif canonical == "gqa":
        import ijson

        root = raw_root / "gqa"
        if pool_size <= 0:
            raise ValueError("A finite pool_size is required for the GQA training split")
        rng = random.Random(seed)
        reservoir: list[tuple[str, dict[str, Any]]] = []
        with open(root / "train_balanced_questions.json", "rb") as f:
            for index, pair in enumerate(ijson.kvitems(f, "")):
                if index < pool_size:
                    reservoir.append(pair)
                else:
                    replacement = rng.randint(0, index)
                    if replacement < pool_size:
                        reservoir[replacement] = pair
        pool = [
            EvalSample(
                sample_id=f"train:{key}",
                dataset="gqa",
                question=str(item["question"]),
                image_ref=("path", str(root / "images" / f"{item['imageId']}.jpg")),
                task_type="vqa",
                answers=[str(item["answer"])],
                meta={"image_id": item["imageId"], "support_split": "train"},
            )
            for key, item in reservoir
        ]
        scope = "train_balanced"
    else:
        raise AssertionError(f"Unhandled dataset: {canonical}")

    pool = [
        sample
        for sample in pool
        if sample.answers and (sample.image_ref[0] != "path" or Path(sample.image_ref[1]).exists())
    ]
    if scope != "eval_excluding_query":
        pool = _limit_support_pool(pool, pool_size, seed)
    return pool, scope


class RICESRetriever:
    """CLIP image-similarity demonstration retriever with the most similar example placed last."""

    encoder_name = "ViT-B-32"

    def __init__(
        self,
        pool: list[EvalSample],
        image_store: ImageStore,
        device: str,
        cache_path: Path,
        batch_size: int = 32,
        pretrained: str | None = None,
    ) -> None:
        if not pool:
            raise RuntimeError("RICES support pool is empty")
        import open_clip

        self.pool = pool
        self.image_store = image_store
        self.device = device
        self.cache_path = cache_path
        self.batch_size = batch_size
        self.encoder_weights = pretrained or os.environ.get("SLA_RICES_CLIP_WEIGHTS", "openai")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.encoder_name,
            pretrained=self.encoder_weights,
        )
        self.model = self.model.to(device).eval()
        self.features = self._load_or_compute_features()

    def _pool_ids(self) -> list[str]:
        return [sample.sample_id for sample in self.pool]

    def _load_or_compute_features(self) -> torch.Tensor:
        if self.cache_path.exists():
            cached = torch.load(self.cache_path, map_location="cpu", weights_only=False)
            if (
                isinstance(cached, dict)
                and cached.get("sample_ids") == self._pool_ids()
                and isinstance(cached.get("features"), torch.Tensor)
            ):
                return cached["features"].float()

        features = []
        for start in range(0, len(self.pool), self.batch_size):
            batch = self.pool[start : start + self.batch_size]
            images = torch.stack(
                [self.preprocess(self.image_store.load(sample.image_ref)) for sample in batch]
            )
            with torch.inference_mode():
                encoded = self.model.encode_image(images.to(self.device))
                encoded = F.normalize(encoded.float(), dim=-1)
            features.append(encoded.cpu())
        result = torch.cat(features, dim=0)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(
            {
                "encoder": self.encoder_name,
                "weights": self.encoder_weights,
                "sample_ids": self._pool_ids(),
                "features": result.half(),
            },
            temp_path,
        )
        temp_path.replace(self.cache_path)
        return result

    def select(self, query: EvalSample, num_shots: int) -> list[EvalSample]:
        if num_shots <= 0:
            return []
        image = self.preprocess(self.image_store.load(query.image_ref)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            query_feature = F.normalize(self.model.encode_image(image).float(), dim=-1).cpu()
        similarity = (query_feature @ self.features.T).squeeze(0)
        eligible = torch.tensor(
            [sample.sample_id != query.sample_id for sample in self.pool],
            dtype=torch.bool,
        )
        similarity[~eligible] = -torch.inf
        k = min(num_shots, int(eligible.sum().item()))
        if k <= 0:
            return []
        indices = similarity.topk(k).indices.tolist()
        return [self.pool[index] for index in reversed(indices)]


def build_support(
    support_pool: list[EvalSample],
    query: EvalSample,
    num_shots: int,
    seed: int,
    strategy: str = "random",
    rices: RICESRetriever | None = None,
) -> list[EvalSample]:
    if num_shots <= 0:
        return []
    if strategy == "rices":
        if rices is None:
            raise RuntimeError("RICES strategy requested without an initialized retriever")
        return rices.select(query, num_shots)
    if strategy != "random":
        raise ValueError(f"Unsupported support strategy: {strategy!r}")
    pool = [
        s for s in support_pool if s.sample_id != query.sample_id and s.task_type == query.task_type
    ]
    rng = random.Random(f"{seed}:{query.sample_id}")
    rng.shuffle(pool)
    return pool[:num_shots]
