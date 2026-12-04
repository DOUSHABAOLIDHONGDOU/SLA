import base64
import json
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

from evaluation.datasets import (
    SUPPORTED_DATASETS,
    build_support,
    canonical_dataset_name,
    load_dataset,
    load_support_pool,
)


def _tiny_png_bytes(color=(255, 0, 0)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    return buf.getvalue()


class DatasetsTest(unittest.TestCase):
    def test_strict_six_dataset_scope(self):
        self.assertEqual(
            SUPPORTED_DATASETS,
            ("ok_vqa", "textvqa", "vizwiz", "gqa", "mmstar", "mme_realworld"),
        )
        self.assertEqual(canonical_dataset_name("mme_rw"), "mme_realworld")
        self.assertEqual(canonical_dataset_name("OK-VQA"), "ok_vqa")
        for excluded in ("unknown_vqa", "caption_bench"):
            with self.assertRaises(ValueError):
                canonical_dataset_name(excluded)

    def test_all_six_dataset_loaders_and_support_exclusion(self):
        b64_img = base64.b64encode(_tiny_png_bytes()).decode("ascii")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. OK-VQA
            ok_dir = root / "ok_vqa"
            (ok_dir / "val2014").mkdir(parents=True)
            img_path = ok_dir / "val2014" / "COCO_val2014_000000000001.jpg"
            img_path.write_bytes(_tiny_png_bytes())
            (ok_dir / "OpenEnded_mscoco_val2014_questions.json").write_text(
                json.dumps(
                    {
                        "questions": [
                            {"question_id": 10, "image_id": 1, "question": "What color?"},
                            {"question_id": 11, "image_id": 1, "question": "Is it red?"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (ok_dir / "mscoco_val2014_annotations.json").write_text(
                json.dumps(
                    {
                        "annotations": [
                            {"question_id": 10, "answers": [{"answer": "red"}] * 10},
                            {"question_id": 11, "answers": [{"answer": "yes"}] * 10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            ok_samples = load_dataset("ok_vqa", data_root=root)
            self.assertEqual(len(ok_samples), 2)

            # 2. TextVQA
            tvqa_dir = root / "textvqa"
            (tvqa_dir / "train_images").mkdir(parents=True)
            (tvqa_dir / "train_images" / "img1.jpg").write_bytes(_tiny_png_bytes())
            (tvqa_dir / "TextVQA_0.5.1_val.json").write_text(
                json.dumps(
                    {
                        "data": [
                            {
                                "question_id": 100,
                                "image_id": "img1",
                                "question": "Read the sign",
                                "answers": ["stop"] * 10,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(load_dataset("textvqa", data_root=root)), 1)

            # 3. VizWiz (zip archive)
            vw_dir = root / "vizwiz"
            vw_dir.mkdir(parents=True)
            with zipfile.ZipFile(vw_dir / "val.zip", "w") as zf:
                zf.writestr("val/VizWiz_val_0001.jpg", _tiny_png_bytes())
            (vw_dir / "val.json").write_text(
                json.dumps(
                    [
                        {
                            "image": "VizWiz_val_0001.jpg",
                            "question": "What is this?",
                            "answers": [{"answer": "bottle", "answer_confidence": "yes"}],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(load_dataset("vizwiz", data_root=root)), 1)

            # 4. GQA
            gqa_dir = root / "gqa"
            (gqa_dir / "images").mkdir(parents=True)
            (gqa_dir / "images" / "200.jpg").write_bytes(_tiny_png_bytes())
            (gqa_dir / "testdev_balanced_questions.json").write_text(
                json.dumps({"q1": {"imageId": "200", "question": "Where is the dog?", "answer": "sofa"}}),
                encoding="utf-8",
            )
            self.assertEqual(len(load_dataset("gqa", data_root=root)), 1)

            # 5. MMStar (separate option columns vs embedded options)
            mm_dir = root / "mmstar"
            mm_dir.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "index": 0,
                        "question": "Which option is right?",
                        "answer": "B",
                        "category": "perception",
                        "bench": "MMBench",
                        "image": b64_img,
                        "A": "On the book.",
                        "B": "Under the cat.",
                        "C": "Beside the lamp.",
                        "D": "Behind the door.",
                    },
                    {
                        "index": 1,
                        "question": "Already embedded?\nOptions: A: Yes, B: No",
                        "answer": "A",
                        "category": "perception",
                        "bench": "MMBench",
                        "image": b64_img,
                        "A": "Ignored",
                        "B": "Ignored",
                        "C": "",
                        "D": "",
                    },
                ]
            ).to_csv(mm_dir / "MMStar.tsv", sep="\t", index=False)
            mm_samples = load_dataset("mmstar", data_root=root)
            self.assertEqual(len(mm_samples), 2)
            self.assertIn("Options: A: On the book., B: Under the cat.", mm_samples[0].question)
            self.assertEqual(mm_samples[1].question, "Already embedded?\nOptions: A: Yes, B: No")

            # 6. MME-RW (manifest + images)
            mmerw_dir = root / "mme_realworld"
            (mmerw_dir / "images" / "sub").mkdir(parents=True)
            (mmerw_dir / "images" / "sub" / "test.jpg").write_bytes(_tiny_png_bytes())
            (mmerw_dir / "mme_realworld_lite.json").write_text(
                json.dumps(
                    [
                        {
                            "question_id": "rw1",
                            "image_path": "/old/prefix/mme_realworld_lite/sub/test.jpg",
                            "text": "Pick one:\n(A) Left\n(B) Right\nAnswer with only the letter of the correct option.",
                            "label": "A",
                            "category": "Perception",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            rw_samples = load_dataset("mme_rw", data_root=root)
            self.assertEqual(len(rw_samples), 1)
            self.assertNotIn("Answer with only the letter", rw_samples[0].question)

            # Support pool excludes query deterministically
            pool, scope = load_support_pool("ok_vqa", source="eval_excluding_query", data_root=root)
            self.assertEqual(scope, "eval_excluding_query")
            supports = build_support(pool, ok_samples[0], num_shots=1, seed=42)
            self.assertEqual(len(supports), 1)
            self.assertNotEqual(supports[0].sample_id, ok_samples[0].sample_id)


if __name__ == "__main__":
    unittest.main()
