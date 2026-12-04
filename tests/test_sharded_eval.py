import json
import tempfile
import unittest
from pathlib import Path

from evaluation.run_sharded_eval import find_completed_shard, merge_cell, write_reports


class ShardedEvalTest(unittest.TestCase):
    def test_find_completed_shard_and_merge_preserves_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard0 = root / "s0"
            shard1 = root / "s1"
            out_dir = root / "merged"
            shard0.mkdir()
            shard1.mkdir()

            # Incomplete shard should be ignored
            (shard0 / "partial.json").write_text(
                json.dumps(
                    {
                        "metadata": {"final": False},
                        "results": [{"sample_id": "id0"}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(find_completed_shard(shard0, ["id0", "id2"]))

            (shard0 / "done.json").write_text(
                json.dumps(
                    {
                        "metadata": {"final": True, "elapsed_seconds": 3.5, "model": "qwen3vl"},
                        "results": [
                            {
                                "sample_id": "id0",
                                "prediction": "cat",
                                "answers": ["cat"] * 10,
                                "score": 1.0,
                                "route": "fast",
                            },
                            {
                                "sample_id": "id2",
                                "prediction": "It is a dog",
                                "answers": ["dog"] * 10,
                                "score": 1.0,
                                "route": "slow",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (shard1 / "done.json").write_text(
                json.dumps(
                    {
                        "metadata": {"final": True, "elapsed_seconds": 4.0, "model": "qwen3vl"},
                        "results": [
                            {
                                "sample_id": "id1",
                                "prediction": "wrong",
                                "answers": ["car"] * 10,
                                "score": 0.0,
                                "route": "slow",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            found0 = find_completed_shard(shard0, ["id0", "id2"])
            found1 = find_completed_shard(shard1, ["id1"])
            self.assertIsNotNone(found0)
            self.assertIsNotNone(found1)

            summary = merge_cell(
                model="qwen3vl",
                dataset="ok_vqa",
                ordered_ids=["id0", "id1", "id2"],
                shard_specs=[{"result_json": str(found0)}, {"result_json": str(found1)}],
                out_dir=out_dir,
            )
            self.assertEqual(summary["num_evaluated"], 3)
            self.assertAlmostEqual(summary["metric"], 200.0 / 3.0, places=3)
            self.assertAlmostEqual(summary["exact_match_metric"], 100.0 / 3.0, places=3)
            self.assertEqual(summary["tau"], 0.015)

            merged_payload = json.loads(Path(summary["merged_path"]).read_text(encoding="utf-8"))
            self.assertEqual([r["sample_id"] for r in merged_payload["results"]], ["id0", "id1", "id2"])

            write_reports([summary], out_dir)
            self.assertTrue((out_dir / "sla_summary.md").exists())
            self.assertTrue((out_dir / "sla_summary.csv").exists())
            self.assertTrue((out_dir / "sla_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
