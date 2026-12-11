"""Unit tests for 5-way dataset sharding and shard merging."""

from pathlib import Path
from src.analysis_runner import merge_raw_shards
from src.run_pipeline import _shard_slice
from src.storage import JSONLStore


def test_shard_slice_partitions_200_items_evenly():
    items = [{"item_id": f"id-{i}"} for i in range(200)]
    shards = [_shard_slice(items, shard=k, num_shards=5) for k in range(1, 6)]
    assert [len(s) for s in shards] == [40, 40, 40, 40, 40]
    flattened = [x["item_id"] for s in shards for x in s]
    assert flattened == [x["item_id"] for x in items]


def test_merge_raw_shards_deduplicates(tmp_path: Path):
    s1 = JSONLStore(tmp_path / "experiment_shard_1_of_5.jsonl")
    s2 = JSONLStore(tmp_path / "experiment_shard_2_of_5.jsonl")
    rec1 = {"model": "m1", "task": "gsm8k", "item_id": "1", "condition": "T1_truncate", "param": {"p": 0.5}}
    rec2 = {"model": "m1", "task": "gsm8k", "item_id": "2", "condition": "T1_truncate", "param": {"p": 0.5}}
    s1.append(rec1)
    s2.append(rec1)  # duplicate across shards
    s2.append(rec2)
    merged = merge_raw_shards(tmp_path)
    assert len(merged) == 2
