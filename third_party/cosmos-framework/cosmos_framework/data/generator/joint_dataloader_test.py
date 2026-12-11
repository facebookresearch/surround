# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from collections import deque
import random
from unittest import mock

import pytest
import torch

from cosmos_framework.data.generator.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)


class _Dataset(torch.utils.data.Dataset):
    def __init__(self, name: str) -> None:
        self.name = name
        self.global_rank = 0

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, int]:
        return {"index": index}


def _packing_sample(worker_id: int, index: int, tokens: int) -> dict[str, object]:
    return {
        "video": torch.zeros((3, 1, 1, 1)),
        "sample_worker_id": torch.tensor([worker_id]),
        "sample_epoch": torch.tensor([0]),
        "sample_index": torch.tensor([index]),
        "sample_global_rank": torch.tensor([0]),
        "token_count": tokens,
    }


class _TokenPackingDataLoader(PackingDataLoader):
    def __init__(
        self,
        samples: list[dict[str, object]],
        *,
        lookahead_limit: int = 3,
    ) -> None:
        self._samples = iter(samples)
        self.buffers = [deque()]
        self.dataloader_list = [object()]
        self.dataset_name_list = ["test"]
        self.lookahead_limits = [lookahead_limit]
        self.max_samples_per_batch = None
        self.max_sequence_length = 100
        self.resume_safe_lookahead = True
        self.global_id = 0

    def _get_next_sample(self, index_id: int) -> dict:
        if self.buffers[index_id]:
            return self.buffers[index_id].popleft()
        return next(self._samples)

    def _compute_num_tokens_per_sample(self, data_batch: dict) -> int:
        return int(data_batch["token_count"])


def _datasets() -> tuple[dict[str, dict[str, object]], _Dataset, _Dataset]:
    video = _Dataset("video")
    image = _Dataset("image")
    return (
        {
            "video": {"dataset": video, "ratio": 3},
            "image": {"dataset": image, "ratio": 1},
        },
        video,
        image,
    )


def test_explicit_topology_does_not_require_distributed_initialization() -> None:
    datasets, _, image = _datasets()
    with (
        mock.patch.object(
            torch.distributed,
            "get_world_size",
            side_effect=AssertionError("distributed world queried"),
        ),
        mock.patch.object(
            torch.distributed,
            "get_rank",
            side_effect=AssertionError("distributed rank queried"),
        ),
    ):
        loader = RankPartitionedDataLoader(
            datasets=datasets,
            world_size=4,
            rank=3,
            batch_size=1,
            num_workers=0,
        )

    assert loader.dataset_name == "image"
    assert loader.dataset is image
    assert image.shard_world_size == 1
    assert image.shard_rank == 0
    assert image.shard_id == 1
    assert image.global_rank == 3


def test_packing_loader_defers_workers_until_resume_position_is_set() -> None:
    inner = mock.MagicMock()
    inner.__len__.return_value = 4
    with (
        mock.patch(
            "cosmos_framework.data.generator.joint_dataloader.instantiate",
            return_value=inner,
        ),
        mock.patch.object(PackingDataLoader, "_prewarm_dataloaders") as prewarm,
    ):
        loader = PackingDataLoader(
            dataloader=object(),
            tokenizer_spatial_compression_factor=16,
            tokenizer_temporal_compression_factor=4,
            patch_spatial=2,
            max_samples_per_batch=1,
            defer_initialization=True,
        )
        inner.__iter__.assert_not_called()

        loader.set_start_iteration(7)

    inner.__iter__.assert_called_once_with()
    prewarm.assert_called_once_with()
    assert loader.global_id == 7


def test_resume_safe_lookahead_never_crosses_one_worker_cursor() -> None:
    loader = _TokenPackingDataLoader(
        [
            _packing_sample(0, 0, 60),
            _packing_sample(0, 1, 60),
            _packing_sample(1, 0, 30),
            _packing_sample(0, 2, 5),
            _packing_sample(2, 0, 5),
        ]
    )

    batch = next(iter(loader))

    assert batch["sample_worker_id"].tolist() == [0, 1, 2]
    assert batch["sample_index"].tolist() == [0, 0, 0]
    assert batch["_num_tokens"] == 95
    assert batch["_num_samples"] == 3
    assert batch["_lookahead_count"] == 2
    assert batch["_buffer_size"] == 2
    assert [sample["sample_index"].item() for sample in loader.buffers[0]] == [
        1,
        2,
    ]


def test_resume_safe_lookahead_requires_worker_positions() -> None:
    sample = _packing_sample(0, 0, 60)
    del sample["sample_worker_id"]
    loader = _TokenPackingDataLoader([sample])

    with pytest.raises(ValueError, match="sample_worker_id"):
        next(iter(loader))


def test_resume_safe_lookahead_preserves_worker_frontiers_across_batches() -> None:
    rng = random.Random(7)
    worker_indices = [0] * 4
    samples: list[dict[str, object]] = []
    expected_by_worker: dict[int, list[int]] = {worker_id: [] for worker_id in range(4)}
    for _ in range(200):
        worker_id = rng.randrange(4)
        index = worker_indices[worker_id]
        worker_indices[worker_id] += 1
        expected_by_worker[worker_id].append(index)
        samples.append(
            _packing_sample(
                worker_id,
                index,
                rng.choice((20, 30, 45, 60, 75)),
            )
        )

    loader = _TokenPackingDataLoader(samples, lookahead_limit=10)
    observed_by_worker: dict[int, list[int]] = {
        worker_id: [] for worker_id in range(4)
    }
    for batch in loader:
        for worker_id, index in zip(
            batch["sample_worker_id"].tolist(),
            batch["sample_index"].tolist(),
            strict=True,
        ):
            observed_by_worker[worker_id].append(index)
        for buffered in loader.buffers[0]:
            worker_id = int(buffered["sample_worker_id"].item())
            index = int(buffered["sample_index"].item())
            delivered = observed_by_worker[worker_id]
            assert not delivered or max(delivered) < index

    assert observed_by_worker == expected_by_worker


@pytest.mark.parametrize("topology", ({"world_size": 4}, {"rank": 0}))
def test_explicit_topology_requires_world_size_and_rank_together(
    topology: dict[str, int],
) -> None:
    datasets, _, _ = _datasets()

    with pytest.raises(
        AssertionError,
        match="world_size and rank must both be provided or both omitted",
    ):
        RankPartitionedDataLoader(
            datasets=datasets,
            batch_size=1,
            num_workers=0,
            **topology,
        )


@pytest.mark.parametrize(
    ("world_size", "rank", "message"),
    (
        (0, 0, "world_size must be at least 1, got 0"),
        (4, -1, "rank must satisfy 0 <= rank < world_size"),
        (4, 4, "rank must satisfy 0 <= rank < world_size"),
    ),
)
def test_explicit_topology_validates_rank_bounds(
    world_size: int,
    rank: int,
    message: str,
) -> None:
    datasets, _, _ = _datasets()

    with pytest.raises(ValueError, match=message):
        RankPartitionedDataLoader(
            datasets=datasets,
            world_size=world_size,
            rank=rank,
            batch_size=1,
            num_workers=0,
        )


def test_omitted_topology_uses_distributed_world_unchanged() -> None:
    datasets, video, _ = _datasets()
    with (
        mock.patch.object(
            torch.distributed, "get_world_size", return_value=4
        ) as get_world_size,
        mock.patch.object(torch.distributed, "get_rank", return_value=1) as get_rank,
    ):
        loader = RankPartitionedDataLoader(
            datasets=datasets,
            batch_size=1,
            num_workers=0,
        )

    get_world_size.assert_called_once_with()
    get_rank.assert_called_once_with()
    assert loader.dataset_name == "video"
    assert loader.dataset is video
    assert video.shard_world_size == 3
    assert video.shard_rank == 1
    assert video.shard_id == 0
