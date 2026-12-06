# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the static-bin micro-batch fill log (``[tpu_pack]``, ``log_micro_batch_fill``)."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData

from verl.utils import tensordict_utils as tu
from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import log_micro_batch_fill


def _nested_batch(lengths: list[int]) -> TensorDict:
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    tokens = torch.arange(int(offsets[-1]), dtype=torch.int64)
    return TensorDict(
        {"input_ids": torch.nested.nested_tensor_from_jagged(tokens, offsets)},
        batch_size=[len(lengths)],
    )


def test_log_micro_batch_fill_local_tokens(capsys):
    fill = log_micro_batch_fill(
        _nested_batch([100, 50, 30]), num_micro_batches=2, static_len=128, dp_group=None, tag="t"
    )
    assert fill == pytest.approx(180 / 256)
    out = capsys.readouterr().out
    assert out.startswith("[tpu_pack] t ")
    assert "micro_batches/rank=2" in out and "real_tokens=180" in out and "fill=0.703" in out


def test_log_micro_batch_fill_uses_global_token_num():
    data = _nested_batch([100, 50, 30])
    # As the actor worker stores it (engine_workers.train_mini_batch): NonTensorData of all DP ranks' lengths.
    tu.assign_non_tensor(data, global_token_num=NonTensorData([100, 50, 30, 200]))
    assert log_micro_batch_fill(data, 2, 128, None) == pytest.approx(380 / 256)


def test_log_micro_batch_fill_skips_without_row_length(capsys):
    assert log_micro_batch_fill(_nested_batch([10, 20]), 1, 0, None) is None
    assert capsys.readouterr().out == ""


def test_sort_micro_batches_by_tokens_fullest_first():
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import sort_micro_batches_by_tokens

    mbs = [_nested_batch([5]), _nested_batch([30, 10]), _nested_batch([20])]
    sorted_mbs, sorted_idx = sort_micro_batches_by_tokens(mbs, [[0], [1, 2], [3]])
    assert [int(mb["input_ids"].values().numel()) for mb in sorted_mbs] == [40, 20, 5]
    assert sorted_idx == [[1, 2], [3], [0]]
    _, none_idx = sort_micro_batches_by_tokens(mbs, None)
    assert none_idx is None


def test_assign_tier_bin_slots_marks_small_tiers(capsys):
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
        assign_tier_bin_slots,
        bin_slot_permutation,
        resolve_static_micro_batch_len,
    )

    full, small = _nested_batch([40, 20]), _nested_batch([10, 6])
    tu.assign_non_tensor_data(full, "tpu_padded_seq_len", 64)
    tu.assign_non_tensor_data(small, "tpu_padded_seq_len", 32)
    assert assign_tier_bin_slots([full, small], 64, tag="t") == [64, 32]
    assert "[tpu_pack] t tiers=[64, 32] bin_slot_len=64" in capsys.readouterr().out
    assert int(tu.get_non_tensor_data(data=full, key="mb_bin_slot_len", default=0) or 0) == 0
    assert int(tu.get_non_tensor_data(data=small, key="mb_bin_slot_len", default=0)) == 32
    # The tier-sized single bin holds every sequence of the micro-batch.
    slot_src, contig_src, _ = bin_slot_permutation(small["input_ids"].offsets(), padded_len=32, bin_len=32)
    assert torch.equal(slot_src[contig_src], torch.arange(32))
    assert resolve_static_micro_batch_len(16, 8, static_lens=[32, 64]) == 32
    assert resolve_static_micro_batch_len(40, 8, static_lens=[32, 64]) == 64
