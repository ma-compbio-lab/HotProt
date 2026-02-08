from typing import NotRequired, TypedDict

import torch


class DatasetSplits(TypedDict):
    train: list[int]
    val: list[int]
    test: list[int]


class SeqDatasetItem(TypedDict):
    features: torch.Tensor
    profile: NotRequired[torch.Tensor]
    control: NotRequired[torch.Tensor]
    peak_id: int
    peak_start: int
    peak_end: int
    start: int
    end: int
    chr: NotRequired[str]


class CollatedSeqDatasetBatch(TypedDict):
    features: torch.Tensor
    profile: NotRequired[torch.Tensor]
    control: NotRequired[torch.Tensor]
    peak_id: torch.Tensor
    peak_start: torch.Tensor
    peak_end: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor
