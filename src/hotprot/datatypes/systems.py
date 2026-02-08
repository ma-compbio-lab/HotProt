from typing import TypedDict

import torch


class SystemEvaluationMetrics(TypedDict):
    loss_profile: torch.Tensor
    pcc: float
