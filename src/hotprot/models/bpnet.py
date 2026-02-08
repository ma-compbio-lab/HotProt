from typing import final

import torch
import torch.nn.functional as F
from torch import nn

from hotprot.datatypes.data import CollatedSeqDatasetBatch
from hotprot.utils.data import adjust_dim


@final
class BPNet(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            num_conv_blocks: int,
            use_atac: bool,
            use_control: bool,
    ):
        super().__init__()
        self.in_channels = vocab_size + (1 if use_atac else 0)
        self.use_control = use_control

        # Body of BPNet
        self.conv1 = nn.Conv1d(in_channels=self.in_channels, out_channels=64, kernel_size=25, padding='same')
        self.conv_blocks = nn.ModuleList([nn.Conv1d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding="same",
            dilation=2 ** i,  # pyright: ignore[reportAny]
        ) for i in range(1, num_conv_blocks + 1)])

        self.profile_layer = nn.ConvTranspose1d(64, 1, kernel_size=25, padding=12)
        self.control_conv = nn.Conv1d(2, 1, kernel_size=1) if use_control else None

    def forward(
            self,
            # x,
            # control=None,
            batch: CollatedSeqDatasetBatch,
    ):
        x = batch["features"]

        x = adjust_dim(x, self.in_channels)

        # First conv layer (conv1)
        x = F.relu(self.conv1(x))  # pyright: ignore[reportAny]

        # Residual dilated conv blocks
        for conv in self.conv_blocks:
            residual = x
            x = F.relu(conv(x))  # pyright: ignore[reportAny]
            x = x + residual

        # Profile shape head (deconvolution)
        x: torch.Tensor = self.profile_layer(x)  # (batch_size, 1, 1000)  # pyright: ignore[reportAny]

        if self.use_control:
            assert self.control_conv is not None
            if "control" not in batch:
                raise ValueError("use_control is True but control input is not in batch.")
            control = batch["control"]
            control = adjust_dim(control, 1)
            x = self.control_conv(torch.cat([x, control], dim=1))  # pyright: ignore[reportAny]

        return x.transpose(-1, -2).squeeze(-1)
