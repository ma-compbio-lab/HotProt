# Adapted from: https://github.com/milesial/Pytorch-UNet/tree/master/unet
from typing import final

import torch
import torch.nn as nn
import torch.nn.functional as F

from hotprot.datatypes.data import CollatedSeqDatasetBatch
from hotprot.utils.data import adjust_dim


@final
class DoubleConv(nn.Module):
    """(Convolution => [BN] => ReLU => Dropout) * 2"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            mid_channels: int | None = None,
            dropout_p: float = 0.1,
    ):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)  # pyright: ignore[reportAny]


@final
class Down(nn.Module):
    """Downscaling with max pooling, then double conv"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            dropout_p: float = 0.1,
    ):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv(in_channels, out_channels, dropout_p=dropout_p)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)  # pyright: ignore[reportAny]


@final
class Up(nn.Module):
    """Up-scaling then double conv"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            dropout_p: float = 0.1,
    ):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="linear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, dropout_p=dropout_p)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)  # pyright: ignore[reportAny]
        # Input is CL
        diff_y = x2.size()[2] - x1.size()[2]
        x1 = F.pad(x1, [diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)  # pyright: ignore[reportAny]


@final
class HotProtModel(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            sampling_path_depth: int,
            use_atac: bool,
            use_control: bool,
            dropout_p: float = 0.1,
    ):
        super().__init__()

        if sampling_path_depth < 4:
            raise ValueError("sampling_path_depth must be at least 4.")

        self.in_channels = vocab_size + (1 if use_atac else 0)
        self.use_control = use_control

        self.inc = nn.Conv1d(self.in_channels, 64, kernel_size=3, padding="same")

        self.down_path = nn.ModuleList(
            [Down(64 * 2 ** i, 128 * 2 ** i, dropout_p) for i in range(3)] +  # 3 # pyright: ignore[reportAny]
            [Down(512, 512, dropout_p) for _ in range(sampling_path_depth - 3)]  # depth - 3
        )
        self.up_path = nn.ModuleList(
            [Up(1024, 512, dropout_p) for _ in range(sampling_path_depth - 4)] +  # depth - 4
            [Up(256 * 2 ** i, 64 * 2 ** i, dropout_p) for i in range(2, -1, -1)] +  # 3 # pyright: ignore[reportAny]
            [Up(128, 64, dropout_p)]  # 1
        )

        self.outc = nn.Conv1d(64, 1, kernel_size=3, padding="same")
        self.control_conv = nn.Conv1d(1 + 1, 1, kernel_size=3, padding="same") if self.use_control else None

    def forward(
            self,
            batch: CollatedSeqDatasetBatch,
    ) -> torch.Tensor:
        x = batch["features"]

        x = adjust_dim(x, self.in_channels)
        x1: torch.Tensor = self.inc(x)  # pyright: ignore[reportAny]
        down_x_list: list[torch.Tensor] = [x1]
        for down in self.down_path:
            down_x_list.append(down(down_x_list[-1]))  # pyright: ignore[reportAny]

        x: torch.Tensor = self.up_path[0](down_x_list[-1], down_x_list[-2])  # pyright: ignore[reportAny]
        for i, up in enumerate(self.up_path[1:]):
            x = up(x, down_x_list[len(down_x_list) - 1 - 2 - i])  # pyright: ignore[reportAny]

        logits: torch.Tensor = self.outc(x)  # pyright: ignore[reportAny]
        if self.use_control:
            assert self.control_conv is not None
            if "control" not in batch:
                raise ValueError("use_control is True but control input is not in batch.")

            control = batch["control"]
            control = adjust_dim(control, 1)
            logits = self.control_conv(torch.cat([logits, control], dim=1))  # pyright: ignore[reportAny]

        return logits.transpose(-1, -2).squeeze(-1)


def test():
    batch_size = 8
    seq_len = 1000
    channels = 5
    use_atac = False
    use_control = True
    sampling_path_depth = 6

    batch = CollatedSeqDatasetBatch(
        features=torch.randn(batch_size, seq_len, channels),
        # control=torch.randn(batch_size, seq_len) if use_control else None,
        peak_id=torch.arange(batch_size),
        peak_start=torch.zeros(batch_size, dtype=torch.long),
        peak_end=torch.zeros(batch_size, dtype=torch.long),
        start=torch.zeros(batch_size, dtype=torch.long),
        end=torch.zeros(batch_size, dtype=torch.long),
    )
    model = HotProtModel(
        vocab_size=channels,
        sampling_path_depth=sampling_path_depth,
        use_atac=use_atac,
        use_control=use_control,
    )
    out: torch.Tensor = model(batch)  # pyright: ignore[reportAny]
    print(out.shape)


if __name__ == "__main__":
    test()
