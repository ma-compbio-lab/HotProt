from typing import final, override

import torch
from lightning.pytorch import LightningDataModule

from hotprot.data.datasets import SeqDataset
from hotprot.datatypes.configs import RawDataConfig


@final
class SeqDataModule(LightningDataModule):
    def __init__(
            self,
            data_cfg: RawDataConfig,
    ):
        super().__init__()

        self.save_hyperparameters()
        self.data_cfg = data_cfg

        self.train_set: SeqDataset | None = None
        self.val_set: SeqDataset | None = None
        self.test_set: SeqDataset | None = None

    @override
    def setup(self, stage: str):
        if stage == "fit":
            self.train_set = SeqDataset(
                seed=self.data_cfg.seed,
                split_dir=self.data_cfg.split_dir,
                context_len=self.data_cfg.context_len,
                held_out_chrs=self.data_cfg.held_out_chrs,
                train_ratio=self.data_cfg.train_ratio,
                bed_path=self.data_cfg.bed_path,
                bed_columns=self.data_cfg.bed_columns,
                profile_paths=self.data_cfg.profile_paths,
                control_paths=self.data_cfg.control_paths,
                atac_paths=self.data_cfg.atac_paths,
                use_control=self.data_cfg.use_control,
                use_atac=self.data_cfg.use_atac,
                genome_path=self.data_cfg.genome_path,
                chr_to_refseq=self.data_cfg.chr_to_refseq,
                split="train",
                jitter_max=self.data_cfg.jitter_max,
                reverse_complement_p=self.data_cfg.reverse_complement_p,
                return_chr=False,
            )
            self.val_set = SeqDataset(
                seed=self.data_cfg.seed,
                split_dir=self.data_cfg.split_dir,
                context_len=self.data_cfg.context_len,
                held_out_chrs=self.data_cfg.held_out_chrs,
                train_ratio=self.data_cfg.train_ratio,
                bed_path=self.data_cfg.bed_path,
                bed_columns=self.data_cfg.bed_columns,
                profile_paths=self.data_cfg.profile_paths,
                control_paths=self.data_cfg.control_paths,
                atac_paths=self.data_cfg.atac_paths,
                use_control=self.data_cfg.use_control,
                use_atac=self.data_cfg.use_atac,
                genome_path=self.data_cfg.genome_path,
                chr_to_refseq=self.data_cfg.chr_to_refseq,
                split="val",
                jitter_max=0,
                reverse_complement_p=0,
                return_chr=False,
            )
        elif stage == "test":
            self.test_set = SeqDataset(
                seed=self.data_cfg.seed,
                split_dir=self.data_cfg.split_dir,
                context_len=self.data_cfg.context_len,
                held_out_chrs=self.data_cfg.held_out_chrs,
                train_ratio=self.data_cfg.train_ratio,
                bed_path=self.data_cfg.bed_path,
                bed_columns=self.data_cfg.bed_columns,
                profile_paths=self.data_cfg.profile_paths,
                control_paths=self.data_cfg.control_paths,
                atac_paths=self.data_cfg.atac_paths,
                use_control=self.data_cfg.use_control,
                use_atac=self.data_cfg.use_atac,
                genome_path=self.data_cfg.genome_path,
                chr_to_refseq=self.data_cfg.chr_to_refseq,
                split="test",
                jitter_max=0,
                reverse_complement_p=0,
                return_chr=False,
            )
        elif stage == "predict":
            raise NotImplementedError
        else:
            raise ValueError(f"Unknown stage: {stage}")

    @override
    def train_dataloader(self):
        if self.train_set is None:
            raise ValueError("train_set is not initialized. Did you forget to call setup('fit')?")

        return torch.utils.data.DataLoader(
            self.train_set,
            batch_size=self.data_cfg.batch_size,
            shuffle=True,
            num_workers=self.data_cfg.num_workers,
            pin_memory=self.data_cfg.pin_memory,
            persistent_workers=self.data_cfg.num_workers > 0,
            drop_last=True,
        )

    @override
    def val_dataloader(self):
        if self.val_set is None:
            raise ValueError("val_set is not initialized. Did you forget to call setup('fit')?")

        return torch.utils.data.DataLoader(
            self.val_set,
            batch_size=self.data_cfg.batch_size,
            shuffle=False,
            num_workers=self.data_cfg.num_workers,
            pin_memory=self.data_cfg.pin_memory,
            persistent_workers=self.data_cfg.num_workers > 0,
            drop_last=False,
        )

    @override
    def test_dataloader(self):
        if self.test_set is None:
            raise ValueError("test_set is not initialized. Did you forget to call setup('test')?")

        return torch.utils.data.DataLoader(
            self.test_set,
            batch_size=self.data_cfg.batch_size,
            shuffle=False,
            num_workers=self.data_cfg.num_workers,
            pin_memory=self.data_cfg.pin_memory,
            persistent_workers=self.data_cfg.num_workers > 0,
            drop_last=False,
        )

    @property
    def vocab_size(self) -> int:
        return SeqDataset.vocab_size

    @property
    def cell_type(self) -> str:
        return self.data_cfg.cell_type
