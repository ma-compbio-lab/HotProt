"""
Note thread- and process-safety for pyfaidx and pyBigWig
"""

import pdb
from pathlib import Path
from typing import Literal, final, override

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from hotprot.datatypes.data import SeqDatasetItem
from hotprot.utils.data import calc_avg_signal_from_bw_paths, get_split_indices, TOKENIZER, read_genome

COMPLEMENT_TRANSLATE = str.maketrans("ACGT", "TGCA")


@final
class SeqDataset(Dataset[SeqDatasetItem]):
    vocab_size: int = 5

    def __init__(
            self,
            seed: int,
            split_dir: str | Path,
            context_len: int,
            held_out_chrs: list[str],
            train_ratio: float,
            bed_path: str,
            bed_columns: list[str],
            profile_paths: list[str] | None,
            control_paths: list[str] | None,
            atac_paths: list[str] | None,
            use_control: bool,
            use_atac: bool,
            genome_path: str,
            chr_to_refseq: dict[str, str],
            split: Literal['train', 'val', 'test', 'all'],
            jitter_max: int,
            reverse_complement_p: float,
            return_chr: bool,
    ):
        super().__init__()
        if use_control and (control_paths is None or len(control_paths) == 0):
            raise ValueError("'control_paths' must be a non-empty list when 'use_control' is True.")
        if use_atac and (atac_paths is None or len(atac_paths) == 0):
            raise ValueError("'atac_paths' must be a non-empty list when 'use_atac' is True.")
        if split not in ("train", "val", "test", "all"):
            raise ValueError("'split' must be one of 'train', 'val', 'test', or 'all'.")

        self.use_control = use_control
        self.use_atac = use_atac

        self.context_len = context_len

        self.bed = pd.read_csv(bed_path, delimiter="\t", header=None)
        if self.bed.shape[1] != len(bed_columns):
            raise ValueError(f"Bed file must have {len(bed_columns)} columns.")
        self.bed.columns = bed_columns

        self.genome_path = genome_path
        self.chr_to_refseq = chr_to_refseq

        chr_to_fasta = read_genome(
            genome_path=self.genome_path,
            chr_to_refseq=self.chr_to_refseq,
        )
        self.chr_lengths = {k: len(v) for k, v in chr_to_fasta.items()}

        split_ids = get_split_indices(
            split_dir=split_dir,
            bed=self.bed,
            held_out_chrs=held_out_chrs,
            train_ratio=train_ratio,
            context_len=context_len,
            chr_lengths=self.chr_lengths,
            seed=seed,
        )

        if split == 'all':
            self.peak_ids = sorted(split_ids["train"] + split_ids["val"] + split_ids["test"])
        else:
            self.peak_ids = sorted(split_ids[split])

        # self.profile_bws = register_cache(
        #     key=' '.join(profile_paths),
        #     callback=lambda: read_bw(profile_paths),
        # ) if profile_paths is not None else None
        # self.control_bws = register_cache(
        #     key=' '.join(control_paths),
        #     callback=lambda: read_bw(control_paths),
        # ) if use_control and control_paths is not None else None
        # self.atac_bws = register_cache(
        #     key=' '.join(atac_paths),
        #     callback=lambda: read_bw(atac_paths),
        # ) if use_atac and atac_paths is not None else None

        self.profile_paths = profile_paths
        self.control_paths = control_paths
        self.atac_paths = atac_paths

        self.jitter_max = jitter_max
        self.reverse_complement_p = reverse_complement_p

        self.return_chr = return_chr

    def __len__(self):
        return len(self.peak_ids)

    @override
    def __getitem__(self, idx: int) -> SeqDatasetItem:
        peak_id = self.peak_ids[idx]
        peak = self.bed.iloc[peak_id]

        peak_start = int(peak['start'])
        peak_end = int(peak['end'])
        chr_name = str(peak['chr'])

        chr_to_fasta = read_genome(
            genome_path=self.genome_path,
            chr_to_refseq=self.chr_to_refseq,
        )
        chr_seq = chr_to_fasta[chr_name]

        mid = (peak_start + peak_end) // 2
        start = max(mid - self.context_len // 2, 0)
        end = min(mid + self.context_len // 2, len(chr_seq))

        if self.jitter_max > 0:
            jitter = np.random.randint(-self.jitter_max, self.jitter_max)

            max_space = (-start, self.chr_lengths[chr_name] - end)
            if jitter < max_space[0]:
                jitter = max_space[0]
            elif jitter > max_space[1]:
                jitter = max_space[1]

            start = start + jitter
            end = end + jitter

        assert end - start == self.context_len

        seq = str(chr_seq[start:end]).strip().upper()

        profile = None
        if self.profile_paths is not None:
            profile = calc_avg_signal_from_bw_paths(chr_name, start, end, self.profile_paths)

        control = None
        if self.use_control and self.control_paths is not None:
            control = calc_avg_signal_from_bw_paths(chr_name, start, end, self.control_paths)

        atac = None
        if self.use_atac and self.atac_paths is not None:
            atac = calc_avg_signal_from_bw_paths(chr_name, start, end, self.atac_paths).reshape(-1, 1)

        if self.reverse_complement_p > 0 and np.random.rand() < self.reverse_complement_p:
            seq = seq[::-1].translate(COMPLEMENT_TRANSLATE)
            if profile is not None:
                profile = profile[::-1].copy()
            if control is not None:
                control = control[::-1].copy()
            if atac is not None:
                atac = atac[::-1].copy()

        one_hot = F.one_hot(torch.LongTensor([TOKENIZER[x] for x in seq]), num_classes=self.vocab_size).float()
        features = one_hot if atac is None else torch.cat([one_hot, torch.FloatTensor(atac)], dim=-1)

        data: SeqDatasetItem = {
            "features": torch.FloatTensor(features),
            "peak_id": peak_id,
            "peak_start": peak_start,
            "peak_end": peak_end,
            "start": start,
            "end": end,
        }
        if profile is not None:
            data["profile"] = torch.FloatTensor(profile)
        if control is not None:
            data["control"] = torch.FloatTensor(control)
        if self.return_chr:
            data["chr"] = chr_name

        return data


def test():
    import yaml
    from torch.utils.data import DataLoader

    assay_cfg = yaml.safe_load(Path("configs/assay/disp_seq_sknmc.yaml").read_text())["data"]["init_args"]["data_cfg"]
    genome_cfg = yaml.safe_load(Path("configs/genome/hg19.yaml").read_text())["data"]["init_args"]["data_cfg"]
    ds = SeqDataset(
        seed=0,
        split_dir=assay_cfg["split_dir"],
        context_len=assay_cfg["context_len"],
        held_out_chrs=assay_cfg["held_out_chrs"],
        train_ratio=assay_cfg["train_ratio"],
        bed_path=assay_cfg["bed_path"],
        bed_columns=assay_cfg["bed_columns"],
        profile_paths=assay_cfg["profile_paths"],
        control_paths=assay_cfg["control_paths"],
        atac_paths=assay_cfg["atac_paths"],
        use_control=True,
        use_atac=True,
        genome_path=genome_cfg["genome_path"],
        chr_to_refseq=genome_cfg["chr_to_refseq"],
        split="train",
        jitter_max=1000,
        reverse_complement_p=0.2,
        return_chr=False,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
    batch = next(iter(loader))

    pdb.set_trace()


if __name__ == "__main__":
    test()
