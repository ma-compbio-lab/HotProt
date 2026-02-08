from dataclasses import dataclass


@dataclass
class RawDataConfig:
    cell_type: str

    seed: int
    split_dir: str
    context_len: int
    held_out_chrs: list[str]
    train_ratio: float
    bed_path: str
    bed_columns: list[str]
    profile_paths: list[str]
    control_paths: list[str] | None
    atac_paths: list[str] | None
    use_control: bool
    use_atac: bool
    genome_path: str
    chr_to_refseq: dict[str, str]
    jitter_max: int
    reverse_complement_p: float

    batch_size: int
    num_workers: int
    pin_memory: bool


@dataclass
class ModelDevConfig:
    seed: int

    use_atac: bool
    use_control: bool

    backend_model_module: str
    backend_model_class: str
    linear_upsample: bool | None
    dropout_p: float | None

    n_epochs: int
    lr: float
    bs: int

    jitter_max: int
    reverse_complement_p: float

    reg_loss_weight: float


@dataclass
class SeqToProfileTaskConfig:
    context_len: int

    lr: float
    use_prior: bool
    reg_loss_weight: float


@dataclass
class ExpConfig:
    raw_data: RawDataConfig
    model_dev: ModelDevConfig
