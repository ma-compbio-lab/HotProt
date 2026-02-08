from typing import override

import lightning.pytorch as L
from lightning.pytorch.cli import LightningCLI, LightningArgumentParser
from lightning.pytorch.cli import SaveConfigCallback
from lightning.pytorch.loggers.logger import Logger


class LoggerSaveConfigCallback(SaveConfigCallback):
    @override
    def save_config(
            self,
            trainer: L.Trainer,
            pl_module: L.LightningModule,
            stage: str,
    ) -> None:
        if isinstance(trainer.logger, Logger):
            config = self.parser.dump(self.config, skip_none=False)  # Required for proper reproducibility
            trainer.logger.log_hyperparams({"cli_config": config})


class MyLightningCLI(LightningCLI):
    @override
    def add_arguments_to_parser(self, parser: LightningArgumentParser):
        # ----------------------------
        # Experiment -> DataModule
        # ----------------------------
        parser.link_arguments(
            source=f"seed_everything",
            target=f"data.init_args.data_cfg.seed",
            apply_on="parse",
        )

        # ----------------------------
        # DataModule -> backbone model
        # ----------------------------
        for arg in [
            "vocab_size",
        ]:
            parser.link_arguments(
                source=f"data.{arg}",
                target=f"model.init_args.backbone.init_args.{arg}",
                apply_on="instantiate",
            )

        for arg in [
            "use_atac", "use_control",
        ]:
            parser.link_arguments(
                source=f"data.init_args.data_cfg.{arg}",
                target=f"model.init_args.backbone.init_args.{arg}",
                apply_on="parse",
            )

        # ----------------------------
        # DataModule -> LightingModule
        # ----------------------------
        for arg in [
            "context_len",
        ]:
            parser.link_arguments(
                source=f"data.init_args.data_cfg.{arg}",
                target=f"model.init_args.task_cfg.{arg}",
                apply_on="parse",
            )


def main() -> LightningCLI:
    # Turn on omegaconf to enable variable interpolation
    cli = MyLightningCLI(
        parser_kwargs={"parser_mode": "omegaconf"},
        save_config_callback=LoggerSaveConfigCallback,
    )
    return cli


if __name__ == "__main__":
    _ = main()
