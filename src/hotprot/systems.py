from typing import final, override

import torch
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities.types import OptimizerConfig

from hotprot.datatypes.configs import SeqToProfileTaskConfig
from hotprot.datatypes.data import CollatedSeqDatasetBatch
from hotprot.datatypes.systems import SystemEvaluationMetrics
from hotprot.metrics.profile import profile_logits_to_log_probs, multinomial_log_probs, pearson_corr
from hotprot.metrics.regularization import fourier_att_prior_loss


@final
class SeqToProfileSystem(LightningModule):
    def __init__(
            self,
            task_cfg: SeqToProfileTaskConfig,
            backbone: torch.nn.Module,
    ):
        super().__init__()

        self.save_hyperparameters()

        self.task_cfg = task_cfg
        self.backbone = backbone

    @override
    def forward(
            self,
            batch: CollatedSeqDatasetBatch,
            return_probs: bool = False,
    ) -> torch.Tensor:
        logits: torch.Tensor = self.backbone(batch)  # pyright: ignore[reportAny]

        if return_probs:
            return torch.softmax(logits, dim=-1)
        else:
            return logits

    @override
    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.backbone.parameters(), lr=self.task_cfg.lr)
        return OptimizerConfig(
            optimizer=opt,
        )

    @staticmethod
    def calc_prof_loss(
            logit_pred_profs: torch.Tensor,
            true_profs: torch.Tensor,
    ) -> torch.Tensor:
        true_counts = torch.sum(true_profs, dim=-1)
        log_pred_profs = profile_logits_to_log_probs(logit_pred_profs, axis=-1)
        neg_log_likelihood = -multinomial_log_probs(log_pred_profs, true_counts, true_profs)
        prof_loss = torch.mean(neg_log_likelihood)
        return prof_loss

    def calc_reg_loss(self, input_grads: torch.Tensor) -> torch.Tensor:
        return fourier_att_prior_loss(
            torch.ones(input_grads.size(0)).to(input_grads.device),
            input_grads,
            freq_limit=int(self.task_cfg.context_len / (20 / 3)),
            limit_softness=0.2,
            att_prior_grad_smooth_sigma=3,
        )

    @staticmethod
    def calc_mean_pcc(
            profile_a: torch.Tensor,
            profile_b: torch.Tensor,
    ) -> float:
        return float(pearson_corr(  # pyright: ignore[reportAny]
            profile_a.detach().cpu().numpy(),
            profile_b.cpu().numpy()
        ).mean())

    @override
    def training_step(
            self,
            batch: CollatedSeqDatasetBatch,
            batch_idx: int,
    ) -> torch.Tensor:
        if "profile" not in batch:
            raise ValueError("Profile is not in training batch, cannot compute loss")

        logit_pred_vals: torch.Tensor
        if self.task_cfg.use_prior:
            batch["features"].requires_grad = True
            logit_pred_vals = self(batch, return_probs=False)  # pyright: ignore[reportAny]
            # Compute the gradients of the output with respect to the input
            input_grads, = torch.autograd.grad(
                logit_pred_vals, batch["features"],
                grad_outputs=torch.ones(logit_pred_vals.size()).to(batch["features"].device),
                # Operation on input_grads requires retention of graph, but no need for higher order gradients
                retain_graph=True, create_graph=False,
            )
            input_grads = input_grads * batch["features"]  # Gradient * input
            batch["features"].requires_grad = False  # Reset gradient required
            reg_loss = self.calc_reg_loss(input_grads) * self.task_cfg.reg_loss_weight
            del input_grads
        else:
            logit_pred_vals = self(batch, return_probs=False)  # pyright: ignore[reportAny]
            reg_loss = torch.tensor(0., device=batch["features"].device)

        prof_loss = self.calc_prof_loss(logit_pred_vals, batch["profile"])
        loss = prof_loss + reg_loss

        profile_pred = torch.softmax(logit_pred_vals, dim=-1)
        pcc = self.calc_mean_pcc(profile_pred, batch["profile"])

        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/loss_profile", prof_loss, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/loss_regularization", reg_loss, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/pcc", pcc, on_step=True, on_epoch=True, sync_dist=True)

        return loss

    @override
    def validation_step(
            self,
            batch: CollatedSeqDatasetBatch,
            batch_idx: int,
    ) -> SystemEvaluationMetrics:
        if "profile" not in batch:
            raise ValueError("Profile is not in training batch, cannot compute loss")

        logit_pred_vals: torch.Tensor = self(batch, return_probs=False)  # pyright: ignore[reportAny]
        prof_loss = self.calc_prof_loss(logit_pred_vals, batch["profile"])

        profile_pred = torch.softmax(logit_pred_vals, dim=-1)
        pcc = self.calc_mean_pcc(profile_pred, batch["profile"])

        self.log("val/loss_profile", prof_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/pcc", pcc, on_step=False, on_epoch=True, sync_dist=True)

        return SystemEvaluationMetrics(
            loss_profile=prof_loss,
            pcc=pcc,
        )
