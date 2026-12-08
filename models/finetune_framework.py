import copy
import importlib
from pathlib import Path
from typing import Any

import torch
import yaml
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torchmetrics import MetricCollection


from configs.config_parser import config_from_dict
from models.common.sem_metrics import SCDMetrics
from models.framework import Framework
from models.diff_strat.base import BaseStrategy


def get_strategy_cls(config) -> tuple[BaseStrategy, dict]:
    split = config.train.strategy.class_path.split(".")
    module_path, class_name = ".".join(split[:-1]), split[-1]

    cls: BaseStrategy = getattr(importlib.import_module(module_path), class_name)
    init_args = config.train.strategy.get("init_args", {})
    init_args = {k: v for k, v in init_args.items() if v is not None}
    return cls, init_args


class FinetuneFramework(Framework):
    pretraining = False

    def __init__(
        self,
        config_namespace=None,
        bin_metrics: MetricCollection | None = None,
        sem_metrics: bool = False,
        *args,
        **kwargs,
    ):
        if config_namespace is None:
            # e.g. from_pretrained without a local config: rebuild it from the stored config dict
            config_namespace = config_from_dict(kwargs["config"])
        super().__init__(config_namespace=config_namespace, *args, **kwargs)

        try:
            if hasattr(self.enc.backbone.embeddings, "mask_token"):
                self.enc.backbone.embeddings.mask_token = None
        except:
            pass

        strategy_class, strat_args = get_strategy_cls(config=config_namespace)
        self.strategy = strategy_class(
            config=self.config,
            in_proc=self.in_proc,
            enc=self.enc,
            pre_diff=self.pre_diff,
            diff=self.diff,
            dec=self.dec,
            out_proc=self.out_proc,
            **strat_args,
        )
        # metrics are only needed for val / test loops, not for prediction
        self.bin_val_metrics = bin_metrics
        self.bin_test_metrics = copy.deepcopy(bin_metrics)
        if bin_metrics is not None:
            self.bin_val_metrics.prefix = "val/"
            self.bin_test_metrics.prefix = "test/"

        self.th = strat_args.get("th", 0.5)

        if sem_metrics:
            self.sem_val_metrics = SCDMetrics(num_classes=7)
            self.sem_test_metrics = SCDMetrics(num_classes=7)
            self.sem_val_metrics.prefix = "sem/val/"
            self.sem_test_metrics.prefix = "sem/test/"
        else:
            self.sem_val_metrics: SCDMetrics | None = None
            self.sem_test_metrics: SCDMetrics | None = None

    def generate_and_verify_res_path(self, save_path):
        if self.res_path is None:
            config = self.config
            # omit dataset name and config tag from name, rather have them in path
            res_run_name = f"{config.tag}_{self.strategy.name}_[{self.enc.name}_{self.diff.name}_{self.dec.name}]"

            if self.pre_diff is not None:
                res_run_name += f"({self.pre_diff.name})"
            if self.out_proc is not None:
                res_run_name += f"({self.out_proc.name})"

            res_path = (
                Path(save_path) / config.config_tag / res_run_name / config.data.dataset
            )
            # raise exception if exists in non dev mode
            res_path.mkdir(parents=True, exist_ok=True)

            self.res_path = res_path

        return self.res_path

    def dump_config(self):
        with (self.res_path / "ft_config.yaml").open("w", encoding="utf-8") as f:
            yaml.dump(self.config, f)

    def forward(self, batch) -> Any:
        return self.strategy.predict(batch)

    def training_step(self, batch, *args, **kwargs) -> STEP_OUTPUT:
        del args, kwargs

        loss, loss_terms = self.strategy(batch)

        self.log("loss", loss, prog_bar=True, logger=True)
        self.log_dict(loss_terms, prog_bar=True, logger=True)

        return {"loss": loss}

    def predict_step(self, batch, *args, **kwargs) -> STEP_OUTPUT:
        del args, kwargs

        x = self.strategy.predict(batch)

        return x

    def test_step(self, batch, *args, **kwargs) -> STEP_OUTPUT:
        preds = self.predict_step(batch, *args, **kwargs)
        if isinstance(preds, dict):
            batch = {**batch, **preds}
        else:
            batch["pred"] = preds

        self.bin_test_metrics.update(
            torch.where(batch["pred"] > self.th, 1, 0), torch.where(batch["label"] > 0.5, 1, 0)
        )
        self.log_dict(self.bin_test_metrics, on_epoch=True, prog_bar=True)

        if self.sem_test_metrics is not None and "predA" in batch:
            self.sem_test_metrics.update(
                predsA=batch["predA"],
                predsB=batch["predB"],
                targetA=batch["labelA"],
                targetB=batch["labelB"],
            )
            # self.log_dict(self.sem_test_metrics, on_epoch=True, prog_bar=True)

        return batch

    def validation_step(self, batch, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        try:
            preds = self.predict_step(batch, *args, **kwargs)
            if isinstance(preds, dict):
                batch = {**batch, **preds}
            else:
                batch["pred"] = preds

            results = batch

            self.bin_val_metrics.update(
                torch.where(batch["pred"] > self.th, 1, 0), torch.where(batch["label"] > 0.5, 1, 0)
            )
            self.log_dict(self.bin_val_metrics, on_epoch=True, prog_bar=True)

            if self.sem_val_metrics is not None and "predA" in batch:
                self.sem_val_metrics.update(
                    predsA=batch["predA"],
                    predsB=batch["predB"],
                    targetA=batch["labelA"],
                    targetB=batch["labelB"],
                )
                # self.log_dict(self.sem_val_metrics, on_epoch=True, prog_bar=True)

        except Exception as e:
            # catch only in val, test should always pass
            print(
                f"Error in validation {e}, validation metrics will now be unreliable, rely on test metrics."
            )
            results = None

        return results

    def on_validation_epoch_start(self):
        if self.sem_val_metrics is not None:
            print(">>VAL start confmat sum:", int(self.sem_val_metrics.confmat.sum().item()))

    def on_test_start(self):
        if self.sem_val_metrics is not None:
            print(">>TEST start confmat sum:", int(self.sem_test_metrics.confmat.sum().item()))

    def on_validation_epoch_end(self):
        if self.sem_val_metrics is not None:
            self.log_dict(self.sem_val_metrics.compute(), prog_bar=True, sync_dist=True)
            self.sem_val_metrics.reset()

    def on_test_epoch_end(self):
        if self.sem_test_metrics is not None:
            self.log_dict(self.sem_test_metrics.compute(), prog_bar=True, sync_dist=True)
            self.sem_test_metrics.reset()
