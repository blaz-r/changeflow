"""Evaluate a ChangeFlow model on a test set.

By default the released weights for `data.dataset` are loaded from the HF Hub (blaz-r/changeflow_<dataset>);
`--ckpt_path` takes another HF repo id, a local export dir, or a local Lightning .ckpt.
For SCD (SECOND) the stage-1 binary maps are downloaded from the SCD repo into `bin_path` when missing.

  python eval.py -c configs/base.yaml --data.dataset sysu --data.data_path <hdf5 root>
  python eval.py -c configs/scd.yaml --data.data_path <hdf5 root>
"""

from pathlib import Path

import pandas as pd
import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryF1Score,
    BinaryRecall,
    BinaryPrecision,
    BinaryJaccardIndex,
    MulticlassJaccardIndex,
    MulticlassF1Score,
)

from configs.config_parser import get_parser
from data.datamodule import CDDataModule
from models.callbacks.sem_visualiser import SemVisualizer
from models.callbacks.visualiser import Visualizer
from models.common.ckpt_compat import remap_hf_keys
from models.common.hf_release import default_hf_repo, ensure_bin_preds
from models.finetune_framework import FinetuneFramework

SEMANTIC_DATASETS = ["second"]


def build_metrics(config):
    bin_metr = {
        "CD-F1": BinaryF1Score(),
        "CD-Recall": BinaryRecall(),
        "CD-Precision": BinaryPrecision(),
        "CD-cIoU": BinaryJaccardIndex(),
    }
    sem_metr = config.data.dataset in SEMANTIC_DATASETS
    if sem_metr:
        bin_metr["CD-mIoU"] = MulticlassJaccardIndex(num_classes=2, average="macro")
        bin_metr["CD-mF1"] = MulticlassF1Score(num_classes=2, average="macro")
    return MetricCollection(bin_metr), sem_metr


def build_framework(config):
    bin_metrics, sem_metrics = build_metrics(config)
    return FinetuneFramework(
        config_namespace=config,
        config=config.as_dict(),
        bin_metrics=bin_metrics,
        sem_metrics=sem_metrics,
    )


def build_datamodule(config):
    return CDDataModule(
        config,
        data_path=config.data.data_path,
        pretrain=False,
        use_hf=config.data.use_hf,
        load_in_mem=config.data.load_in_mem,
    )


def build_wandb_logger(config, run_name):
    if config.wandb_proj in (None, "None") or config.dev:
        return None
    return WandbLogger(project=config.wandb_proj, log_model=False, name=run_name)


def load_framework(config):
    """Model with weights from a local Lightning .ckpt, or from_pretrained (HF repo id or local export dir)."""
    ckpt_path = config.ckpt_path or default_hf_repo(config.data.dataset)
    if Path(ckpt_path).is_file():
        print(f"Loading local checkpoint: {ckpt_path}")
        framework = build_framework(config)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # VAE keys are allowed to be missing (BaseStrategy hook), anything else raises
        framework.load_state_dict(remap_hf_keys(state.get("state_dict", state), framework), strict=True)
        return framework

    print(f"Loading HF checkpoint: {ckpt_path}")
    if config.data.dataset not in Path(ckpt_path).name:
        raise ValueError(f"Checkpoint dataset mismatch: {config.data.dataset} not in {ckpt_path}")
    bin_metrics, sem_metrics = build_metrics(config)
    return FinetuneFramework.from_pretrained(
        ckpt_path,
        config_namespace=config,  # keep the passed config settings (paths, workers, ...)
        bin_metrics=bin_metrics,
        sem_metrics=sem_metrics,
        force_download=config.force_download,
        strict=True,
    )


def prepare_run(framework, config):
    """Set up the results dir; for SCD make sure the stage-1 binary maps are present."""
    framework.generate_and_verify_res_path(Path(config.res_path) / str(config.seed))
    framework.generate_exp_name()
    framework.dump_config()

    # SCD is conditioned on stage-1 binary maps at val / test time (training uses the GT binary map)
    if config.data.dataset in SEMANTIC_DATASETS:
        ensure_bin_preds(framework.strategy.bin_path, force_download=config.force_download)


def evaluate(framework, datamodule, config, wandb_logger=None):
    has_cuda = torch.cuda.is_available()

    callbacks = []
    if config.vis_path:
        if config.data.dataset in SEMANTIC_DATASETS:
            visualizer = SemVisualizer(
                res_path=framework.res_path,
                add_vis_keys=[],
                criterion=BinaryF1Score(zero_division=1),  # only plot samples with F1 < limit
                criterion_limit=1,
            )
        else:
            visualizer = Visualizer(
                res_path=framework.res_path,
                add_vis_keys=[((1, 3), "conf", "Conf")] if config.train.use_conf else [],
                criterion=BinaryF1Score(zero_division=1),  # only plot samples with F1 < limit
                criterion_limit=1,
                th=framework.th,
            )
        callbacks.append(visualizer)

    print(f"Starting eval for {framework.exp_name}")
    test_trainer = Trainer(
        logger=None if config.dev else wandb_logger,
        # single device by default: multi-GPU testing pads the last batch with repeated samples
        devices=([0] if config.devices == "auto" else config.devices) if has_cuda else "auto",
        fast_dev_run=config.dev,
        callbacks=callbacks,
    )
    results = test_trainer.test(model=framework, datamodule=datamodule)
    pd.DataFrame(results).to_csv(framework.res_path / "res.csv", index=False)
    print(f"Results saved to {framework.res_path / 'res.csv'}")
    return results


def main(config):
    seed_everything(config.seed)

    datamodule = build_datamodule(config)
    framework = load_framework(config)
    prepare_run(framework, config)

    torch.set_float32_matmul_precision("high")
    evaluate(framework, datamodule, config, build_wandb_logger(config, framework.exp_name))


if __name__ == "__main__":
    import faulthandler

    faulthandler.enable()
    main(get_parser().parse_args())
