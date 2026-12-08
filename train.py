"""Train (fine-tune) a ChangeFlow model, then evaluate it on the test set with eval.py.

  python train.py -c configs/base.yaml --data.dataset sysu --data.data_path <hdf5 root>
  python train.py -c configs/scd.yaml --data.data_path <hdf5 root>

To evaluate an existing checkpoint without training, use eval.py.
"""

import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint

from configs.config_parser import get_parser
from eval import build_datamodule, build_framework, build_wandb_logger, evaluate, prepare_run


def train(framework, datamodule, config, wandb_logger=None):
    has_cuda = torch.cuda.is_available()

    callbacks = []
    if config.train.ckpt:
        callbacks.append(
            ModelCheckpoint(
                dirpath=f"checkpoints/{config.config_tag}_{config.data.dataset}",
                filename=f"weights_{config.seed}",
                save_weights_only=True,
                verbose=True,
            )
        )

    trainer = Trainer(
        max_steps=config.train.steps if config.train.steps > 0 else -1,
        max_epochs=config.train.epochs if config.train.epochs > 0 else None,
        val_check_interval=config.train.val_freq if config.train.steps > 0 else None,
        check_val_every_n_epoch=None if config.train.steps > 0 else config.train.val_freq,
        logger=None if config.dev else wandb_logger,
        devices=config.devices if has_cuda else "auto",
        enable_checkpointing=config.train.ckpt,
        precision=None,
        fast_dev_run=config.dev,
        callbacks=callbacks,
        gradient_clip_val=config.train.grad_clip_val,
        gradient_clip_algorithm="norm",
        log_every_n_steps=24,
        accumulate_grad_batches=config.train.accumulate_grad_batches,
    )

    print(f"Starting finetune for {framework.exp_name}")
    trainer.fit(model=framework, datamodule=datamodule)


def main(config):
    seed_everything(config.seed)

    datamodule = build_datamodule(config)
    framework = build_framework(config)
    prepare_run(framework, config)
    wandb_logger = build_wandb_logger(config, framework.exp_name)

    torch.set_float32_matmul_precision("high")

    if config.train.epochs != 0:
        train(framework, datamodule, config, wandb_logger)
    evaluate(framework, datamodule, config, wandb_logger)


if __name__ == "__main__":
    import faulthandler

    faulthandler.enable()
    main(get_parser().parse_args())
