import lightning as L
from huggingface_hub import PyTorchModelHubMixin
from torch.optim import AdamW

from models.common.muon import Muon

from torch.optim.lr_scheduler import (
    MultiStepLR,
    CosineAnnealingWarmRestarts,
    SequentialLR,
    LinearLR,
    PolynomialLR,
    ExponentialLR,
)
from torchmetrics import MetricCollection

from models.common.ckpt_compat import remap_hf_keys

from models.modules import (
    build_encoder,
    build_diff,
    build_decoder,
    build_out_proc,
    build_pre_diff,
)


class Framework(
    L.LightningModule,
    PyTorchModelHubMixin,
    docs_url="https://blaz-r.github.io/changeflow_cd/",
    paper_url="https://arxiv.org/abs/2605.15375",
    repo_url="https://github.com/blaz-r/changeflow",  # shown as "Code:" in the model card
    tags=["change-detection", "remote-sensing"],
):
    pretraining = None  # setup in subclass

    def __init__(
        self,
        config_namespace,
        config,  # to save in wandb
    ):
        super().__init__()
        self.config = config_namespace
        self.metrics: MetricCollection

        # make dec and get dims & strides
        self.enc = build_encoder(
            config_namespace, logger=None, pretraining=self.pretraining
        )
        dims = self.enc.get_out_dims()
        strides = self.enc.get_strides()
        resolutions = [int(self.config.data.img_size / s) for s in strides]

        self.pre_diff = build_pre_diff(
            config_namespace,
            dims=dims,
            resolutions=resolutions,
            pretraining=self.pretraining,
            enc=self.enc,
        )

        # get diff and adjust channel dims
        self.diff = build_diff(
            config_namespace,
            dims=dims,
            resolutions=resolutions,
            pretraining=self.pretraining,
            enc=self.enc,
        )
        dims = self.diff.adjust_dims(dims)
        # prepare decoder
        self.dec = build_decoder(
            config_namespace,
            input_sizes=dims,
            encoder_strides=strides,
            pretraining=self.pretraining,
            enc=self.enc,
        )

        self.in_proc = None
        self.out_proc = build_out_proc(config_namespace, pretraining=self.pretraining)

        self.res_path = None
        self.exp_name = None

        # weights saved with another transformers version nest the HF backbone differently,
        # remap on every load (lightning ckpt and from_pretrained alike)
        self.register_load_state_dict_pre_hook(self._remap_hf_keys)

        self.save_hyperparameters(
            ignore=["bin_metrics", "sem_metrics", "module_list", "config_namespace"]
        )

    def _remap_hf_keys(self, _, state_dict, prefix, *args):
        if prefix == "":
            remapped = remap_hf_keys(dict(state_dict), self)
            state_dict.clear()
            state_dict.update(remapped)

    def generate_exp_name(self):
        """Return experiment name"""
        config = self.config
        self.exp_name = (
            f"{config.config_tag}_{config.tag}_{config.data.dataset}"
            + f"_[{self.enc.name}_{self.diff.name}_{self.dec.name}]"
        )
        if self.pre_diff is not None:
            self.exp_name += f"({self.pre_diff.name})"
        if self.out_proc is not None:
            self.exp_name += f"({self.out_proc.name})"
        return self.exp_name

    def build_loss(self):
        raise NotImplementedError

    def configure_optimizers(self):
        params = []
        missing = []
        for name in [
            "in_proc",
            "enc",
            "pre_diff",
            "diff",
            "dec",
            "out_proc",
            "strategy",
        ]:
            module = getattr(self, name, None)
            if module:
                params += module.get_parameters(pretraining=self.pretraining)
            else:
                missing.append(name)

        print(f"Following modules not used: {missing}")

        if self.pretraining:
            config = self.config.pretrain
        else:
            config = self.config.train

        if config.muon:
            optimizer = Muon(
                params,
                lr=config.base_lr,
                weight_decay=config.weight_decay,
                algo=config.muon,
            )
        else:
            optimizer = AdamW(
                params,
                lr=config.base_lr,
                weight_decay=config.weight_decay,
            )

        if config.steps > 0:
            steps = config.steps
            step_type = "step"
            assert (
                config.epochs == -1
            ), "Training steps provided but epochs is non negative number. Check correctness."
        else:
            steps = config.epochs
            step_type = "epoch"
            assert (
                config.steps == -1
            ), "Training epochs provided but steps is non negative number. Check correctness."

        lr_scheduler = self.get_scheduler(optimizer, config, steps)

        if lr_scheduler is None:
            return optimizer

        lr_scheduler = {
            "scheduler": lr_scheduler,
            "interval": step_type,
            "frequency": 1,
        }

        return [optimizer], [lr_scheduler]

    def get_scheduler(self, optimizer, config, steps):
        if config.lr_scheduler.type == "none":
            print("Lr scheduler not used")
            return None
        elif config.lr_scheduler.type == "multistep":
            assert config.lr_scheduler.gamma
            steps = [int(0.8 * steps), int(0.9 * steps)]
            print(f"Using multistep LR with steps{steps}")
            return MultiStepLR(
                optimizer,
                milestones=steps,
                gamma=config.lr_scheduler.gamma,
            )
        elif config.lr_scheduler.type == "cosine":
            assert config.lr_scheduler.ratio_t0
            # if ratio_t0 = 1 -> cosine annealing no restart
            t0 = int(config.lr_scheduler.ratio_t0 * steps)
            print(f"Using cosine scheduler with T0={t0}")
            factor = config.lr_scheduler.get("factor")
            if factor is None:
                factor = 1e-3
            min_lr = config.base_lr * factor
            return CosineAnnealingWarmRestarts(
                optimizer,
                T_0=t0,
                eta_min=min_lr,
            )
        elif config.lr_scheduler.type == "linear":
            factor = config.lr_scheduler.get("factor")
            if factor is None:
                factor = 1e-3
            # from base to base * 0.1e-3
            return LinearLR(
                optimizer, start_factor=1, end_factor=factor, total_iters=steps
            )
        elif config.lr_scheduler.type == "poly":
            assert config.lr_scheduler.gamma  # power in this case
            return PolynomialLR(
                optimizer, power=config.lr_scheduler.gamma, total_iters=steps
            )
        elif config.lr_scheduler.type == "exp":
            assert config.lr_scheduler.gamma
            return ExponentialLR(optimizer, gamma=config.lr_scheduler.gamma)
        elif config.lr_scheduler.type == "cosine_warmup":
            assert config.lr_scheduler.ratio_t0
            assert config.lr_scheduler.warmup_epoch_ratio
            assert config.lr_scheduler.warmup_lr_ratio
            factor = config.lr_scheduler.warmup_lr_ratio
            min_lr = config.base_lr * factor
            warmup_epochs = int(config.lr_scheduler.warmup_epoch_ratio * steps)

            # if ratio_t0 = 1 -> cosine annealing no restart
            t0 = int(config.lr_scheduler.ratio_t0 * steps)
            print(
                f"Using cosine scheduler with T0={t0} and {warmup_epochs} epoch warmup"
            )

            # adjust for warmup:
            t0 -= warmup_epochs

            # start from lr * factor and move towards base lr for 'warmup_ratio * epoch' epochs
            warmup = LinearLR(
                optimizer, start_factor=factor, end_factor=1, total_iters=warmup_epochs
            )
            cosine_lr_scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=t0,
                eta_min=min_lr,
            )
            return SequentialLR(
                optimizer, [warmup, cosine_lr_scheduler], milestones=[warmup_epochs]
            )
        elif config.lr_scheduler.type == "multistep_warmup":
            assert config.lr_scheduler.gamma
            assert config.lr_scheduler.warmup_epoch_ratio
            assert config.lr_scheduler.warmup_lr_ratio
            steps = [int(0.8 * steps), int(0.9 * steps)]
            factor = config.lr_scheduler.warmup_lr_ratio
            warmup_epochs = int(config.lr_scheduler.warmup_epoch_ratio * steps)
            print(
                f"Using multistep LR with steps {steps} and {warmup_epochs} epoch warmup"
            )

            # adjust for warmup
            steps = [s - warmup_epochs for s in steps]

            # start from lr * factor and move towards base lr for 'warmup_ratio * epoch' epochs
            warmup = LinearLR(
                optimizer, start_factor=factor, end_factor=1, total_iters=warmup_epochs
            )
            multistep = MultiStepLR(
                optimizer,
                milestones=steps,
                gamma=config.lr_scheduler.gamma,
            )
            return SequentialLR(
                optimizer, [warmup, multistep], milestones=[warmup_epochs]
            )
        else:
            raise ValueError(f"Unknown lr scheduler {config.lr_scheduler.type}")
