from attr import dataclass
from jsonargparse import ArgumentParser, ActionConfigFile

from models.modules.base import (
    BaseCDEncoder,
    BaseCDDiff,
    BaseCDDecoder,
    BaseCDOutProc,
    BaseCDPreDiff,
)
from models.diff_strat.base import BaseStrategy


def config_from_dict(config: dict):
    """Config namespace from a plain dict (as stored in the HF config.json), same as parsing the yaml."""
    config = {k: v for k, v in config.items() if k != "config"}  # path of the original yaml file
    return get_parser().parse_object(config)


def get_parser(redi=False):
    parser = ArgumentParser("Change oriented remote sensing")
    parser.add_argument(
        "-c",
        "--config",
        action=ActionConfigFile,
        help="Path to a configuration file in json or yaml format.",
    )

    add_arguments(parser)
    add_framework_arguments(parser, redi)

    return parser


@dataclass
class SchedulerArgs:
    type: str
    gamma: float = None
    ratio_t0: float = None
    warmup_epoch_ratio: float = None
    warmup_lr_ratio: float = None
    factor: float = None


@dataclass
class TrainArgs:
    epochs: int
    val_freq: int
    base_lr: float
    weight_decay: float
    layer_decay: float
    lr_scheduler: SchedulerArgs
    loss: list[str]
    transforms: list[dict]
    steps: int = -1
    ckpt: bool = False
    grad_clip_val: float = None
    use_conf: bool = False
    strategy: BaseStrategy = None
    stable_adamw: bool = False
    muon: str = None
    accumulate_grad_batches: int = 1


@dataclass
class DataArgs:
    dataset: str
    pretrain_dataset: str | list[str]
    img_size: int
    num_workers: int
    batch_size: int
    pin_memory: bool
    all_pairs: bool = False
    unch_only: bool = False
    ratio: float = None
    val_batch_size: int = None
    data_path: str = "./datasets"
    use_hf: bool = True  # HF Hub when the dataset is there, otherwise hdf5
    load_in_mem: str | None = "hdf5"


@dataclass
class ReDi:
    mask_patch_size: list[int]
    mask_ratio: list[float]
    mask_target: str
    loss_target: str
    rec_w: float


def add_arguments(parser: ArgumentParser):
    """
    Add cli only args, used for various small tweaks.

    Args:
        parser: parser object
    """
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--devices", default="auto", help="devices")
    parser.add_argument("--tag", type=str, default="", help="tag of experiment")
    parser.add_argument("--config_tag", type=str, help="tag of config file used")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="HF model id or local checkpoint path (eval.py default: the released HF model for data.dataset)",
    )
    parser.add_argument(
        "--force_download",
        action="store_true",
        help="Re-download HF weights and SCD stage-1 binary maps even if cached / present",
    )
    parser.add_argument(
        "--res_path", type=str, default="./results", help="where results are saved"
    )
    parser.add_argument("--dev", help="dev run", action="store_true")
    parser.add_argument(
        "--wandb_proj",
        type=str,
        default=None,
        help="wandb project name, None disables wandb logging",
    )
    parser.add_argument(
        "--vis_path",
        default=None,
        help="Visualise predicted masks into the results dir.",
    )


def add_framework_arguments(parser: ArgumentParser, redi):
    parser.add_subclass_arguments(
        BaseCDEncoder,
        "encoder",
        required=True,
        skip={"config", "logger", "pretraining"},
    )
    parser.add_subclass_arguments(
        BaseCDDiff, "diff", required=True, skip={"dims", "resolutions", "pretraining"}
    )
    parser.add_subclass_arguments(
        BaseCDPreDiff,
        "pre_diff",
        required=False,
        skip={"dims", "resolutions", "pretraining"},
    )
    parser.add_subclass_arguments(
        BaseCDDecoder,
        "decoder.train",
        required=True,
        skip={"out_size", "input_sizes", "encoder_strides", "pretraining", "enc"},
    )
    parser.add_subclass_arguments(
        BaseCDDecoder,
        "decoder.pretrain",
        required=False,
        skip={"out_size", "input_sizes", "encoder_strides", "pretraining", "enc"},
    )
    parser.add_subclass_arguments(
        BaseCDOutProc, "out_proc", required=False, skip={"pretraining"}
    )
    parser.add_argument("--data", type=DataArgs)
    parser.add_argument("--train", type=TrainArgs)
