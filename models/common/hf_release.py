"""Released ChangeFlow weights on the HF Hub and the SECOND stage-1 binary maps that ship with the SCD model."""

import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

HF_REPOS = {
    "clcd": "blaz-r/changeflow_clcd",
    "levir": "blaz-r/changeflow_levir",
    "oscd96": "blaz-r/changeflow_oscd96",
    "sysu": "blaz-r/changeflow_sysu",
    "second": "blaz-r/changeflow_scd_second",
}

BIN_PRED_ZIP = "second_binpred.zip"
# 1693 of the 1694 SECOND test pairs: loading drops the last one (13874), which has no map
N_SECOND_BIN_PREDS = 1693


def default_hf_repo(dataset: str) -> str:
    if dataset not in HF_REPOS:
        raise ValueError(f"No released ChangeFlow model for {dataset}, pass --ckpt_path. Available: {list(HF_REPOS)}")
    return HF_REPOS[dataset]


def ensure_bin_preds(bin_path: str | Path, repo_id: str = HF_REPOS["second"], force_download: bool = False) -> Path:
    """
    Make sure the stage-1 binary maps (<img_idx>.png) the SCD model is conditioned on are in `bin_path`.

    If the directory is missing (or `force_download`), `second_binpred.zip` is fetched from the SCD model repo and
    extracted into it.
    """
    bin_path = Path(bin_path)
    if bin_path.is_dir() and any(bin_path.glob("*.png")) and not force_download:
        print(f"Using stage-1 binary maps from {bin_path}")
        return bin_path

    print(f"Downloading stage-1 binary maps from {repo_id} into {bin_path}")
    zip_path = hf_hub_download(repo_id, BIN_PRED_ZIP, force_download=force_download)
    bin_path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(bin_path)

    n = len(list(bin_path.glob("*.png")))
    if n != N_SECOND_BIN_PREDS:
        print(f"!!! Expected {N_SECOND_BIN_PREDS} binary maps in {bin_path}, found {n}")
    return bin_path
