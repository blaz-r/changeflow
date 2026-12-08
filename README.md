<div align="center">
<h1>ChangeFlow</h1>
<h2>Generative Remote Sensing Change Detection Using Latent Rectified Flow</h2>
<h3>AAAI 2027</h3>

[Blaž Rolih](https://scholar.google.com/citations?user=Qs-k2PkAAAAJ),
[Matic Fučka](https://scholar.google.com/citations?user=2kdcuAkAAAAJ),
[Filip Wolf](https://scholar.google.com/citations?user=1i7eNmwAAAAJ),
[Luka Čehovin Zajc](https://scholar.google.com/citations?hl=en&user=XKc1wdcAAAAJ)

University of Ljubljana, Faculty of Computer and Information Science

[![arXiv](https://img.shields.io/badge/arXiv-2605.15375-b31b1b.svg)](https://arxiv.org/abs/2605.15375)
[![Project](https://img.shields.io/badge/Project-page-00629B.svg)](https://blaz-r.github.io/changeflow_cd/)

[![Model on HF](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg)](https://huggingface.co/collections/blaz-r/changeflow)

</div>
Detect changes between two remote sensing images by generating the change mask. ChangeFlow generates the mask in a compact latent space with rectified flow, conditioned on the feature difference of the two images.

- **Coherent change masks**: the whole mask is generated at once, giving fewer holes and cleaner borders than per-pixel classification.
- **Strong benchmark results**: 80.4 average F1 across SYSU, LEVIR, CLCD and OSCD, 1.3 points above the previous best, at 11.8 FPS. New state of the art on SECOND with 65.9 Fscd.
- **Ready to explore and be used**: pretrained checkpoints, and training and evaluation code for binary and semantic change detection.

<p align="center">
    <img src="assets/title.svg" alt="ChangeFlow generates change masks from noise">
</p>

[Quickstart](#quickstart) | [Checkpoints](#pretrained-checkpoints) | [Training](#training) | [Data](#data) | [How it works](#how-it-works) | [Citation](#citation) | [Questions](#questions)

## Quickstart

### Install

```bash
git clone https://github.com/blaz-r/changeflow.git
cd changeflow

conda create -n changeflow_env python=3.12
conda activate changeflow_env
pip install -r requirements.txt
```

### Enable backbone access:

The default configuration builds on DINOv3 ViT-L/16. Request access on its [model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/main) and authenticate with an account that has access:
```
hf auth login
```

The fine-tuned backbone weights are included in ChangeFlow checkpoints, but the model is first built from the DINOv3 repository, so backbone access is required for both training and evaluation. The frozen SDXL VAE is loaded from [stabilityai/sdxl-vae](https://huggingface.co/stabilityai/sdxl-vae) and is not part of the checkpoints.

### Evaluate a pretrained checkpoint

```bash
python eval.py --config configs/base.yaml --data.dataset oscd96
```

This downloads the OSCD dataset and its ChangeFlow checkpoint, runs benchmark evaluation, and writes metrics to `res.csv` under `./results`. The first run also downloads the backbone and the VAE.

## Pretrained checkpoints

F1 values below are percentages. The result can deviate a bit due to randomness, but should be within around 0.1 percentage points.

| Dataset argument | Hugging Face checkpoint | Paper F1 |
| --- | --- | ---: |
| `sysu` | [changeflow_sysu](https://huggingface.co/blaz-r/changeflow_sysu) | 85.6 |
| `levir` | [changeflow_levir](https://huggingface.co/blaz-r/changeflow_levir) | 92.1 |
| `clcd` | [changeflow_clcd](https://huggingface.co/blaz-r/changeflow_clcd) | 84.5 |
| `oscd96` | [changeflow_oscd96](https://huggingface.co/blaz-r/changeflow_oscd96) | 59.5 |

Semantic change detection on SECOND uses its own config:

| Dataset argument | Hugging Face checkpoint | Paper mIoU | Paper SeK | Paper Fscd |
| --- | --- | ---: | ---: | ---: |
| `second` | [changeflow_scd_second](https://huggingface.co/blaz-r/changeflow_scd_second) | 73.9 | 25.3 | 65.9 |

```bash
python eval.py --config configs/scd.yaml --data.data_path ./datasets
```

SECOND has to be prepared locally first (see [Data](#second-semantic-change-detection)). The semantic model also needs binary change maps. The ones used in the paper are downloaded together with the checkpoint.

`eval.py` picks the released checkpoint for `--data.dataset`. To evaluate a different one, pass a Hugging Face repo id or a local Lightning checkpoint with `--ckpt_path`:

```bash
python eval.py --config configs/base.yaml \
  --data.dataset clcd --ckpt_path checkpoints/clcd.ckpt
```

To use a checkpoint in your own code:

```python
import torch
import torchvision.transforms.v2.functional as TF
from models.finetune_framework import FinetuneFramework

model = FinetuneFramework.from_pretrained("blaz-r/changeflow_levir").eval().cuda()


def preprocess(img):
    """(3, H, W) uint8 RGB tensor to (1, 3, 256, 256), same as the data loader"""
    img = TF.resize(img, [256, 256])
    img = TF.to_dtype(img, torch.float32, scale=True)  # [0, 1]
    img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return img.unsqueeze(0).cuda()


change_map = model({"imageA": preprocess(img_a), "imageB": preprocess(img_b)})  # (1, 1, 256, 256), in [0, 1]
change_mask = change_map > model.th
```

When calling the model directly, preprocess the images the same way the data loader does (see [Input format](#input-format)).

## Training

Train and then evaluate on one of the integrated datasets:

```bash
python train.py --config configs/base.yaml --data.dataset oscd96
```

The binary configuration trains for **300 epochs** and fine-tunes the encoder together with the flow model. Add `--train.ckpt true` to save the weights under `./checkpoints`. For semantic change detection, use [configs/scd.yaml](configs/scd.yaml) (150 epochs). During training, it uses the ground-truth binary change map instead of predicted ones.

See [configs/base.yaml](configs/base.yaml) for the encoder, flow model, sampling settings and optimiser. Override configuration values from the command line:

```bash
python train.py --config configs/base.yaml \
  --data.dataset clcd --data.batch_size 4 --seed 42
```

List available arguments with `python train.py -h`.

## Data

Integrated binary datasets (`oscd96`, `levir`, `sysu`, `clcd`) are downloaded from Hugging Face and cached under `./datasets` by default.

### Input format

Datasets store **raw RGB images with values in `[0, 255]`**, and the data loader does all preprocessing. Image pairs should cover the same area and be spatially aligned. Binary label images use **0 for unchanged and 255 for changed**, and the loader converts them to `[0, 1]`.

The model itself expects preprocessed images, which the loader prepares as follows:

| Model | Size | Scaling | Normalisation |
| --- | --- | --- | --- |
| Binary (`configs/base.yaml`) | `256 x 256` | `[0, 1]` | ImageNet: mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` |
| Semantic (`configs/scd.yaml`) | `512 x 512` | `[0, 1]` | none, done inside the model |

Do not normalise images before passing them to the data loader, or normalisation is applied twice.

### SECOND (semantic change detection)

SECOND is not redistributed. Download it from the [original authors](https://captain-whu.github.io/SCD/) and convert it to HDF5:

```bash
python data/prepare_second.py \
  --train_dir <path>/SECOND_train_set \
  --test_dir <path>/SECOND_total_test/test \
  --out_dir ./datasets/second
```

See [data/README.md](data/README.md) for the label classes.

### Local datasets

Set `--data.use_hf false`, choose a dataset name, and point `--data.data_path` to its parent directory:

```bash
python train.py --config configs/base.yaml \
  --data.use_hf false --data.dataset my_dataset --data.data_path ./datasets
```

Semantic change detection currently works with HDF5 only, and is enabled for the dataset name `second`.

<details>
<summary><strong>HDF5 and directory formats</strong></summary>

**HDF5** (the default for local data, `--data.load_in_mem hdf5`):

```text
data_root/
  dataset_name/
    train.h5
    test.h5
```

HDF5 splits are loaded into RAM. The last sample of each split is skipped, matching the evaluation in the paper. Each split contains:

| Key | Binary CD | Semantic CD |
| --- | --- | --- |
| `imageA`, `imageB` | `N x H x W x 3` uint8 RGB | `N x H x W x 3` uint8 RGB |
| `label` | `N x H x W` uint8, 0 unchanged and 255 changed | not needed, computed from `labelA` and `labelB` |
| `labelA`, `labelB` | not used | `N x H x W` uint8 class indices `0` to `6`, where `0` is no change |
| `img_idx` | sample ids | sample ids as strings, matching the binary map filenames (`<img_idx>.png`) |

[data/prepare_second.py](data/prepare_second.py) writes SECOND in this format.

**Directory** (binary CD only), with matching PNG filenames in `A`, `B` and `label`:

```text
data_root/
  dataset_name/
    train/
      A/
      B/
      label/
    test/
      A/
      B/
      label/
```

Set `--data.load_in_mem direct` to load the directory dataset into RAM, or `--data.load_in_mem null` to read images from disk on demand.

</details>

## How it works

1. **Condition.** A shared-weight encoder extracts features from both images. The DiT is conditioned on the absolute difference of the normalised features.
2. **Generate.** Starting from Gaussian noise, the rectified-flow DiT iteratively generates the latent representation of the change mask. Averaging several generations trades speed for accuracy.
3. **Decode.** A frozen VAE decoder turns the generated latent into the final change mask.

<p align="center">
  <img src="assets/arch.svg" alt="ChangeFlow architecture: shared encoder, feature-difference conditioning, rectified-flow DiT in VAE latent space, and VAE decoder" width="100%">
</p>

See the [paper](https://arxiv.org/abs/2605.15375) and [project page](https://blaz-r.github.io/changeflow_cd/) for the coherence analysis, sampling ablations, and qualitative results.

## Citation

If you found this work useful, consider citing our paper and giving this repo a ⭐ 😃
```bibtex
@inproceedings{rolih2027changeflow,
  title={ChangeFlow - Generative Remote Sensing Change Detection Using Latent Rectified Flow},
  author={Rolih, Blaž and Fučka, Matic and Wolf, Filip and Čehovin Zajc, Luka},
  booktitle={AAAI Conference on Artificial Intelligence},
  year={2027},
}
```

## Questions

For issues or questions, please open a GitHub [issue](https://github.com/blaz-r/changeflow/issues) or email me.

## Thanks

Besides the coauthors, people from the lab and everything already in paper acknowledgements:
- Thanks to @cloneofsimo for [minRF](https://github.com/cloneofsimo/minRF). It's a great minimal repo that got me into these generative waters. And the DiT is almost unmodified from there!
- Thanks to the people over at timm, the muon with fallback to AdamW is from there, it could've been an import, but it'll stay like this, so I don't break anything haha.
- Thanks also to the reviewers for their useful, but often ambiguous feedback, which ultimately led to this being a better paper (duh). Thank God it got accepted relatively quickly :D
