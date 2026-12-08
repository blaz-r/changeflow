"""Convert the original SECOND release into the hdf5 files ChangeFlow loads.

  python data/prepare_second.py --train_dir <SECOND_train_set> --test_dir <SECOND_total_test/test> --out_dir ./datasets/second

Each input dir has im1/, im2/, label1/, label2/ with matching <id>.png files (labels are RGB colour maps).
Writes <out_dir>/train.h5 and <out_dir>/test.h5 with
  imageA, imageB  (N, 512, 512, 3) uint8
  labelA, labelB  (N, 512, 512)    uint8 class indices, see CLASS_COLOURS
  img_idx         (N,)             file stem as bytes, e.g. b"00004"
"""

from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm

# index -> RGB colour in the SECOND label pngs
CLASS_COLOURS = {
    0: (255, 255, 255),  # no change
    1: (0, 128, 0),  # low vegetation
    2: (128, 128, 128),  # non-vegetated ground surface
    3: (0, 255, 0),  # tree
    4: (0, 0, 255),  # water
    5: (128, 0, 0),  # building
    6: (255, 0, 0),  # playground
}


def rgb_to_idx(label: np.ndarray, path: Path) -> np.ndarray:
    out = np.full(label.shape[:2], 255, dtype=np.uint8)
    for idx, colour in CLASS_COLOURS.items():
        out[np.all(label == colour, axis=-1)] = idx
    if (out == 255).any():
        raise ValueError(f"Unknown label colour in {path}")
    return out


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def convert_split(src: Path, dst: Path):
    ids = sorted(p.stem for p in (src / "im1").glob("*.png"))
    if not ids:
        raise FileNotFoundError(f"No images in {src / 'im1'}")
    n, (h, w, _) = len(ids), load_rgb(src / "im1" / f"{ids[0]}.png").shape

    dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dst, "w") as f:
        imageA = f.create_dataset("imageA", (n, h, w, 3), dtype=np.uint8)
        imageB = f.create_dataset("imageB", (n, h, w, 3), dtype=np.uint8)
        labelA = f.create_dataset("labelA", (n, h, w), dtype=np.uint8)
        labelB = f.create_dataset("labelB", (n, h, w), dtype=np.uint8)
        f.create_dataset("img_idx", data=np.array([i.encode() for i in ids], dtype=object), dtype=h5py.string_dtype())

        for k, i in enumerate(tqdm(ids, desc=f"{src} -> {dst}")):
            imageA[k] = load_rgb(src / "im1" / f"{i}.png")
            imageB[k] = load_rgb(src / "im2" / f"{i}.png")
            labelA[k] = rgb_to_idx(load_rgb(src / "label1" / f"{i}.png"), src / "label1" / f"{i}.png")
            labelB[k] = rgb_to_idx(load_rgb(src / "label2" / f"{i}.png"), src / "label2" / f"{i}.png")


def main():
    parser = ArgumentParser()
    parser.add_argument("--train_dir", type=Path)
    parser.add_argument("--test_dir", type=Path)
    parser.add_argument("--out_dir", type=Path, default=Path("./datasets/second"))
    args = parser.parse_args()
    if args.train_dir is None and args.test_dir is None:
        parser.error("pass --train_dir and/or --test_dir")

    if args.train_dir is not None:
        convert_split(args.train_dir, args.out_dir / "train.h5")
    if args.test_dir is not None:
        convert_split(args.test_dir, args.out_dir / "test.h5")


if __name__ == "__main__":
    main()
