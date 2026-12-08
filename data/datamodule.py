from pathlib import Path

import lightning as L
from torch.utils.data import DataLoader

from data.dataset import CDDataset
from data.transforms import build_transforms

from data.hf_datasets import HF_DATASETS, get_hf_dataset


class CDDataModule(L.LightningDataModule):
    def __init__(
        self,
        config,
        pretrain: bool,
        data_path: str = None,
        use_hf=True,
        load_in_mem=False,
        all_pairs: bool = False,
    ):
        super().__init__()

        self.config = config
        self.data_path = Path(data_path)
        self.pretrain = pretrain
        self.use_hf = use_hf
        self.load_in_mem = load_in_mem
        self.all_pairs = all_pairs
        self.unch_only = config.data.unch_only

        self.semantic = None

        if self.pretrain and config.pretrain.batch_size is not None:
            self.batch_size = config.pretrain.batch_size
        else:
            self.batch_size = config.data.batch_size

        if config.data.val_batch_size is None:
            self.val_batch_size = self.batch_size
        else:
            self.val_batch_size = config.data.val_batch_size

        self.prepare_dataset()

        print(f"Num workers: {config.data.num_workers}")

    def prepare_dataset(self):
        if self.pretrain:
            self.dataset_name = self.config.data.pretrain_dataset
        else:
            self.dataset_name = self.config.data.dataset

        self.semantic = self.dataset_name in ["second", "second256"]

        if self.use_hf and self.dataset_name not in HF_DATASETS:
            print(f"{self.dataset_name} is not on the HF Hub, loading hdf5 from {self.data_path}")
            self.use_hf = False

        if self.use_hf:
            data = get_hf_dataset(self.dataset_name, cache_dir=self.data_path)
            data.set_format("numpy")
        else:
            data = {
                "train": self.data_path / self.dataset_name / "train",
                "test": self.data_path / self.dataset_name / "test",
                "val": self.data_path / self.dataset_name / "val",
            }

        train_transforms = build_transforms(
            self.config, pretrain=self.pretrain, test=False, semantic=self.semantic
        )
        test_transforms = build_transforms(
            self.config, pretrain=self.pretrain, test=True, semantic=self.semantic
        )

        self.train_data = CDDataset(
            data["train"],
            train_transforms,
            use_hf=self.use_hf,
            load_in_mem=self.load_in_mem,
            unch_only=self.unch_only,
            semantic=self.semantic,
            ratio=self.config.data.ratio,
        )
        self.test_data = CDDataset(
            data["test"],
            test_transforms,
            use_hf=self.use_hf,
            load_in_mem=self.load_in_mem,
            semantic=self.semantic,
            ratio=self.config.data.ratio,
        )

        if "val" in data and Path(f"{data['val']}.h5").exists():
            self.val_data = CDDataset(
                data["val"],
                test_transforms,
                use_hf=self.use_hf,
                load_in_mem=self.load_in_mem,
                    semantic=self.semantic,
                ratio=self.config.data.ratio,
            )
        else:
            print("Validation data not present, using train set as validation.")
            self.val_data = self.train_data

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            num_workers=self.config.data.num_workers,
            # pin_memory=self.config.data.pin_memory,
            drop_last=True,
            shuffle=True,
            persistent_workers=self.config.data.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.val_batch_size,
            num_workers=self.config.data.num_workers,
            # pin_memory=self.config.data.pin_memory,
            persistent_workers=self.config.data.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_data,
            batch_size=self.val_batch_size,
            num_workers=self.config.data.num_workers,
            # pin_memory=self.config.data.pin_memory,
            persistent_workers=self.config.data.num_workers > 0,
        )
