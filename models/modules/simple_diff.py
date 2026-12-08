import torch.nn as nn
import torch

from models.modules.base import BaseCDDiff


class SubAbsDiff(BaseCDDiff):
    """
    Simple difference module by subtraction and difference.

    """

    name = "subabs"

    def __init__(self, norm: bool = False, dims: list[int] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, feat_dict):
        out_dict = {}
        for i, feat in feat_dict.items():
            f1, f2 = feat.chunk(2, dim=0)
            out_dict[i] = torch.abs(f1 - f2)

        return out_dict

    def get_parameters(self, pretraining=False):
        return []


class SubAbsAdaDiff(BaseCDDiff):
    """
    Simple difference module by subtraction and difference.

    """

    name = "subAbsAda"

    def __init__(self, norm: bool = False, dims: list[int] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        adapters = []
        for d in dims:
            adapters.append(nn.Conv2d(d, d, 1, bias=False))
        self.adapters = nn.ModuleList(adapters)

    def forward(self, feat_dict):
        out_dict = {}
        for (i, feat), ada in zip(feat_dict.items(), self.adapters):
            f1, f2 = feat.chunk(2, dim=0)
            out_dict[i] = ada(torch.abs(f1 - f2))

        return out_dict

    def get_parameters(self, pretraining=False):
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class StackSubAbsDiff(BaseCDDiff):
    """
    Simple difference module by subtraction and difference.

    """

    name = "stSubAbs"

    def __init__(self, norm: bool = False, dims: list[int] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, feat_dict):
        all_feat = []
        for i, feat in feat_dict.items():
            f1, f2 = feat.chunk(2, dim=0)
            diffe = torch.abs(f1 - f2)
            all_feat.append(diffe)

        stacked = torch.stack(all_feat, dim=0)
        out_dict = {"stack": stacked.mean(dim=0)}

        return out_dict

    def get_parameters(self, pretraining=False):
        return []


class LayerNormPermute(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        return x


class SubDiff(BaseCDDiff):
    """
    Simple difference module by subtraction.

    """

    name = "sub"

    def __init__(self, norm: bool = False, dims: list[int] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if norm:
            self.name += "LN"

        if self.pretraining and not self.use_in_pretrain:
            print("SubDiff won't be used during pretrain")
            return

        self.norms = nn.ModuleList()
        for dim in dims:
            if norm:
                self.norms.append(LayerNormPermute(dim))
            else:
                self.norms.append(nn.Identity())

    def forward(self, feat_dict):
        out_dict = {}
        for norm, (i, feat) in zip(self.norms, feat_dict.items()):
            f1, f2 = feat.chunk(2, dim=0)
            out_dict[i] = norm(f1 - f2)

        return out_dict

    def get_parameters(self, pretraining=False):
        return [{"params": self.parameters()}]


class AvgDiff(BaseCDDiff):
    """
    Simple difference module by averaging.

    """

    name = "avg"

    def __init__(self, norm: bool = False, dims: list[int] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if norm:
            self.name += "LN"

        if self.pretraining and not self.use_in_pretrain:
            print("SubDiff won't be used during pretrain")
            return

        self.norms = nn.ModuleList()
        for dim in dims:
            if norm:
                self.norms.append(LayerNormPermute(dim))
            else:
                self.norms.append(nn.Identity())

    def forward(self, feat_dict):
        out_dict = {}
        for norm, (i, feat) in zip(self.norms, feat_dict.items()):
            f1, f2 = feat.chunk(2, dim=0)
            out_dict[i] = norm((f1 + f2) / 2)

        return out_dict

    def get_parameters(self, pretraining=False):
        return [{"params": self.parameters()}]


class NoDiff(BaseCDDiff):
    """
    No differencing.

    """

    name = "noDiff"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, feat_dict):
        return feat_dict

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return []


class CatDiff(BaseCDDiff):
    """
    Simple difference module by concatenation.

    """

    name = "cat"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.pretraining and not self.use_in_pretrain:
            print("CatDiff won't be used during pretrain")
            return

    def forward(self, feat_dict):
        out_dict = {}
        for i, feat in feat_dict.items():
            f1, f2 = feat.chunk(2, dim=0)
            # channel cat
            out_dict[i] = torch.cat((f1, f2), dim=1)

        return out_dict

    def adjust_dims(self, feat_dims: list[int]) -> list[int]:
        """
        Adjust output dims for concat style - by doubling.

        Args:
            feat_dims: list of input feature dims

        Returns:
            list of updated feature dims based on diff style
        """
        return [d * 2 for d in feat_dims]

    def get_parameters(self, pretraining=False) -> list[dict]:
        return []
