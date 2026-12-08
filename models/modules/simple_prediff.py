import torch
from torch import nn
from torch.nn import BatchNorm2d, InstanceNorm2d

from models.modules.base import BaseCDPreDiff


def init_weights(m: nn.Module):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_normal_(m.weight)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.weight, 1)


class FeatureBottleneck(BaseCDPreDiff):
    name = "fbot"

    def __init__(
        self, out_chan: int, ln: bool, dims: list[int], *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.projection = nn.ModuleList()
        self.channels = out_chan
        for d in dims:
            conv = nn.Conv2d(
                in_channels=d,
                out_channels=out_chan,
                kernel_size=1,
                stride=1,
            )

            if ln:
                self.projection.append(nn.Sequential(conv, LayerNormPermute(out_chan)))
            else:
                self.projection.append(conv)

        self.apply(init_weights)

    def forward(self, features: dict) -> dict:
        out = {}
        for (f_n, f_v), adapt in zip(features.items(), self.projection):
            out[f_n] = adapt(f_v)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class FeatureCombBottleneck(BaseCDPreDiff):
    name = "fbot"

    def __init__(
        self, out_chan: int, ln: bool, dims: list[int], *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.channels = out_chan
        total = sum(dims)
        conv = nn.Conv2d(
            in_channels=total,
            out_channels=out_chan,
            kernel_size=1,
            stride=1,
        )

        if ln:
            self.projection = nn.Sequential(conv, LayerNormPermute(out_chan))
        else:
            self.projection = conv

        self.apply(init_weights)

    def forward(self, features: dict) -> dict:
        out = {}
        combined = torch.cat(list(features.values()), dim=1)
        out["comb"] = self.projection(combined)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class FeatureAdaptor(BaseCDPreDiff):
    name = "linada"

    def __init__(self, dims: list[int], *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.projection = nn.ModuleList()
        for d in dims:
            self.projection.append(
                nn.Conv2d(
                    in_channels=d,
                    out_channels=d,
                    kernel_size=1,
                    stride=1,
                )
            )

        self.apply(init_weights)

    def forward(self, features: dict) -> dict:
        out = {}
        for (f_n, f_v), adapt in zip(features.items(), self.projection):
            out[f_n] = adapt(f_v)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class LayerNormPermute(nn.Module):
    def __init__(self, dim, affine=True):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=affine)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        return x


class FeatureAdaptorLN(BaseCDPreDiff):
    name = "lnada"

    def __init__(self, dims: list[int], *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.projection = nn.ModuleList()
        for d in dims:
            self.projection.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=d,
                        out_channels=d,
                        kernel_size=1,
                        stride=1,
                    ),
                    LayerNormPermute(d),
                )
            )

        self.apply(init_weights)

    def forward(self, features: dict) -> dict:
        out = {}
        for (f_n, f_v), adapt in zip(features.items(), self.projection):
            out[f_n] = adapt(f_v)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class BottleneckLN(BaseCDPreDiff):
    name = "bot_ln"

    def __init__(self, dims: list[int], bottleneck: int = 64, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.projection = nn.ModuleList()
        self.norms = nn.ModuleList()
        for d in dims:
            down = nn.Conv2d(d, bottleneck, kernel_size=1)
            up = nn.Conv2d(bottleneck, d, kernel_size=1)

            # Zero-init the up projection so adapter initially does nothing
            nn.init.zeros_(up.weight)
            nn.init.zeros_(up.bias)

            self.projection.append(
                nn.Sequential(
                    down,
                    nn.ReLU(),
                    up
                )
            )
            self.norms.append(LayerNormPermute(d))

    def forward(self, features: dict) -> dict:
        out = {}
        for (f_n, f_v), adapt, norm in zip(features.items(), self.projection, self.norms):
            # adapt + add
            x = f_v + adapt(f_v)
            # LN all
            x = norm(x)
            out[f_n] = x
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class FeatLN(BaseCDPreDiff):
    name = "ln"

    def __init__(self, dims: list[int], affine: bool = True, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.projection = nn.ModuleList()
        for d in dims:
            self.projection.append(
                LayerNormPermute(d, affine=affine),
            )

        if affine:
            self.apply(init_weights)

    def forward(self, features: dict) -> dict:
        out = {}
        for (f_n, f_v), adapt in zip(features.items(), self.projection):
            out[f_n] = adapt(f_v)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class FeatBN(BaseCDPreDiff):
    name = "bn"

    def __init__(self, dims: list[int], affine: bool = True, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.projection = nn.ModuleList()
        for d in dims:
            self.projection.append(
                BatchNorm2d(d, affine=affine),
            )

        if affine:
            self.apply(init_weights)

    def forward(self, features: dict) -> dict:
        out = {}
        for (f_n, f_v), adapt in zip(features.items(), self.projection):
            out[f_n] = adapt(f_v)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class FeatIN(BaseCDPreDiff):
    name = "in"

    def __init__(self, dims: list[int], affine: bool = True, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # linear layer equivalent
        self.projection = nn.ModuleList()
        for d in dims:
            self.projection.append(
                InstanceNorm2d(d, affine=affine),
            )

        if affine:
            self.apply(init_weights)

    def forward(self, features: dict) -> dict:
        out = {}
        for (f_n, f_v), adapt in zip(features.items(), self.projection):
            out[f_n] = adapt(f_v)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return [{"params": self.parameters(), **self.get_lr_dict()}]


class FeatL2(BaseCDPreDiff):
    name = "l2"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, features: dict) -> dict:
        out = {}
        for f_n, f_v in features.items():
            out[f_n] = f_v / torch.linalg.vector_norm(f_v, dim=1, keepdim=True)
        return out

    def get_parameters(self, pretraining: bool) -> list[dict]:
        return []
