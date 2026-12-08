from typing import Literal

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKL

from models.common.t_sampling import genmask_sample
from models.diff_strat.base import BaseStrategy
from models.modules.dit import DiT_Llama
import torch.nn.functional as F


class RF_SDXL(BaseStrategy):
    name = "rf-sdxl"

    def __init__(
        self,
        sample_steps: int,
        dit_args: dict,
        cond: Literal["cmap", "cmap_diff", "diff"],
        reps: int,
        vae_type: str = "sdxl",
        sampling: str = "ln",
        init_latent: Literal["noise", "zeros", "ones"] = "noise",
        up_method: str = "bilinear",
        th: float = 0.5,
        th_method: str | None = None,
        dilate: int = 0,
        use_l1_loss: bool = False,
        adaln_zero: bool = False,
        bin_path: str = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sampling = sampling
        assert sampling in ["uni", "ln", "genmask", "beta"]

        self.sample_steps = sample_steps
        self.init_latent = init_latent
        self.reps = reps
        # with a single image, reps are stacked in the batch dim; False loops them instead
        self.batched_reps = True
        self.im_size = self.config.data.img_size
        self.use_l1_loss = use_l1_loss
        self.cond = cond
        self.up_method = up_method

        assert up_method in ["bilinear", "bicubic"]

        self.th_method = th_method
        if th_method is not None:
            assert th_method == "otsu"

        assert cond in ["cmap", "cmap_diff", "diff"]

        self.th = th
        self.dilate = dilate
        if dilate:
            self.element = np.ones((self.dilate, self.dilate))
        self.lbl_clip = False

        if vae_type == "sdxl":
            self.vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae")
        elif vae_type == "sd35":
            self.vae = AutoencoderKL.from_pretrained(
                "stabilityai/stable-diffusion-3.5-medium", subfolder="vae"
            )
        elif vae_type == "flux":
            self.vae = AutoencoderKL.from_pretrained(
                "black-forest-labs/FLUX.1-dev", subfolder="vae"
            )
        elif vae_type == "zimage":
            self.vae = AutoencoderKL.from_pretrained(
                "Tongyi-MAI/Z-Image-Turbo", subfolder="vae"
            )
        else:
            raise ValueError(f"vae_type {vae_type} not supported")
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False
        # latent_h is dino patchsize reduction
        self.vae_h = self.config.data.img_size // 8
        self.vae_ch = self.vae.config.latent_channels

        if cond == "cmap":
            diff_in_dim = self.vae_ch + 1
        elif cond == "cmap_diff":
            diff_in_dim = self.vae_ch + self.enc.get_out_dims()[0] + 1
        else:
            if self.config.diff.class_path.split(".")[-1] == "CatDiff":
                diff_in_dim = self.vae_ch + self.enc.get_out_dims()[0] * 2
            else:
                diff_in_dim = self.vae_ch + self.enc.get_out_dims()[0]
        self.model = DiT_Llama(
            diff_in_dim,
            out_channels=self.vae_ch,
            input_size="inp. size not used anyway",
            dim=dit_args["dim"],
            n_layers=dit_args["n_layers"],
            n_heads=dit_args["n_heads"],
            num_classes=dit_args["num_classes"],
            patch_size=dit_args["patch_size"],
            adaln_zero=adaln_zero,
            # adaln_gauss=dit_args["adaln_gauss"],
        )

    def forward_diff(self, batch):
        i1, i2 = batch["imageA"], batch["imageB"]
        x = torch.cat([i1, i2], dim=0)

        with torch.autocast(
            device_type=x.device.type, dtype=torch.bfloat16, enabled=True
        ):
            if self.in_proc:
                x = self.in_proc(x)
            x = self.enc(x)
            if self.pre_diff:
                x = self.pre_diff(x)
            if self.diff:
                x = self.diff(x)

        return x

    def __call__(self, batch, loss_only=True):
        lbl = batch["label"]
        if self.dilate > 0:
            lbls = []
            for l in lbl:
                lbls.append(cv2.dilate(l.cpu().numpy().squeeze(), self.element))
            lbl = torch.tensor(lbls).unsqueeze(1).to(lbl.device)
        if self.lbl_clip:
            lbl = lbl.clip(0, 1)
        # to -1, 1
        lbl = lbl.repeat(1, 3, 1, 1) * 2.0 - 1.0

        self.vae.eval()
        with torch.no_grad():
            x = (
                self.vae.encode(lbl).latent_dist.sample()
            ) * self.vae.config.scaling_factor

        b = x.size(0)

        diff = next(iter(self.forward_diff(batch).values())).type(torch.float32)

        diff = F.interpolate(diff, size=x.size()[2:], mode=self.up_method)
        if "cmap" in self.cond:
            # l2 norm channel-wise
            cmap = torch.linalg.vector_norm(diff, dim=1, keepdim=True)

        if self.sampling == "ln":
            nt = torch.randn((b,)).to(x.device)
            t = torch.sigmoid(nt)
        elif self.sampling == "genmask":
            t = genmask_sample(b, x.device)
        else:
            t = torch.rand((b,)).to(x.device)
        texp = t.view([b, *([1] * len(x.shape[1:]))])

        if self.init_latent == "noise":
            z1 = torch.randn_like(x)
        elif self.init_latent == "zeros":
            z1 = torch.zeros_like(x)
        elif self.init_latent == "ones":
            z1 = torch.ones_like(x)
        else:
            raise ValueError

        zt = (1 - texp) * x + texp * z1
        if self.cond == "cmap":
            zt = torch.cat([zt, cmap], dim=1)
        elif self.cond == "cmap_diff":
            zt = torch.cat([zt, cmap, diff], dim=1)
        else:
            zt = torch.cat([zt, diff], dim=1)

        vtheta = self.model(zt, t, None)

        batchwise_loss = ((z1 - x - vtheta) ** 2).mean(dim=list(range(1, len(x.shape))))
        mean = batchwise_loss.mean()

        return mean, {"mse": mean}

    @torch.no_grad()
    def pred_single(self, diff, cmap):
        b = diff.size(0)
        z = torch.randn(b, self.vae_ch, self.vae_h, self.vae_h, device=diff.device)

        dt = 1.0 / self.sample_steps
        dt = torch.tensor([dt] * b).to(z.device).view([b, *([1] * len(z.shape[1:]))])

        for i in range(self.sample_steps, 0, -1):
            t = i / self.sample_steps
            t = torch.tensor([t] * b).to(z.device)

            if self.cond == "cmap":
                zd = torch.cat([z, cmap], dim=1)
            elif self.cond == "cmap_diff":
                zd = torch.cat([z, cmap, diff], dim=1)
            else:
                zd = torch.cat([z, diff], dim=1)
            vc = self.model(zd, t, None)

            z = z - dt * vc

        mask = self.vae.decode(z / self.vae.config.scaling_factor).sample
        # to 0, 1
        mask = (mask + 1.0) / 2.0
        mask = mask.clip(0, 1)
        return mask.mean(axis=1, keepdims=True)

    @torch.no_grad()
    def predict(self, batch):
        diff = next(iter(self.forward_diff(batch).values())).type(torch.float32)
        b = diff.size(0)
        diff = F.interpolate(diff, size=(self.vae_h, self.vae_h), mode=self.up_method)

        if "cmap" in self.cond:
            # l2 norm channel-wise
            cmap = torch.linalg.vector_norm(diff, dim=1, keepdim=True)
        else:
            cmap = None

        if b == 1 and self.batched_reps:
            # when input image is just one, we can do "repeats" in batched manner
            # expand diff in batch dim
            diff = diff.expand(self.reps, -1, -1, -1)
            # infer reps in batched
            int_mask = self.pred_single(diff, cmap)
            # average across batch to get single mask
            mask = int_mask.mean(dim=0, keepdim=True)
        else:
            # repeat and average multi preds
            mask = torch.zeros(b, 1, self.im_size, self.im_size, device=diff.device)
            for _ in range(self.reps):
                int_mask = self.pred_single(diff, cmap)
                mask += int_mask / self.reps

        mask = mask.clip(0, 1)
        if self.th_method == "otsu":
            cmask = []
            for ind_cmap in mask:
                t_val, threshed = cv2.threshold(
                    (ind_cmap * 255).type(torch.uint8).squeeze().detach().cpu().numpy(),
                    150,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                )
                threshed = threshed / 255
                cmask.append(threshed)
            mask = torch.tensor(np.array(cmask)).unsqueeze(1).to(diff.device)
        # elif self.th is not None:
        #     mask = mask > self.th
        return mask

    def get_parameters(self, pretraining):
        return [{"params": self.model.parameters()}]
