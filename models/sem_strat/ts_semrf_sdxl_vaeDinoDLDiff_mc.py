from pathlib import Path
from typing import Literal

import einops
import torch
import torchvision.transforms.v2 as T
from diffusers import AutoencoderKL
from torchvision.io import decode_image

from models.common.build_codebook import make_maximally_spaced_rgb_codebook, codebook_to_lut, summarize_codebook
from models.common.t_sampling import genmask_sample, beta_sample
from models.diff_strat.base import BaseStrategy
from models.modules.dit import DiT_Llama
import torch.nn.functional as F


class SemRF_SDXL(BaseStrategy):
    name = "semrf_sepSemDiff-sdxl"

    def __init__(
        self,
        sample_steps: int,
        dit_args: dict,
        cond: Literal["cmap", "cmap_diff", "diff"],
        reps: int,
        feat_id: list[int],
        vae_type: str = "sdxl",
        sampling: str = "ln",
        init_latent: Literal["noise", "zeros", "ones"] = "noise",
        ch_cat: bool = True,
        mask_loss: bool = False,
        bin_path: str = None,
        detach_feat: bool = True,
        add_noise: bool = False,
        up_method: str = "bilinear",
        down_method: str = "bilinear",
        th: float = 0.5,
        bin_th: float = None,
        th_method: str | None = None,
        norm_feat: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sampling = sampling
        assert sampling in ["uni", "ln", "genmask", "beta_0.6", "beta_0.8", "beta_0.4"]

        if sampling.startswith("beta"):
            self.sampling = "beta"
            self.beta = float(sampling.split("_")[1])
            print(f"Sampling set to beta with {self.beta}")

        self.sample_steps = sample_steps
        self.init_latent = init_latent
        self.reps = reps
        self.im_size = self.config.data.img_size
        self.up_method = up_method
        self.down_method = down_method
        self.feat_id = feat_id

        self.ch_cat = ch_cat
        self.mask_loss = mask_loss
        self.bin_path = Path(bin_path)
        self.cond = cond
        self.detach_feat = detach_feat
        self.add_noise = add_noise
        self.norm_feat = norm_feat

        self.bin_th = bin_th
        if self.bin_th is None:
            print("!!!bin_th set to None, bin cmap conditioning won't be thresholded!")

        self.th_method = th_method
        if th_method is not None:
            assert th_method == "otsu"

        assert cond in ["cmap", "cmap_diff", "diff"]

        self.th = th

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
            cond_dim = 1
        elif cond == "cmap_diff":
            cond_dim = 1 + self.enc.get_out_dims()[0]
        elif cond == "diff":
            cond_dim = self.enc.get_out_dims()[0]
        else:
            raise ValueError(f"cond {cond} not supported")

        if self.ch_cat:
            sem_in_dim = self.vae_ch * 2 + cond_dim + self.enc.get_out_dims()[0] * 2
            sem_out_dim = self.vae_ch * 2
        else:
            sem_in_dim = self.vae_ch + cond_dim + self.enc.get_out_dims()[0]
            sem_out_dim = self.vae_ch

        self.sem_model = DiT_Llama(
            sem_in_dim,
            out_channels=sem_out_dim,
            input_size="inp. size not used anyway",
            dim=dit_args["dim"],
            n_layers=dit_args["n_layers"],
            n_heads=dit_args["n_heads"],
            num_classes=dit_args["num_classes"],
            patch_size=dit_args["patch_size"],
        )

        # mapping from second, modified so no-change=0
        cls2rgb = make_maximally_spaced_rgb_codebook(
            n_classes=7,
            fixed_colors={0: (-1.0, -1.0, -1.0)},  # optional
            levels=9,
            avoid_gray=True,
            gray_margin=0.25,
            seed=1337,
        )
        print(summarize_codebook(cls2rgb))

        lut = codebook_to_lut(cls2rgb)

        self.register_buffer("lut", lut)

        self.norm_dino = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.norm_vae = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        self.enc.to(torch.bfloat16)
        if hasattr(self, "pre_diff"):
            self.pre_diff.to(torch.bfloat16)
        self.diff.to(torch.bfloat16)

        self.dt = torch.full((1,), 1.0 / self.sample_steps)

    def forward_diff(self, batch):
        # imgs are 0, 1
        i1, i2 = batch["imageA"], batch["imageB"]
        x = torch.cat([i1, i2], dim=0)
        x = self.norm_dino(x)
        # e.g. a CPU batch passed to a model on GPU outside of Lightning
        x = x.to(next(self.enc.parameters()).device)

        with torch.autocast(
            device_type=x.device.type, dtype=torch.bfloat16, enabled=True
        ):
            if self.in_proc:
                x = self.in_proc(x)
            x = self.enc(x)

            if not self.norm_feat:
                feat = []
                for feat_id in self.feat_id:
                    if feat_id == 23:
                        feat.append(x[feat_id].clone())
                    else:
                        feat.append(x.pop(feat_id))

            if self.pre_diff:
                x = self.pre_diff(x)

            if self.norm_feat:
                feat = []
                for feat_id in self.feat_id:
                    if feat_id == 23:
                        feat.append(x[feat_id].clone())
                    else:
                        feat.append(x.pop(feat_id))

            if self.diff:
                x = self.diff(x)

        # mean of feats (if single, keeps same)
        feat = torch.stack(feat, dim=0).mean(dim=0)
        return x, feat

    def vae_enc(self, batch):
        self.vae.eval()
        # imgs are 0, 1, norm to -1,1
        imgA = self.norm_vae(batch["imageA"])
        imgB = self.norm_vae(batch["imageB"])

        lblA = batch["labelA"]
        # map cls to rgb and get to B, C, H, W
        lblA = self.lut[lblA].permute(0, 3, 1, 2).contiguous()
        lblB = batch["labelB"]
        lblB = self.lut[lblB].permute(0, 3, 1, 2).contiguous()

        with torch.no_grad():
            imgA_x = (
                self.vae.encode(imgA).latent_dist.sample()
            ) * self.vae.config.scaling_factor
            imgB_x = (
                self.vae.encode(imgB).latent_dist.sample()
            ) * self.vae.config.scaling_factor
            lblA_x = (
                self.vae.encode(lblA).latent_dist.sample()
            ) * self.vae.config.scaling_factor
            lblB_x = (
                self.vae.encode(lblB).latent_dist.sample()
            ) * self.vae.config.scaling_factor

        return imgA_x, imgB_x, lblA_x, lblB_x

    def prep_inout(self, batch):
        imgA_x, imgB_x, lblA_x, lblB_x = self.vae_enc(batch)

        if self.ch_cat:
            # cat in channel dim: B, C, H, W -> B 2C H W
            sem_z = torch.cat([imgA_x, imgB_x], dim=1)
            sem_x = torch.cat([lblA_x, lblB_x], dim=1)
        else:
            # cat in batch dim: B, C, H, W -> 2B C H W
            sem_z = torch.cat([imgA_x, imgB_x], dim=0)
            sem_x = torch.cat([lblA_x, lblB_x], dim=0)

        return sem_x, sem_z

    def forward_train(self, model, x, z1, zfeat, diff, cmap):
        b = x.size(0)
        if self.sampling == "ln":
            nt = torch.randn((b,)).to(x.device)
            t = torch.sigmoid(nt)
        elif self.sampling == "genmask":
            t = genmask_sample(b, x.device)
        elif self.sampling == "beta":
            t = beta_sample(b, x.device, b=self.beta)
        else:
            t = torch.rand((b,)).to(x.device)
        texp = t.view([b, *([1] * len(x.shape[1:]))])

        zt = (1 - texp) * x + texp * z1
        if self.cond == "cmap":
            zt = torch.cat([zt, cmap, zfeat], dim=1)
        elif self.cond == "cmap_diff":
            zt = torch.cat([zt, cmap, zfeat, diff], dim=1)
        else:
            zt = torch.cat([zt, zfeat, diff], dim=1)

        vtheta = model(zt, t, None)

        loss = ((z1 - x - vtheta) ** 2)
        if self.mask_loss:
            loss = loss * cmap
        batchwise_loss = loss.mean(dim=list(range(1, len(x.shape))))
        mean = batchwise_loss.mean()

        return mean, {"mse": mean}

    def __call__(self, batch, loss_only=True):
        x, z1 = self.prep_inout(batch)

        diff, feat = self.forward_diff(batch)
        diff = next(iter(diff.values())).type(torch.float32)
        if self.detach_feat:
            feat = feat.detach()

        diff = F.interpolate(diff, size=(self.vae_h, self.vae_h), mode=self.up_method)
        feat = F.interpolate(feat, size=(self.vae_h, self.vae_h), mode=self.up_method)

        # use GT binmap
        cmap = batch["label"]
        cmap = F.interpolate(cmap, size=(self.vae_h, self.vae_h), mode=self.down_method)

        if self.ch_cat:
            sem_diff = diff
            # 2B, C, H, W -> B, 2C, H, W
            zf = einops.rearrange(feat, "(b1 b) c h w -> b (b1 c) h w", b1=2)
            # channel cat: l1_noise, l2_noise, f1, f2
        else:
            # need to repeat diff in batch dim since we now stack in batch
            sem_diff = diff.repeat(2, 1, 1, 1)
            cmap = cmap.repeat(2, 1, 1, 1)

            zf = feat
            # channel cat l_noise, feat (samples are batch cat)

        if self.add_noise:
            z_noise = torch.randn_like(z1)
            z1 += z_noise

        sem_mean, _ = self.forward_train(self.sem_model, x, z1, zf, sem_diff, cmap=cmap)
        return sem_mean, {"sem_loss": sem_mean}

    @torch.no_grad()
    def vae_pred_enc(self, batch):
        """Prediction time vae (need img1 and 2 latent)"""
        self.vae.eval()
        # imgs are 0, 1, norm to -1,1
        imgA = self.norm_vae(batch["imageA"])
        imgB = self.norm_vae(batch["imageB"])
        with torch.no_grad():
            imgA_x = (
                self.vae.encode(imgA).latent_dist.sample()
            ) * self.vae.config.scaling_factor
            imgB_x = (
                self.vae.encode(imgB).latent_dist.sample()
            ) * self.vae.config.scaling_factor

        if self.ch_cat:
            return torch.cat([imgA_x, imgB_x], dim=1)
        else:
            return torch.cat([imgA_x, imgB_x], dim=0)

    def vae2cls(self, pred_rgb):
        B, C, H, W = pred_rgb.shape
        # Flatten predicted RGB  (N, 3)
        pred_flat = einops.rearrange(pred_rgb, "b c h w -> (b h w) c")

        # Compute pairwise distances to LUT centers
        # pred_flat: (1, N, 3), lut: (1, K, 3) dists: (1, N, K) -> (N, K) with suqeze
        dists = torch.cdist(pred_flat.unsqueeze(0), self.lut.unsqueeze(0)).squeeze(0)

        # Nearest LUT row, class ID -> (N, 1)
        class_ids = torch.argmin(dists, dim=1)

        # Reshape to (B, H, W)
        return class_ids.reshape(B, H, W)

    @torch.no_grad()
    def pred_single(self, model, z, zfeat, diff, cmap):
        self.vae.eval()
        b = diff.size(0)

        dt = self.dt.expand(b, *([1] * len(z.shape[1:]))).to(z.device)

        for i in range(self.sample_steps, 0, -1):
            t = i / self.sample_steps
            t = torch.tensor([t] * b).to(z.device)

            if self.cond == "cmap":
                zd = torch.cat([z, cmap, zfeat], dim=1)
            elif self.cond == "cmap_diff":
                zd = torch.cat([z, cmap, zfeat, diff], dim=1)
            else:
                zd = torch.cat([z, zfeat, diff], dim=1)
            vc = model(zd, t, None)

            z = z - dt * vc
        return z

    @torch.no_grad()
    def predict(self, batch):
        diff, feat = self.forward_diff(batch)
        diff = next(iter(diff.values())).type(torch.float32)
        feat = feat.type(torch.float32)

        diff = F.interpolate(diff, size=(self.vae_h, self.vae_h), mode=self.up_method)
        feat = F.interpolate(feat, size=(self.vae_h, self.vae_h), mode=self.up_method)

        if "bin_pred" in batch:
            # in-memory binary map (B, 1, H, W) in [0, 1], e.g. for timing the full pipeline
            mask = batch["bin_pred"].to(diff.device)
        else:
            mask = []
            for idx in batch["img_idx"]:
                pred_m = decode_image(self.bin_path / f"{idx}.png") / 255
                mask.append(pred_m)
            mask = torch.stack(mask).to(diff.device)

        if self.bin_th is not None:
            mask = torch.where(mask > self.bin_th,
                               torch.ones_like(mask),
                               torch.zeros_like(mask))

        if "cmap" in self.cond:
            cmap = F.interpolate(mask, size=(self.vae_h, self.vae_h), mode=self.down_method)
        else:
            cmap = None

        if self.ch_cat:
            sem_diff = diff
            zf = einops.rearrange(feat, "(b1 b) c h w -> b (b1 c) h w", b1=2)
        else:
            # need to repeat diff in batch dim since we now stack in batch
            sem_diff = diff.repeat(2, 1, 1, 1)
            if cmap is not None:
                cmap = cmap.repeat(2, 1, 1, 1)
            zf = feat

        original_sem_z = self.vae_pred_enc(batch)

        all_A = []
        all_B = []
        for repp in range(self.reps):
            if self.add_noise:
                z_noise = torch.randn_like(original_sem_z)
                sem_z = original_sem_z + z_noise
            else:
                sem_z = original_sem_z

            sem_pred = self.pred_single(self.sem_model, sem_z, zf, sem_diff, cmap)
            if self.ch_cat:
                # split channels and decode (could also reshape ch dim to batch but oh well)
                a_z, b_z = sem_pred.chunk(2, dim=1)
                lblA = self.vae.decode(a_z / self.vae.config.scaling_factor).sample
                lblB = self.vae.decode(b_z / self.vae.config.scaling_factor).sample
            else:
                # decode then split
                sem_maps = self.vae.decode(sem_pred / self.vae.config.scaling_factor).sample
                lblA, lblB = sem_maps.chunk(2, dim=0)
            lblA = self.vae2cls(lblA)
            lblB = self.vae2cls(lblB)

            all_A.append(lblA)
            all_B.append(lblB)

        # stack B, H, W into first dim R, B, H, W then get majority -> B H W
        out_A, _ = torch.stack(all_A).mode(dim=0)
        out_B, _ = torch.stack(all_B).mode(dim=0)

        _, h, w = out_A.shape
        if mask.shape[-1] != w:
            mask = F.interpolate(mask, size=(h, w), mode="bilinear")

        # set all non change to 0
        out_A = out_A * mask.squeeze()
        out_B = out_B * mask.squeeze()

        return {"pred": mask, "predA": out_A, "predB": out_B}

    def get_parameters(self, pretraining):
        return [{"params": self.sem_model.parameters()}]
