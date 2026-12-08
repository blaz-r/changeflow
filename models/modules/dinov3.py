import einops
import torch
from torch import nn
from transformers import AutoModel
import torchvision.transforms.v2 as T
try:
    from peft import LoraConfig, get_peft_model
except:
    pass


class Dinov3Backbone(nn.Module):
    def __init__(self, model_name, imsize, hf_config, return_layers, finetune_type:bool|str=True):
        super().__init__()
        model = AutoModel.from_pretrained(model_name, config=hf_config)

        if isinstance(finetune_type, str) and "lora" in finetune_type:
            _, tgt_type, r, alpha = finetune_type.split("_")
            targets = []

            if "atten" in tgt_type:
                targets.extend([
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                ])
            if "qv" in tgt_type:
                targets.extend([
                    "q_proj",
                    "v_proj",
                ])
            if "qvo" in tgt_type:
                targets.extend([
                    "q_proj",
                    "v_proj",
                    "o_proj",
                ])
            if "mlp" in tgt_type:
                targets.extend([
                    "up_proj",
                    "down_proj",
                ])
            if "up" in tgt_type:
                targets.extend([
                    "up_proj",
                ])

            if len(targets) == 0:
                raise ValueError("LoRA needs some targets, provide as 'lora_[atten][+mlp]_<rank>_<alpha>")

            lora_config = LoraConfig(
                r=int(r),
                lora_alpha=int(alpha),
                lora_dropout=0.0,
                bias="none",
                target_modules=targets,
            )
            model = get_peft_model(model, lora_config)
            print(f"-*-*-*-*-*-*- Setup lora with {lora_config}")

        self.return_layers = return_layers
        self.is_vit = "vit" in model_name
        self.model = model
        self.feature_maps = []

        if imsize != 256:
            self.img_resize = T.Resize((imsize, imsize))
        else:
            self.img_resize = lambda x: x
        self.imsize = imsize

        self.channels = self.dryrun_channels()

    def dryrun_channels(self):
        x = torch.rand(1, 3, 256, 256)
        self.model.eval()
        with torch.no_grad():
            self(x)
        return [f.shape[1] for f in self.feature_maps]

    def vit_forward(self, x, ret_layer):
        feats = list(self.model(x, output_hidden_states=True).hidden_states)
        out = []
        for lidx in ret_layer:
            f = feats[lidx]
            f = f[:, 5:]  # remove cls and registers in vit
            b, l, c = f.shape
            h = int(l**0.5)
            feat = einops.rearrange(f, "b (h w) c -> b c h w", h=h, w=h)
            out.append(feat)
        return out

    def convnext_forward(self, x):
        feats = self.model(x, output_hidden_states=True).hidden_states
        return list(feats)

    def __call__(self, x, output_hidden_states=True):
        # x = self.img_resize(x)
        if len(self.return_layers) == 1:
            f = self.model(x, output_hidden_states=True).hidden_states[self.return_layers[0]]
            f = f[:, 5:]  # remove cls and registers in vit
            b, l, c = f.shape
            h = int(l ** 0.5)
            self.feature_maps = [einops.rearrange(f, "b (h w) c -> b c h w", h=h, w=h)]
        elif self.return_layers == [21, 23]:
            self.feature_maps = self.vit_forward(x, self.return_layers)
        else:
            raise ValueError(f"invalid ret layer: {self.return_layers}")

        return self
