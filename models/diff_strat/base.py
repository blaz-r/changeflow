
from torch import nn

from models.modules import BaseCDDecoder


class BaseStrategy(nn.Module):
    def __init__(
        self,
        config: dict = None,
        in_proc: nn.Module = None,
        enc: nn.Module = None,
        pre_diff: nn.Module = None,
        diff: nn.Module = None,
        dec: BaseCDDecoder = None,
        out_proc: nn.Module = None,
    ):
        super().__init__()
        self.config = config
        self.in_proc = in_proc
        self.enc = enc
        self.pre_diff = pre_diff
        self.diff = diff
        self.dec: BaseCDDecoder = dec
        self.out_proc = out_proc

        # the VAE (self.vae, set in subclasses) is frozen and loaded from HF on init,
        # so it is kept out of saved weights and its keys may be missing when loading
        self.register_state_dict_post_hook(lambda *args: self._drop_vae_weights(*args))
        self.register_load_state_dict_post_hook(self._allow_missing_vae)

    @staticmethod
    def _drop_vae_weights(_, state_dict, prefix, __):
        for key in list(state_dict):
            if key.startswith(prefix + "vae."):
                state_dict.pop(key)

    @staticmethod
    def _allow_missing_vae(_, incompatible_keys):
        incompatible_keys.missing_keys[:] = [
            k for k in incompatible_keys.missing_keys if "vae." not in k
        ]

    @staticmethod
    def build_loss(loss_list):
        raise NotImplementedError

    def __call__(self, batch, loss_only=True):
        raise NotImplementedError
