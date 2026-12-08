from torch import nn

# newer transformers nest the HF model one level deeper (model.X -> model.model.X), older the other way round
_HF_PREFIX_RENAMES = [
    ("backbone.model.", "backbone.model.model."),
    ("backbone.model.model.", "backbone.model."),
]


def remap_hf_keys(state_dict: dict, model: nn.Module) -> dict:
    """
    Rename checkpoint keys that only differ from the model's keys by the HF `model.` nesting.

    Keys already matching the model are kept as is, so this is a no-op for matching versions.
    """
    expected = set(model.state_dict().keys())
    remapped = {}
    n_renamed = 0
    for key, val in state_dict.items():
        if key not in expected:
            for old, new in _HF_PREFIX_RENAMES:
                new_key = key.replace(old, new, 1)
                if new_key in expected:
                    key = new_key
                    n_renamed += 1
                    break
        remapped[key] = val

    if n_renamed:
        print(f"Remapped {n_renamed} checkpoint keys for HF `model.` nesting")
    return remapped
