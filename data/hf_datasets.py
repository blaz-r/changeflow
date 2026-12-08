from datasets import load_dataset

# binary CD benchmarks on the HF Hub, used instead of hdf5 when `data.use_hf` is set (SECOND is hdf5 only)
HF_DATASETS = {
    "oscd96": "blaz-r/OSCD_RGB_Cropped_96",
    "levir": "ericyu/LEVIRCD_Cropped256",
    "sysu": "ericyu/SYSU_CD",
    "clcd": "ericyu/CLCD_Cropped_256",
}


def get_hf_dataset(name, cache_dir):
    ds = load_dataset(HF_DATASETS[name], cache_dir=cache_dir)
    for key in ds:
        ds[key] = ds[key].add_column("img_idx", range(len(ds[key])))
    return ds
