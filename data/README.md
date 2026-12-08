# Data

The binary datasets (`oscd96`, `levir`, `sysu`, `clcd`) are downloaded from Hugging Face. Other datasets, SECOND
included, are read locally from `<data.data_path>/<dataset>/{train,test}.h5`; see the main [README](../README.md#data).

## SECOND (semantic change detection)

SECOND is not redistributed with ChangeFlow. Download it from the original authors
([Yang et al., "Asymmetric Siamese Networks for Semantic Change Detection in Aerial Images"](https://captain-whu.github.io/SCD/))
and convert it to hdf5:

```bash
python data/prepare_second.py \
    --train_dir <path>/SECOND_train_set \
    --test_dir  <path>/SECOND_total_test/test \
    --out_dir   ./datasets/second
```

Each input directory has `im1/`, `im2/`, `label1/` and `label2/` with matching `<id>.png` files. The label colours
map to classes `0` no change, `1` low vegetation, `2` non-vegetated ground surface, `3` tree, `4` water, `5` building,
`6` playground.

The SCD model is conditioned on stage-1 binary change maps. When `bin_path` is missing they are downloaded from the
SCD model repo (`second_binpred.zip` in `blaz-r/changeflow_scd_second`).
