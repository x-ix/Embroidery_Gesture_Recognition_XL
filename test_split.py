# Guards against augmentation leakage: no clip (or an augmented copy of it) may sit on both sides of a split,
# and validation must hold real clips only. Run from the project root: python test_split.py
import train as T

dataset = T.load_dataset_from_parquet(T.DATASET)
real_rows = sorted(i for i in range(len(dataset)) if dataset.real[i])

for k, folds in ((0, [0]), (5, range(5))):
    validated = []
    for i in folds:
        train_ds, val_ds = T.split_dataset(dataset, k=k, iteration=i)
        train_clips = {dataset.sources[j] for j in train_ds.indices}
        val_clips = {dataset.sources[j] for j in val_ds.indices}
        assert not train_clips & val_clips, f"k={k} fold {i}: clips on both sides {train_clips & val_clips}"
        assert all(dataset.real[j] for j in val_ds.indices), f"k={k} fold {i}: augmented rows in validation"
        validated += list(val_ds.indices)
    if k:
        assert sorted(validated) == real_rows, "k-fold must validate every real clip exactly once"

print("split checks passed")
