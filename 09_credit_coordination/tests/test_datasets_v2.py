import numpy as np
from credit_coordination.datasets_v2 import (
    SPECS,
    make_probe_bank,
    stratified_split,
    tiny_imagenet_index,
)
from credit_coordination.datasets_v2 import TinyImageNetDataset
from PIL import Image


def test_balanced_reproducible_probe_bank_for_100_classes():
    labels = np.repeat(np.arange(100), 4)
    ids = np.arange(400)
    a = make_probe_bank(labels, ids, SPECS["cifar100"], 3, batches=2, per_class=2)
    assert a == make_probe_bank(
        labels, ids, SPECS["cifar100"], 3, batches=2, per_class=2
    )
    assert set(a[0]["sample_ids"]).isdisjoint(a[1]["sample_ids"])
    for batch in a:
        assert len(batch["labels"]) == 200
        assert all(batch["labels"].count(c) == 2 for c in range(100))
        assert all(
            y != n and 0 <= n < 100
            for y, n in zip(batch["labels"], batch["negative_labels"])
        )


def test_tiny_imagenet_mapping_and_split(tmp_path):
    (tmp_path / "wnids.txt").write_text("n01\nn02\n")
    for name in ("n01", "n02"):
        folder = tmp_path / "train" / name / "images"
        folder.mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (8, 8), (i, 40, 80)).save(folder / f"{name}_{i}.JPEG")
    folder = tmp_path / "val" / "images"
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 8), (2, 30, 70)).save(folder / "a.JPEG")
    (tmp_path / "val" / "val_annotations.txt").write_text("a.JPEG\tn02\t0\t0\t1\t1\n")
    records, mapping = tiny_imagenet_index(tmp_path, expected_classes=2)
    heldout, other = tiny_imagenet_index(tmp_path, "heldout", expected_classes=2)
    train, val = stratified_split([y for _, y in records], 17)
    assert mapping == other == {"n01": 0, "n02": 1} and heldout[0][1] == 1
    assert set(train).isdisjoint(val) and {records[i][1] for i in val} == {0, 1}
    data = TinyImageNetDataset(tmp_path, "heldout", expected_classes=2, image_size=16)
    x, y = data[0]
    assert (
        tuple(x.shape) == (3, 16, 16)
        and y == 1
        and data.sample_ids == ["val/images/a.JPEG"]
    )
