import numpy as np
from credit_coordination.datasets_v2 import SPECS,make_probe_bank

def test_balanced_reproducible_probe_bank_for_100_classes():
    labels=np.repeat(np.arange(100),4); ids=np.arange(400)
    a=make_probe_bank(labels,ids,SPECS["cifar100"],3,batches=2,per_class=2)
    assert a==make_probe_bank(labels,ids,SPECS["cifar100"],3,batches=2,per_class=2)
    assert set(a[0]["sample_ids"]).isdisjoint(a[1]["sample_ids"])
    for batch in a:
        assert len(batch["labels"])==200
        assert all(batch["labels"].count(c)==2 for c in range(100))
        assert all(y!=n and 0<=n<100 for y,n in zip(batch["labels"],batch["negative_labels"]))
