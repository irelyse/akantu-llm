import numpy as np

from akantu.data.clean import clean_text, keep_doc
from akantu.data.dataset_loader import PackedDataset
from akantu.data.deduplicate import dedup_records
from akantu.data.validate import validate_record


def test_clean_masks_pii():
    t = clean_text("Hamagara 0788123456 cyangwa +250788123456, a@b.rw https://x.com")
    assert "[PHONE]" in t and "[EMAIL]" in t and "[URL]" in t
    assert "0788" not in t


def test_amounts_not_masked():
    assert clean_text("Naguze stock 256500 RWF") == "Naguze stock 256500 RWF"


def test_keep_doc():
    assert not keep_doc("ab")
    assert not keep_doc("#$%^&*()_+" * 10)
    assert keep_doc("Naguze stock kuri 100000 RWF")


def test_exact_dedup():
    recs = [{"text": "Naguze  Stock"}, {"text": "naguze stock"}, {"text": "other"}]
    assert len(list(dedup_records(recs))) == 2


def test_near_dedup():
    a = " ".join(f"word{i}" for i in range(200))
    b = a.replace("word100", "changed")
    c = " ".join(f"other{i}" for i in range(200))
    recs = [{"text": x, "kind": "natural"} for x in (a, b, c)]
    assert len(list(dedup_records(recs, near=True))) == 2


def test_validate_synthetic():
    good = {"text": 'x => {"transaction_type": "expense", "amount": 100, "currency": "RWF"}',
            "lang": "rw", "kind": "synthetic"}
    bad = {"text": 'x => {"transaction_type": "expense", "amount": -5, "currency": "RWF"}',
           "lang": "rw", "kind": "synthetic"}
    assert validate_record(good) == []
    assert validate_record(bad) != []


def test_packed_dataset(tmp_path):
    p = tmp_path / "x.bin"
    np.arange(101, dtype=np.uint16).tofile(p)
    ds = PackedDataset(str(p), block_size=10)
    x, y = ds[0]
    assert len(ds) == 10 and x.shape == (10,)
    assert (y[:-1] == x[1:]).all()
