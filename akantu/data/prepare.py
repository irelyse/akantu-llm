import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from akantu.tokenizer.tokenizer import AkantuTokenizer


def is_val(text: str, val_fraction: float) -> bool:
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 10000
    return h < int(val_fraction * 10000)


def prepare(inp: str, tokenizer_model: str, out_dir: str, val_fraction: float = 0.02) -> dict:
    tok = AkantuTokenizer(tokenizer_model)
    assert tok.vocab_size < 65536, "uint16 ntihagije kuri vocab nini"
    train, val = [], []
    with open(inp, encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            ids = tok.encode(text, add_eos=True)  # EOS itandukanya inyandiko
            (val if is_val(text, val_fraction) else train).extend(ids)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.array(train, dtype=np.uint16).tofile(out / "train.bin")
    np.array(val, dtype=np.uint16).tofile(out / "val.bin")
    meta = {"vocab_size": tok.vocab_size, "train_tokens": len(train),
            "val_tokens": len(val), "tokenizer": tokenizer_model}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="akantu/data/clean/docs_dedup.jsonl")
    ap.add_argument("--tokenizer", default="akantu/tokenizer/akantu.model")
    ap.add_argument("--out-dir", default="akantu/data/processed")
    ap.add_argument("--val-fraction", type=float, default=0.02)
    a = ap.parse_args()
    print(prepare(a.inp, a.tokenizer, a.out_dir, a.val_fraction))
