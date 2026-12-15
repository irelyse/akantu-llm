import argparse
import hashlib
import json
import random
import re
from pathlib import Path

_P = (1 << 61) - 1


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def norm_key(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


class NearDeduper:
    """MinHash + LSH. Ikorera interuro ndende (natural). Ku bintu binini cyane, koresha 'datasketch'."""

    def __init__(self, num_perm=64, bands=16, shingle=5, threshold=0.8, seed=0):
        assert num_perm % bands == 0
        rng = random.Random(seed)
        self.perm = [(rng.randrange(1, _P), rng.randrange(0, _P)) for _ in range(num_perm)]
        self.bands, self.rows = bands, num_perm // bands
        self.shingle, self.threshold = shingle, threshold
        self.buckets = [dict() for _ in range(bands)]
        self.sigs = []

    def _signature(self, text: str):
        w = text.lower().split()
        n = self.shingle
        sh = {_h(" ".join(w[i:i + n])) for i in range(max(1, len(w) - n + 1))}
        return [min((a * x + b) % _P for x in sh) for a, b in self.perm]

    def is_duplicate(self, text: str) -> bool:
        sig = self._signature(text)
        for b in range(self.bands):
            key = tuple(sig[b * self.rows:(b + 1) * self.rows])
            for other in self.buckets[b].get(key, []):
                sim = sum(x == y for x, y in zip(sig, self.sigs[other])) / len(sig)
                if sim >= self.threshold:
                    return True
        idx = len(self.sigs)
        self.sigs.append(sig)
        for b in range(self.bands):
            key = tuple(sig[b * self.rows:(b + 1) * self.rows])
            self.buckets[b].setdefault(key, []).append(idx)
        return False


def dedup_records(records, near: bool = False):
    seen, near_dd = set(), NearDeduper() if near else None
    for r in records:
        k = hashlib.md5(norm_key(r["text"]).encode("utf-8")).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        # Near-dup ikoreshwa ku "natural" gusa: synthetic ifite templates zisa ku bushake
        if near_dd and r.get("kind") == "natural" and near_dd.is_duplicate(r["text"]):
            continue
        yield r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="akantu/data/clean/docs_clean.jsonl")
    ap.add_argument("--out", default="akantu/data/clean/docs_dedup.jsonl")
    ap.add_argument("--near", action="store_true", help="Koresha near-duplicate (MinHash)")
    a = ap.parse_args()

    with open(a.inp, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    out_recs = list(dedup_records(recs, near=a.near))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as out:
        for r in out_recs:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"in={len(recs)} out={len(out_recs)} removed={len(recs) - len(out_recs)}")
