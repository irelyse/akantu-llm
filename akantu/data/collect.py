import argparse
import json
import re
from pathlib import Path

LANGS = ("rw", "en", "fr")


def guess_lang(name: str) -> str:
    p = name.split("_")[0].lower()
    return p if p in LANGS else "unk"


def iter_raw(raw_dir: str):
    """Dosiye zo muri raw/: rw_wikipedia.txt, en_news.jsonl... (prefix = ururimi)."""
    for path in sorted(Path(raw_dir).glob("**/*")):
        if path.suffix not in {".txt", ".jsonl"}:
            continue
        lang, source = guess_lang(path.name), path.stem
        if path.suffix == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
            for para in re.split(r"\n\s*\n", text):
                para = para.strip()
                if para:
                    yield {"text": para, "lang": lang, "source": source, "kind": "natural"}
        else:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        yield {"text": r["text"], "lang": r.get("lang", lang),
                               "source": r.get("source", source), "kind": "natural"}


def iter_synthetic(syn_dir: str):
    for split in ("train", "valid"):
        p = Path(syn_dir) / f"{split}.jsonl"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = r["input"] + " => " + json.dumps(r["output"], ensure_ascii=False)
                yield {"text": text, "lang": r["output"]["language"],
                       "source": "synthetic", "kind": "synthetic"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="akantu/data/raw")
    ap.add_argument("--synthetic", default="akantu/data/synthetic")
    ap.add_argument("--out", default="akantu/data/interim/docs.jsonl")
    a = ap.parse_args()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(a.out, "w", encoding="utf-8") as out:
        for it in (iter_raw(a.raw), iter_synthetic(a.synthetic)):
            for rec in it:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[rec["kind"]] = counts.get(rec["kind"], 0) + 1
    print("collected:", counts)
