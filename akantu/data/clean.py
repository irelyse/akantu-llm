import argparse
import json
import re
import unicodedata
from pathlib import Path

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?250|0)7[2389]\d{7}(?!\d)")  # numero za telefone z'u Rwanda


def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = "".join(c for c in t
                if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf"))
    t = URL_RE.sub("[URL]", t)
    t = EMAIL_RE.sub("[EMAIL]", t)
    t = PHONE_RE.sub("[PHONE]", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def keep_doc(t: str, min_chars: int = 20, max_chars: int = 20000,
             min_ok_ratio: float = 0.5) -> bool:
    if not (min_chars <= len(t) <= max_chars):
        return False
    ok = sum(c.isalnum() or c.isspace() for c in t)
    return ok / len(t) >= min_ok_ratio


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="akantu/data/interim/docs.jsonl")
    ap.add_argument("--out", default="akantu/data/clean/docs_clean.jsonl")
    a = ap.parse_args()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kept = dropped = 0
    with open(a.inp, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            r["text"] = clean_text(r["text"])
            if keep_doc(r["text"]):
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1
            else:
                dropped += 1
    print(f"kept={kept} dropped={dropped}")
