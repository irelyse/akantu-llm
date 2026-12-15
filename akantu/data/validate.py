import argparse
import json
import sys
from collections import Counter

from akantu.data.clean import EMAIL_RE, PHONE_RE, URL_RE

ALLOWED_LANGS = {"rw", "en", "fr", "unk"}


def validate_record(r: dict, max_chars: int = 20000) -> list[str]:
    errs = []
    t = r.get("text")
    if not isinstance(t, str) or not t.strip():
        return ["text itari string cyangwa ni ubusa"]
    if len(t) > max_chars:
        errs.append("text ndende cyane")
    if r.get("lang") not in ALLOWED_LANGS:
        errs.append(f"lang itemewe: {r.get('lang')}")
    for name, rx in (("url", URL_RE), ("email", EMAIL_RE), ("phone", PHONE_RE)):
        if rx.search(t):
            errs.append(f"hasigaye {name} itarahishwa")
    if r.get("kind") == "synthetic":
        try:
            _, js = t.split(" => ", 1)
            o = json.loads(js)
            if not (isinstance(o["amount"], int) and o["amount"] > 0):
                errs.append("amount igomba kuba integer > 0")
            if o["currency"] != "RWF":
                errs.append("currency igomba kuba RWF")
            if o["transaction_type"] not in {"income", "expense"}:
                errs.append("transaction_type itemewe")
        except Exception as e:
            errs.append(f"synthetic JSON mbi: {e}")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="akantu/data/clean/docs_dedup.jsonl")
    a = ap.parse_args()

    langs, kinds, bad, seen, dups = Counter(), Counter(), 0, set(), 0
    with open(a.inp, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            r = json.loads(line)
            langs[r.get("lang")] += 1
            kinds[r.get("kind")] += 1
            if r["text"] in seen:
                dups += 1
            seen.add(r["text"])
            errs = validate_record(r)
            if errs:
                bad += 1
                if bad <= 10:
                    print(f"line {i}: {errs}")
    print("lang:", dict(langs), "kind:", dict(kinds), "bad:", bad, "duplicates:", dups)
    sys.exit(1 if (bad or dups) else 0)
