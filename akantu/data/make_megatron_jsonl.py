import json, os

os.makedirs("akantu/data/megatron", exist_ok=True)
for split in ["train", "valid"]:
    n = 0
    with open(f"akantu/data/synthetic/{split}.jsonl", encoding="utf-8") as f, \
         open(f"akantu/data/megatron/{split}.jsonl", "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            text = r["input"] + " => " + json.dumps(r["output"], ensure_ascii=False)
            out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            n += 1
    print(split, n)