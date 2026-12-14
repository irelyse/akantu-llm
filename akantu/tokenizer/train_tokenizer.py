import json
import sentencepiece as spm

# Tegura inyandiko imwe: ibyinjijwe => igisubizo cya JSON
with open("akantu/data/clean/lm_text.txt", "w", encoding="utf-8") as out:
    for split in ["train", "valid"]:
        with open(f"akantu/data/synthetic/{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out.write(r["input"] + " => " + json.dumps(r["output"], ensure_ascii=False) + "\n")

spm.SentencePieceTrainer.train(
    input="akantu/data/clean/lm_text.txt",
    model_prefix="akantu/tokenizer/akantu",
    vocab_size=1000,
    model_type="bpe",
    character_coverage=1.0,
    hard_vocab_limit=False,
    user_defined_symbols=["<rwf>", "<expense>", "<income>"],
)

sp = spm.SentencePieceProcessor(model_file="akantu/tokenizer/akantu.model")
for s in ["Naguze stock kuri 100,000 RWF",
          'Nakiriye 50000 RWF => {"transaction_type": "income"}']:
    print(sp.encode(s, out_type=str))