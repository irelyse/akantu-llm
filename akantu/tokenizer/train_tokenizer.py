import argparse
import json
import os

import sentencepiece as spm

from akantu.tokenizer.special_tokens import USER_DEFINED
from akantu.tokenizer.tokenizer import AkantuTokenizer
from akantu.tokenizer.vocabulary import report


def read_texts(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if path.endswith(".jsonl"):
                yield json.loads(line)["text"]
            else:
                yield line


def train(inp: str, model_prefix: str, vocab_size: int, byte_fallback: bool = True) -> None:
    corpus = model_prefix + "_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as out:
        for t in read_texts(inp):
            out.write(t.replace("\n", " ") + "\n")

    spm.SentencePieceTrainer.train(
        input=corpus,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        hard_vocab_limit=False,
        split_digits=True,          # buri tara ni token: byorohereza kwandukura imibare
        byte_fallback=byte_fallback,  # nta <unk>: inyuguti itazwi ihinduka bytes
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        pad_piece="<pad>", unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>",
        user_defined_symbols=USER_DEFINED,
    )
    os.remove(corpus)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="akantu/data/clean/docs_dedup.jsonl")
    ap.add_argument("--model-prefix", default="akantu/tokenizer/akantu")
    ap.add_argument("--vocab-size", type=int, default=1000)
    a = ap.parse_args()

    train(a.inp, a.model_prefix, a.vocab_size)
    tok = AkantuTokenizer(a.model_prefix + ".model")
    sample = [t for _, t in zip(range(2000), read_texts(a.inp))]
    print(report(tok, sample))
    for s in ["Naguze stock kuri 100,000 RWF", "J'ai payé 25,000 RWF pour le transport"]:
        print(tok.pieces(s))
