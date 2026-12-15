import pytest

from akantu.tokenizer.special_tokens import USER_DEFINED
from akantu.tokenizer.tokenizer import AkantuTokenizer
from akantu.tokenizer.train_tokenizer import train
from akantu.tokenizer.vocabulary import check_special_tokens


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    corpus = d / "c.txt"
    lines = [f"Naguze stock kuri {i * 1000} RWF" for i in range(1, 200)]
    lines += [f"I bought supplies for {i * 500} RWF today" for i in range(1, 200)]
    lines += [f"J'ai payé {i * 700} RWF pour le transport" for i in range(1, 200)]
    corpus.write_text("\n".join(lines), encoding="utf-8")
    prefix = str(d / "t")
    train(str(corpus), prefix, vocab_size=400)
    return AkantuTokenizer(prefix + ".model")


def test_special_ids(tok):
    assert (tok.pad_id, tok.unk_id, tok.bos_id, tok.eos_id) == (0, 1, 2, 3)


def test_user_defined_are_single_tokens(tok):
    assert check_special_tokens(tok) == []
    assert all(tok.token_to_id(s) > 3 for s in USER_DEFINED)


def test_roundtrip(tok):
    text = "Naguze stock kuri 100000 RWF"
    assert tok.decode(tok.encode(text)) == text


def test_bos_eos(tok):
    ids = tok.encode("stock", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id


def test_digits_split(tok):
    pieces = tok.pieces("100000")
    assert all(len(p.replace("▁", "")) <= 1 for p in pieces)
