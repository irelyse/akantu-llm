from akantu.tokenizer.special_tokens import USER_DEFINED


def fertility(tok, texts) -> float:
    """Tokens ku ijambo rimwe. Hasi cyane ni byiza (Ikinyarwanda gikunda kuba hejuru)."""
    n_tok = n_words = 0
    for t in texts:
        n_tok += len(tok.encode(t))
        n_words += max(1, len(t.split()))
    return n_tok / max(1, n_words)


def unk_rate(tok, texts) -> float:
    total = unk = 0
    for t in texts:
        ids = tok.encode(t)
        total += len(ids)
        unk += sum(1 for i in ids if i == tok.unk_id)
    return unk / max(1, total)


def check_special_tokens(tok) -> list[str]:
    """Garura urutonde rw'ibyananiwe (ikirimo bigomba kuba ari token imwe)."""
    bad = []
    for s in USER_DEFINED:
        if tok.encode(s) != [tok.token_to_id(s)]:
            bad.append(s)
    return bad


def report(tok, texts) -> dict:
    return {
        "vocab_size": tok.vocab_size,
        "fertility": round(fertility(tok, texts), 3),
        "unk_rate": round(unk_rate(tok, texts), 5),
        "bad_special_tokens": check_special_tokens(tok),
    }
