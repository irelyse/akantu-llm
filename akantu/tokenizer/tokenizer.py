import sentencepiece as spm
from akantu.tokenizer.special_tokens import USER_DEFINED


class AkantuTokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    @property
    def pad_id(self) -> int:
        return self.sp.pad_id()

    @property
    def unk_id(self) -> int:
        return self.sp.unk_id()

    @property
    def bos_id(self) -> int:
        return self.sp.bos_id()

    @property
    def eos_id(self) -> int:
        return self.sp.eos_id()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.sp.encode(text)
        pieces = self.sp.encode(text, out_type=str)
        if len(pieces) > 1 and pieces[0] == "▁" and pieces[1] in USER_DEFINED:
            ids = ids[1:]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(self, texts: list[str], **kw) -> list[list[int]]:
        return [self.encode(t, **kw) for t in texts]

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(list(ids))

    def pieces(self, text: str) -> list[str]:
        return self.sp.encode(text, out_type=str)

    def token_to_id(self, token: str) -> int:
        return self.sp.piece_to_id(token)

    def special_ids(self) -> dict:
        names = ["<pad>", "<unk>", "<s>", "</s>"] + USER_DEFINED
        return {n: self.token_to_id(n) for n in names}
