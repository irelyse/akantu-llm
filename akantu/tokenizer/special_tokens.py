PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<s>", "</s>"
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

LANG_TOKENS = ["<|rw|>", "<|en|>", "<|fr|>"]
CHAT_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
DOMAIN_TOKENS = ["<rwf>", "<expense>", "<income>"]

# Ibi bigumana nk'ikimenyetso kimwe (token imwe) iyo biri mu nyandiko
USER_DEFINED = LANG_TOKENS + CHAT_TOKENS + DOMAIN_TOKENS
