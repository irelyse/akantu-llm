import torch, sentencepiece as spm
from transformers import GPT2Config, GPT2LMHeadModel

torch.manual_seed(0)
sp = spm.SentencePieceProcessor(model_file="akantu/tokenizer/akantu.model")
V, EOS, BLOCK = sp.get_piece_size(), sp.eos_id(), 64

# Pack data mu bloks z'uburebure bumwe
ids = []
with open("akantu/data/clean/lm_text.txt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 6000:
            break
        ids += sp.encode(line.strip()) + [EOS]
n = len(ids) // BLOCK
data = torch.tensor(ids[: n * BLOCK]).view(n, BLOCK)

model = GPT2LMHeadModel(GPT2Config(vocab_size=V, n_layer=2, n_embd=128,
                                   n_head=4, n_positions=BLOCK))
print("parameters:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

for step in range(1, 301):
    batch = data[torch.randint(0, n, (16,))]
    loss = model(input_ids=batch, labels=batch).loss
    loss.backward()
    opt.step(); opt.zero_grad()
    if step % 50 == 0:
        print(f"step {step}  loss {loss.item():.3f}")

# Gerageza kuyibaza
model.eval()
prompt = torch.tensor([sp.encode("Naguze stock kuri 100,000 RWF =>")])
out = model.generate(prompt, max_new_tokens=40, do_sample=False,
                     pad_token_id=EOS)
print(sp.decode(out[0].tolist()))