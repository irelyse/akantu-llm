import math

import torch

from akantu.models.config import AkantuConfig, PRESETS
from akantu.models.model import AkantuModel


def small_cfg(**kw):
    base = dict(vocab_size=64, block_size=32, n_layer=2, n_head=4, n_embd=64)
    base.update(kw)
    return AkantuConfig(**base)


def test_forward_shape():
    m = AkantuModel(small_cfg())
    logits, loss, _ = m(torch.randint(0, 64, (3, 16)))
    assert logits.shape == (3, 16, 64) and loss is None


def test_initial_loss_near_uniform():
    torch.manual_seed(0)
    m = AkantuModel(small_cfg())
    ids = torch.randint(0, 64, (8, 32))
    targets = torch.randint(0, 64, (8, 32))  # targets zitandukanye n'ibyinjijwe
    _, loss, _ = m(ids, targets=targets)
    assert abs(loss.item() - math.log(64)) < 0.5


def test_causality():
    torch.manual_seed(0)
    m = AkantuModel(small_cfg()).eval()
    a = torch.randint(0, 64, (1, 16))
    b = a.clone()
    b[0, 10] = (b[0, 10] + 1) % 64
    with torch.no_grad():
        la, _, _ = m(a)
        lb, _, _ = m(b)
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-5)  # ejo hazaza ntihagira ingaruka
    assert not torch.allclose(la[:, 10:], lb[:, 10:])


def test_kv_cache_equivalence():
    torch.manual_seed(0)
    m = AkantuModel(small_cfg()).eval()
    ids = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full, _, _ = m(ids)
        _, _, c = m(ids[:, :12], use_cache=True)
        part, _, _ = m(ids[:, 12:], caches=c, use_cache=True)  # ibimenyetso byinshi + cache
        assert torch.allclose(full[:, 12:], part, atol=1e-4)

        _, _, c = m(ids[:, :1], use_cache=True)  # ikimenyetso kimwe kimwe
        steps = []
        for t in range(1, 20):
            lg, _, c = m(ids[:, t:t + 1], caches=c, use_cache=True)
            steps.append(lg)
        assert torch.allclose(full[:, 1:], torch.cat(steps, dim=1), atol=1e-4)


def test_tied_weights():
    tied = AkantuModel(small_cfg(tie_embeddings=True))
    untied = AkantuModel(small_cfg(tie_embeddings=False))
    assert tied.lm_head.weight is tied.tok_emb.weight
    assert tied.num_params() < untied.num_params()


def test_param_count_close_to_estimate():
    cfg = PRESETS["tiny"]
    actual = AkantuModel(cfg).num_params()
    assert abs(actual - cfg.approx_params()) / cfg.approx_params() < 0.1


def test_block_size_enforced():
    m = AkantuModel(small_cfg(block_size=16))
    try:
        m(torch.randint(0, 64, (1, 17)))
        assert False
    except ValueError:
        pass


def test_generate_shape():
    m = AkantuModel(small_cfg())
    out = m.generate(torch.randint(0, 64, (1, 5)), max_new_tokens=7)
    assert out.shape == (1, 12)


def test_overfit_one_batch():
    torch.manual_seed(0)
    m = AkantuModel(small_cfg(vocab_size=50, block_size=16))
    data = torch.randint(0, 50, (4, 17))
    x, y = data[:, :-1], data[:, 1:]
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(400):
        _, loss, _ = m(x, targets=y)
        loss.backward()
        opt.step()
        opt.zero_grad()
        if first is None:
            first = loss.item()
    assert loss.item() < 0.5 and loss.item() < first / 5
