import pytest
from akantu.models.config import AkantuConfig, PRESETS


def test_head_dim():
    assert AkantuConfig(n_embd=768, n_head=12).head_dim == 64


def test_invalid_heads():
    with pytest.raises(ValueError):
        AkantuConfig(n_embd=100, n_head=12)


def test_presets_grow():
    sizes = [PRESETS[k].approx_params() for k in ("tiny", "small", "base")]
    assert sizes == sorted(sizes)


def test_yaml_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    PRESETS["tiny"].to_yaml(str(p))
    assert AkantuConfig.from_yaml(str(p)) == PRESETS["tiny"]
