"""A spec and its modules' weights round-trip through a Hub-layout folder, locally or via a repo id."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from modelbinder.pretrained import load_module, load_pretrained, save_pretrained
from modelbinder.registry import Component, component


@component("tests.pretrained.head")
class _Head(Component):
    width: int = 2


@component("tests.pretrained.model")
class _Model(Component):
    head: _Head = _Head()
    depth: int = 1


class _Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(5, 3)
        self.head = nn.Linear(3, 5, bias=False)
        self.head.weight = self.emb.weight


def _equal(a: nn.Module, b: nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_round_trips_spec_and_modules(tmp_path):
    spec, linear = _Model(depth=3), nn.Linear(3, 2)
    save_pretrained(tmp_path, spec, {"module": linear})

    loaded, folder = load_pretrained(tmp_path)
    assert loaded == spec and folder == tmp_path
    assert _equal(load_module(nn.Linear(3, 2), folder), linear)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md", "config.json", "module"]


def test_loads_as_the_expected_family(tmp_path):
    save_pretrained(tmp_path, _Model())
    assert load_pretrained(tmp_path, _Model)[0] == _Model()
    with pytest.raises(TypeError, match=r"holds a _Model, not a _Head"):
        load_pretrained(tmp_path, _Head)


def test_tied_weights_are_written_once_and_stay_tied(tmp_path):
    model = _Tied()
    save_pretrained(tmp_path, _Model(), {"module": model})
    fresh = load_module(_Tied(), tmp_path)
    assert fresh.head.weight is fresh.emb.weight
    assert _equal(fresh, model)


def test_loading_into_other_keys_fails_unless_not_strict(tmp_path):
    linear = nn.Linear(3, 2)
    save_pretrained(tmp_path, _Model(), {"module": linear})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_module(nn.Linear(3, 2, bias=False), tmp_path)
    assert torch.equal(load_module(nn.Linear(3, 2, bias=False), tmp_path, strict=False).weight, linear.weight)
    with pytest.raises(FileNotFoundError, match="No weights named 'ema'"):
        load_module(nn.Linear(3, 2), tmp_path, "ema")


def test_model_card_tags_every_type(tmp_path):
    save_pretrained(tmp_path, _Model())
    card = (tmp_path / "README.md").read_text()
    assert "library_name: modelbinder" in card
    for tag in ("modelbinder", "tests.pretrained.model", "tests.pretrained.head"):
        assert f'- "{tag}"\n' in card


def test_refuses_to_overwrite(tmp_path):
    save_pretrained(tmp_path, _Model())
    with pytest.raises(FileExistsError):
        save_pretrained(tmp_path, _Model())


def test_overwrite_drops_modules_of_the_earlier_save(tmp_path):
    save_pretrained(tmp_path, _Model(), {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    save_pretrained(tmp_path, _Model(), {"module": nn.Linear(1, 1)}, overwrite=True)
    assert sorted(p.parent.name for p in tmp_path.glob("*/model.safetensors")) == ["module"]


def test_a_missing_local_folder_is_not_sent_to_the_hub(tmp_path):
    for missing in (tmp_path / "nope", "./nope", "/nope"):
        with pytest.raises(FileNotFoundError, match="No saved folder"):
            load_pretrained(missing)


def test_leaves_a_folder_it_did_not_save_alone(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "model.safetensors").write_text("not ours")
    save_pretrained(tmp_path, _Model())
    assert (tmp_path / "other" / "model.safetensors").read_text() == "not ours"


class _Meta(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.empty(2, device="meta"))


@pytest.mark.parametrize(
    ("modules", "error"),
    [
        ({"../escape": nn.Linear(1, 1)}, ValueError),
        ({"a/b": nn.Linear(1, 1)}, ValueError),
        ({"module": {"w": torch.zeros(1)}}, TypeError),
        ({"ok": nn.Linear(1, 1), "meta": _Meta()}, Exception),
    ],
    ids=["escaping_name", "nested_name", "not_a_module", "unwritable_weights"],
)
def test_a_bad_save_leaves_the_earlier_save_intact(tmp_path, modules, error):
    linear = nn.Linear(1, 1)
    save_pretrained(tmp_path, _Model(depth=2), {"module": linear})
    with pytest.raises(error):
        save_pretrained(tmp_path, _Model(depth=3), modules, overwrite=True)
    spec, folder = load_pretrained(tmp_path)
    assert spec == _Model(depth=2)
    assert _equal(load_module(nn.Linear(1, 1), folder), linear)
    assert not (tmp_path.parent / "escape").exists()
    assert [p.name for p in tmp_path.parent.iterdir() if p.name.startswith("tmp")] == []  # staging removed
