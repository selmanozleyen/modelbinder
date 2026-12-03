"""A spec and its weights round-trip through a Hub-layout folder, locally or via a repo id."""

from __future__ import annotations

import pytest
import torch

from modelbinder.pretrained import load_pretrained, save_pretrained
from modelbinder.registry import Component, component


@component("tests.pretrained.head")
class _Head(Component):
    width: int = 2


@component("tests.pretrained.model")
class _Model(Component):
    head: _Head = _Head()
    depth: int = 1


def test_round_trips_spec_and_states(tmp_path):
    spec, weights = _Model(depth=3), {"weight": torch.randn(2, 3)}
    save_pretrained(tmp_path, spec, {"module": weights})

    loaded, states = load_pretrained(tmp_path)
    assert loaded == spec
    assert states.keys() == {"module"}
    assert torch.equal(states["module"]["weight"], weights["weight"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md", "config.json", "module"]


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


def test_overwrite_drops_states_of_the_earlier_save(tmp_path):
    save_pretrained(tmp_path, _Model(), {"module": {"w": torch.zeros(1)}, "old": {"w": torch.ones(1)}})
    save_pretrained(tmp_path, _Model(), {"module": {"w": torch.ones(1)}}, overwrite=True)
    assert load_pretrained(tmp_path)[1].keys() == {"module"}


def test_a_missing_local_folder_is_not_sent_to_the_hub(tmp_path):
    for missing in (tmp_path / "nope", "./nope", "/nope"):
        with pytest.raises(FileNotFoundError, match="No saved folder"):
            load_pretrained(missing)


def test_leaves_a_folder_it_did_not_save_alone(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "model.safetensors").write_text("not ours")
    save_pretrained(tmp_path, _Model())
    assert (tmp_path / "other" / "model.safetensors").read_text() == "not ours"


@pytest.mark.parametrize(
    ("states", "error"),
    [
        ({"../escape": {"w": torch.zeros(1)}}, ValueError),
        ({"a/b": {"w": torch.zeros(1)}}, ValueError),
        ({"module": {"w": 1}}, TypeError),
        ({"module": {"a": (w := torch.zeros(4)), "b": w[1:3]}}, ValueError),
        ({"module": {"ok": torch.ones(1)}, "meta": {"w": torch.empty(2, device="meta")}}, Exception),
    ],
    ids=["escaping_name", "nested_name", "not_a_tensor", "partly_overlapping", "unwritable_tensor"],
)
def test_a_bad_state_leaves_the_earlier_save_intact(tmp_path, states, error):
    save_pretrained(tmp_path, _Model(depth=2), {"module": {"w": torch.ones(1)}})
    with pytest.raises(error):
        save_pretrained(tmp_path, _Model(depth=3), states, overwrite=True)
    spec, loaded = load_pretrained(tmp_path)
    assert spec == _Model(depth=2)
    assert torch.equal(loaded["module"]["w"], torch.ones(1))
    assert not (tmp_path.parent / "escape").exists()


class _Tied(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(5, 3)
        self.head = torch.nn.Linear(3, 5, bias=False)
        self.head.weight = self.emb.weight


def test_tied_weights_are_written_once_and_load_strictly_and_tied(tmp_path):
    model = _Tied()
    save_pretrained(tmp_path, _Model(), {"module": model.state_dict()})
    state = load_pretrained(tmp_path)[1]["module"]
    assert state.keys() == model.state_dict().keys()
    assert state["emb.weight"] is state["head.weight"]

    fresh = _Tied()
    fresh.load_state_dict(state, strict=True)
    assert fresh.head.weight is fresh.emb.weight
    assert torch.equal(fresh.emb.weight, model.emb.weight)


def test_views_of_one_buffer_round_trip(tmp_path):
    buffer = torch.arange(12.0)
    state = {
        "left": buffer[:4],
        "right": buffer[8:],
        "grid": buffer.view(3, 4),  # covers both, so it ties nothing but overlaps them
    }
    with pytest.raises(ValueError, match="overlap in memory"):
        save_pretrained(tmp_path / "a", _Model(), {"module": state})

    disjoint = {"left": buffer[:4], "right": buffer[8:], "same": buffer[:4], "t": (m := torch.randn(2, 3)).T, "t2": m.T}
    save_pretrained(tmp_path / "b", _Model(), {"module": disjoint})
    loaded = load_pretrained(tmp_path / "b")[1]["module"]
    for key, value in disjoint.items():
        assert torch.equal(loaded[key], value)
    assert loaded["same"] is loaded["left"] and loaded["t2"] is loaded["t"]


def test_a_dtype_view_is_not_a_tie(tmp_path):
    w = torch.zeros(4)
    with pytest.raises(ValueError, match="overlap in memory"):
        save_pretrained(tmp_path, _Model(), {"module": {"f": w, "i": w.view(torch.int32)}})


def test_strided_views_that_share_no_element_save_as_copies(tmp_path):
    w = torch.randn(4, 12)
    x = torch.arange(8.0)
    state = dict(zip("qkv", w.split(4, dim=1), strict=True)) | {"even": x[::2], "odd": x[1::2], "w": w, "wt": w.t()}
    save_pretrained(tmp_path, _Model(), {"module": state})
    loaded = load_pretrained(tmp_path)[1]["module"]
    for key, value in state.items():
        assert torch.equal(loaded[key], value)


def test_conj_and_neg_views_are_resolved_not_tied(tmp_path):
    z = torch.randn(3, dtype=torch.complex64)
    x = torch.randn(3)
    state = {"z": z, "zc": z.conj(), "x": x, "n": torch._neg_view(x)}
    save_pretrained(tmp_path, _Model(), {"module": state})
    loaded = load_pretrained(tmp_path)[1]["module"]
    for key, value in state.items():
        assert torch.equal(loaded[key], value.resolve_conj().resolve_neg())


def test_reads_ties_written_by_safetensors_save_model(tmp_path):
    from safetensors.torch import save_model

    model = _Tied()
    save_pretrained(tmp_path, _Model())
    (tmp_path / "module").mkdir()
    save_model(model, tmp_path / "module" / "model.safetensors")
    _Tied().load_state_dict(load_pretrained(tmp_path)[1]["module"], strict=True)
