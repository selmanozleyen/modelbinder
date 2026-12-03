"""A spec and its modules' weights round-trip through a Hub-layout folder, locally or via a repo id."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from safetensors import safe_open
from torch import nn

from modelbinder import pretrained
from modelbinder.pretrained import load_module, save_pretrained
from modelbinder.registry import ComponentConfig, component


@component("tests.pretrained.head")
class _Head(ComponentConfig):
    width: int = 2


@component("tests.pretrained.model")
class _Model(ComponentConfig):
    head: _Head = _Head()
    depth: int = 1


class _Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(5, 3)
        self.head = nn.Linear(3, 5, bias=False)
        self.head.weight = self.emb.weight


def _assert_same(a: nn.Module, b: nn.Module) -> None:
    torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)


def _files(path: Path) -> dict[Path, bytes | None]:
    return {p.relative_to(path): p.read_bytes() if p.is_file() else None for p in path.rglob("*")}


def test_round_trips_spec_and_modules(tmp_path):
    spec, linear = _Model(depth=3), nn.Linear(3, 2)
    save_pretrained(tmp_path, spec, {"module": linear})

    loaded, folder = ComponentConfig.load_pretrained(tmp_path)
    assert loaded == spec and folder == tmp_path
    _assert_same(load_module(nn.Linear(3, 2), folder), linear)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md", "config.json", "module"]


def test_loads_as_the_expected_family(tmp_path):
    save_pretrained(tmp_path, _Model())
    assert _Model.load_pretrained(tmp_path)[0] == _Model()
    with pytest.raises(ValidationError, match="is not a _Head"):
        _Head.load_pretrained(tmp_path)


def test_loads_a_hub_snapshot_at_the_requested_revision(tmp_path, monkeypatch):
    save_pretrained(tmp_path, _Model())

    def snapshot_download(repo_id, *, revision):
        assert (repo_id, revision) == ("org/model", "test-revision")
        return str(tmp_path)

    monkeypatch.setattr(pretrained, "snapshot_download", snapshot_download)
    assert _Model.load_pretrained("org/model", revision="test-revision") == (_Model(), tmp_path)


def test_tied_weights_are_written_once_and_stay_tied(tmp_path):
    model = _Tied()
    save_pretrained(tmp_path, _Model(), {"module": model})
    with safe_open(tmp_path / "module" / "model.safetensors", "pt") as f:
        assert len(list(f.keys())) == 1
    _assert_same(load_module(_Tied(), tmp_path), model)


def test_loading_into_other_keys_fails_unless_not_strict(tmp_path):
    linear = nn.Linear(3, 2)
    save_pretrained(tmp_path, _Model(), {"module": linear})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_module(nn.Linear(3, 2, bias=False), tmp_path)
    no_bias = nn.Linear(3, 2, bias=False)
    load_module(no_bias, tmp_path, strict=False)
    assert torch.equal(no_bias.weight, linear.weight)
    with pytest.raises(FileNotFoundError, match="No weights named 'ema'"):
        load_module(nn.Linear(3, 2), tmp_path, "ema")


def test_model_card_tags_every_type(tmp_path):
    save_pretrained(tmp_path, _Model())
    card = (tmp_path / "README.md").read_text()
    assert "library_name: modelbinder" in card
    for tag in ("modelbinder", "tests.pretrained.model", "tests.pretrained.head"):
        assert f'- "{tag}"\n' in card


def test_overwrite_drops_modules_of_the_earlier_save(tmp_path):
    save_pretrained(tmp_path, _Model(), {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    save_pretrained(tmp_path, _Model(), {"module": nn.Linear(1, 1)}, overwrite=True)
    assert sorted(p.parent.name for p in tmp_path.glob("*/model.safetensors")) == ["module"]
    assert not (tmp_path / "old").exists()


def test_a_home_relative_folder_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_pretrained("~/exp", _Model())
    assert _Model.load_pretrained("~/exp") == (_Model(), tmp_path / "exp")


@pytest.mark.parametrize(
    "missing",
    [
        lambda tmp: tmp / "nope",
        lambda tmp: "./nope",
        lambda tmp: "/nope",
        lambda tmp: "~/nope",
        lambda tmp: Path("nope"),
    ],
    ids=["abs_path", "dot_relative", "slash", "home", "relative_path_obj"],
)
def test_a_missing_local_folder_is_not_sent_to_the_hub(tmp_path, monkeypatch, missing):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="No saved folder"):
        ComponentConfig.load_pretrained(missing(tmp_path))


def test_leaves_a_folder_it_did_not_save_alone(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "model.safetensors").write_text("not ours")
    save_pretrained(tmp_path, _Model())
    assert (tmp_path / "other" / "model.safetensors").read_text() == "not ours"


class _Meta(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.empty(2, device="meta"))


def test_a_save_that_fails_partway_leaves_a_folder_that_does_not_load(tmp_path):
    save_pretrained(tmp_path, _Model(depth=2), {"module": nn.Linear(1, 1)})
    with pytest.raises(NotImplementedError):
        save_pretrained(tmp_path, _Model(depth=3), {"ok": nn.Linear(1, 1), "meta": _Meta()}, overwrite=True)
    with pytest.raises(FileNotFoundError, match="config.json"):
        ComponentConfig.load_pretrained(tmp_path)
    save_pretrained(tmp_path, _Model(depth=3))  # no spec left, so no overwrite needed
    assert _Model.load_pretrained(tmp_path)[0] == _Model(depth=3)


@pytest.mark.parametrize(
    ("modules", "overwrite", "error"),
    [
        ({}, False, FileExistsError),
        ({"../escape": nn.Linear(1, 1)}, True, ValueError),
        ({"a/b": nn.Linear(1, 1)}, True, ValueError),
        ({"module": {"w": torch.zeros(1)}}, True, TypeError),
        ({"config.json": nn.Linear(1, 1)}, True, ValueError),
        ({"README.md": nn.Linear(1, 1)}, True, ValueError),
    ],
    ids=["no_overwrite", "escaping_name", "nested_name", "not_a_module", "config_name", "card_name"],
)
def test_a_refused_save_writes_nothing(tmp_path, modules, overwrite, error):
    path = tmp_path / "export"
    save_pretrained(path, _Model(depth=2), {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    before = _files(path)
    with pytest.raises(error):
        save_pretrained(path, _Model(depth=3), modules, overwrite=overwrite)
    assert _files(path) == before
    assert list(tmp_path.iterdir()) == [path]
