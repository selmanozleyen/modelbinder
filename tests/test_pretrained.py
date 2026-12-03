"""A spec and its modules' weights round-trip through a Hub-layout folder, locally or via a repo id."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from huggingface_hub import ModelCard
from pydantic import ValidationError
from safetensors import safe_open
from torch import nn

from modelbinder import registry
from modelbinder.pretrained import load_module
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


def _files(path: Path) -> dict[Path, bytes | None]:
    return {p.relative_to(path): p.read_bytes() if p.is_file() else None for p in path.rglob("*")}


def test_round_trips_spec_and_modules(tmp_path):
    spec, linear = _Model(depth=3), nn.Linear(3, 2)
    spec.save_folder(tmp_path, {"module": linear})

    loaded, folder = ComponentConfig.load_folder(tmp_path)
    assert loaded == spec and folder == tmp_path
    torch.testing.assert_close(load_module(nn.Linear(3, 2), folder).state_dict(), linear.state_dict(), rtol=0, atol=0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md", "config.json", "module"]


def test_loads_as_the_expected_family(tmp_path):
    _Model().save_folder(tmp_path)
    assert _Model.load_folder(tmp_path)[0] == _Model()
    with pytest.raises(ValidationError, match="is not a _Head"):
        _Head.load_folder(tmp_path)


def test_loads_a_hub_snapshot_at_the_requested_revision(tmp_path, monkeypatch):
    _Model().save_folder(tmp_path)

    def snapshot_download(repo_id, *, revision):
        assert (repo_id, revision) == ("org/model", "test-revision")
        return str(tmp_path)

    monkeypatch.setattr(registry, "snapshot_download", snapshot_download)
    assert _Model.load_folder("org/model", revision="test-revision") == (_Model(), tmp_path)


def test_tied_weights_are_written_once_and_stay_tied(tmp_path):
    model = _Tied()
    _Model().save_folder(tmp_path, {"module": model})
    with safe_open(tmp_path / "module" / "model.safetensors", "pt") as f:
        assert len(list(f.keys())) == 1
    torch.testing.assert_close(load_module(_Tied(), tmp_path).state_dict(), model.state_dict(), rtol=0, atol=0)


def test_loading_into_other_keys_fails_unless_not_strict(tmp_path):
    linear = nn.Linear(3, 2)
    _Model().save_folder(tmp_path, {"module": linear})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_module(nn.Linear(3, 2, bias=False), tmp_path)
    no_bias = nn.Linear(3, 2, bias=False)
    load_module(no_bias, tmp_path, strict=False)
    assert torch.equal(no_bias.weight, linear.weight)
    with pytest.raises(FileNotFoundError, match="No weights named 'ema'"):
        load_module(nn.Linear(3, 2), tmp_path, "ema")


def test_model_card_tags_every_type(tmp_path):
    _Model().save_folder(tmp_path)
    card = ModelCard.load(tmp_path / "README.md")
    assert card.data.to_dict() == {
        "library_name": "modelbinder",
        "tags": ["modelbinder", "tests.pretrained.head", "tests.pretrained.model"],
    }


@component("tests.pretrained.carded")
class _Carded(ComponentConfig):
    def generate_model_card(self) -> ModelCard:
        return ModelCard("---\nlibrary_name: mypkg\n---\n\nLoad with `mypkg.load(repo_id)`.\n")


def test_a_family_writes_its_own_model_card(tmp_path):
    _Carded().save_folder(tmp_path)
    card = ModelCard.load(tmp_path / "README.md")
    assert card.data.to_dict() == {"library_name": "mypkg"} and "mypkg.load" in card.text


def test_overwrite_drops_modules_of_the_earlier_save(tmp_path):
    _Model().save_folder(tmp_path, {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    _Model().save_folder(tmp_path, {"module": nn.Linear(1, 1)}, overwrite=True)
    assert sorted(p.parent.name for p in tmp_path.glob("*/model.safetensors")) == ["module"]
    assert not (tmp_path / "old").exists()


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
    monkeypatch.setattr(registry, "snapshot_download", None)  # a call would fail here, not reach the network
    with pytest.raises(FileNotFoundError, match="No saved folder"):
        ComponentConfig.load_folder(missing(tmp_path))


def test_keeps_an_existing_model_card_and_files_it_did_not_write(tmp_path):
    (tmp_path / "README.md").write_text("my card")
    _Model().save_folder(tmp_path, {"old": nn.Linear(1, 1)})
    (tmp_path / "old" / "notes.txt").write_text("mine")
    _Model(depth=2).save_folder(tmp_path, overwrite=True)
    assert (tmp_path / "README.md").read_text() == "my card"
    assert sorted(p.name for p in (tmp_path / "old").iterdir()) == ["notes.txt"]


class _Meta(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.empty(2, device="meta"))


def test_a_save_that_fails_partway_leaves_a_folder_that_does_not_load(tmp_path):
    _Model(depth=2).save_folder(tmp_path, {"module": nn.Linear(1, 1)})
    with pytest.raises(NotImplementedError):
        _Model(depth=3).save_folder(tmp_path, {"ok": nn.Linear(1, 1), "meta": _Meta()}, overwrite=True)
    with pytest.raises(FileNotFoundError, match="config.json"):
        ComponentConfig.load_folder(tmp_path)
    _Model(depth=3).save_folder(tmp_path)  # no spec left, so no overwrite needed
    assert _Model.load_folder(tmp_path)[0] == _Model(depth=3)
    assert list(tmp_path.glob("*/model.safetensors")) == []  # no weights left from either earlier save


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
    _Model(depth=2).save_folder(path, {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    before = _files(path)
    with pytest.raises(error):
        _Model(depth=3).save_folder(path, modules, overwrite=overwrite)
    assert _files(path) == before
    assert list(tmp_path.iterdir()) == [path]
