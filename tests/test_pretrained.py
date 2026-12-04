"""A spec and its modules' weights round-trip through a Hub-layout folder, locally or via a repo id."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub.utils import HFValidationError, RepositoryNotFoundError
from pydantic import ValidationError
from safetensors import safe_open
from torch import nn

from modelbinder import pretrained
from modelbinder.pretrained import PretrainedConfig, load_modules
from modelbinder.registry import ComponentConfig, component


@component("tests.pretrained.head")
class _Head(ComponentConfig):
    width: int = 2


@component("tests.pretrained.model")
class _Model(PretrainedConfig):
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

    loaded, folder = PretrainedConfig.load_folder(tmp_path)
    assert loaded == spec and folder == tmp_path
    restored = nn.Linear(3, 2)
    assert load_modules(folder, {"module": restored}) == ([], [])
    torch.testing.assert_close(restored.state_dict(), linear.state_dict(), rtol=0, atol=0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "module"]  # no model card by default


def test_loads_as_the_expected_family(tmp_path):
    _Model().save_folder(tmp_path)
    assert _Model.load_folder(tmp_path)[0] == _Model()
    with pytest.raises(ValidationError, match="is not a _Carded"):
        _Carded.load_folder(tmp_path)


def test_loads_a_hub_snapshot_at_the_requested_revision(tmp_path, monkeypatch):
    _Model().save_folder(tmp_path)

    def snapshot_download(repo_id, *, revision, allow_patterns):
        assert (repo_id, revision) == ("org/model", "test-revision")
        assert allow_patterns == ["config.json", "*/model.safetensors"]  # not the card or other files
        return str(tmp_path)

    monkeypatch.setattr(pretrained, "snapshot_download", snapshot_download)
    assert _Model.load_folder("org/model", revision="test-revision") == (_Model(), tmp_path)


@pytest.mark.parametrize(
    "error",
    [RepositoryNotFoundError("Repository Not Found", response=Mock()), HFValidationError("not a repo id")],
    ids=["no_such_repo", "not_a_repo_id"],
)
def test_a_string_that_is_neither_a_folder_nor_a_repo_names_both(tmp_path, monkeypatch, error):
    def snapshot_download(repo_id, **kwargs):
        raise error

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pretrained, "snapshot_download", snapshot_download)
    with pytest.raises(FileNotFoundError, match="No local folder runs/best, and no Hub repo 'runs/best'"):
        PretrainedConfig.load_folder("runs/best")


def test_a_revision_is_refused_for_a_local_folder(tmp_path):
    _Model().save_folder(tmp_path)
    with pytest.raises(ValueError, match="is a local folder"):
        PretrainedConfig.load_folder(tmp_path, revision="v1")


def test_tied_weights_are_written_once_and_stay_tied(tmp_path):
    model = _Tied()
    _Model().save_folder(tmp_path, {"module": model})
    with safe_open(tmp_path / "module" / "model.safetensors", "pt") as f:
        assert len(list(f.keys())) == 1
    restored = _Tied()
    load_modules(tmp_path, {"module": restored})
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)


def test_loading_into_other_keys_fails_unless_not_strict(tmp_path):
    linear = nn.Linear(3, 2)
    _Model().save_folder(tmp_path, {"module": linear})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_modules(tmp_path, {"module": nn.Linear(3, 2, bias=False)})
    no_bias = nn.Linear(3, 2, bias=False)
    assert load_modules(tmp_path, {"module": no_bias}, strict=False) == ([], ["module.bias"])
    assert torch.equal(no_bias.weight, linear.weight)
    nested = nn.Sequential(nn.Linear(3, 2))  # loads nothing, which only the returned keys show
    missing, unexpected = load_modules(tmp_path, {"module": nested}, strict=False)
    assert (missing, unexpected) == (["module.0.bias", "module.0.weight"], ["module.bias", "module.weight"])


def test_not_strict_loads_a_subset_of_the_modules(tmp_path):
    head = nn.Linear(1, 1)
    _Model().save_folder(tmp_path, {"module": nn.Linear(1, 1), "head": head})
    restored = nn.Linear(1, 1)
    load_modules(tmp_path, {"head": restored}, strict=False)
    assert torch.equal(restored.weight, head.weight)


@pytest.mark.parametrize(
    ("names", "strict", "error", "match"),
    [
        (["module", "ema"], True, FileNotFoundError, r"No weights named \['ema'\]"),
        (["module", "ema"], False, FileNotFoundError, r"No weights named \['ema'\]"),
        (["module"], True, ValueError, r"also holds weights \['head'\]"),
    ],
    ids=["missing", "missing_not_strict", "extra"],
)
def test_mismatched_names_load_nothing(tmp_path, names, strict, error, match):
    _Model().save_folder(tmp_path, {"module": nn.Linear(1, 1), "head": nn.Linear(1, 1)})
    modules = {name: nn.Linear(1, 1) for name in names}
    before = {name: module.weight.clone() for name, module in modules.items()}
    with pytest.raises(error, match=match):
        load_modules(tmp_path, modules, strict=strict)
    assert all(torch.equal(module.weight, before[name]) for name, module in modules.items())


@component("tests.pretrained.carded")
class _Carded(PretrainedConfig):
    def generate_model_card(self) -> str:
        return "---\nlibrary_name: mypkg\n---\n\nLoad with `mypkg.load(repo_id)`.\n"


def test_a_family_writes_its_own_model_card(tmp_path):
    _Carded().save_folder(tmp_path)
    assert (tmp_path / "README.md").read_text() == _Carded().generate_model_card()


def test_only_an_overwrite_drops_weights_it_is_not_writing(tmp_path):
    (tmp_path / "stray").mkdir()
    (tmp_path / "stray" / "model.safetensors").write_bytes(b"not ours")
    _Model().save_folder(tmp_path, {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    assert (tmp_path / "stray" / "model.safetensors").read_bytes() == b"not ours"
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
    monkeypatch.setattr(pretrained, "snapshot_download", None)  # a call would fail here, not reach the network
    with pytest.raises(FileNotFoundError, match="No saved folder"):
        PretrainedConfig.load_folder(missing(tmp_path))


def test_keeps_an_existing_model_card_and_files_it_did_not_write(tmp_path):
    (tmp_path / "README.md").write_text("my card")
    _Carded().save_folder(tmp_path, {"old": nn.Linear(1, 1)})
    (tmp_path / "old" / "notes.txt").write_text("mine")
    _Carded().save_folder(tmp_path, overwrite=True)
    assert (tmp_path / "README.md").read_text() == "my card"
    assert sorted(p.name for p in (tmp_path / "old").iterdir()) == ["notes.txt"]


class _Meta(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.empty(2, device="meta"))


@pytest.mark.parametrize(
    ("modules", "overwrite", "error"),
    [
        ({}, False, FileExistsError),
        ({"../escape": nn.Linear(1, 1)}, True, ValueError),
        ({"a/b": nn.Linear(1, 1)}, True, ValueError),
        ({"module": {"w": torch.zeros(1)}}, True, TypeError),
        ({"config.json": nn.Linear(1, 1)}, True, ValueError),
        ({"README.md": nn.Linear(1, 1)}, True, ValueError),
        ({"Module": nn.Linear(1, 1)}, True, ValueError),
        ({"module": nn.Linear(1, 1), "meta": _Meta()}, True, NotImplementedError),
    ],
    ids=[
        "no_overwrite",
        "escaping_name",
        "nested_name",
        "not_a_module",
        "config_name",
        "card_name",
        "uppercase_name",
        "fails_while_writing",
    ],
)
def test_a_failed_save_changes_nothing(tmp_path, modules, overwrite, error):
    path = tmp_path / "export"
    _Model(depth=2).save_folder(path, {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    before = _files(path)
    with pytest.raises(error):
        _Model(depth=3).save_folder(path, modules, overwrite=overwrite)
    assert _files(path) == before
    assert list(tmp_path.iterdir()) == [path]


def test_a_failed_move_leaves_a_folder_that_does_not_load(tmp_path, monkeypatch):
    modules = {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)}
    _Model(depth=2).save_folder(tmp_path, modules)
    replace, moved = os.replace, []

    def fail_second(src, dst):
        moved.append(dst)
        if len(moved) == 2:
            raise OSError("disk gone")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="disk gone"):
        _Model(depth=3).save_folder(tmp_path, modules, overwrite=True)
    with pytest.raises(FileNotFoundError, match="config.json"):  # not the old config with half of the new weights
        PretrainedConfig.load_folder(tmp_path)


def test_a_save_removes_what_a_killed_save_left(tmp_path):
    (tmp_path / ".save-killed").mkdir()
    (tmp_path / ".save-killed" / "module").write_bytes(b"weights")
    _Model().save_folder(tmp_path, {"module": nn.Linear(1, 1)})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "module"]
