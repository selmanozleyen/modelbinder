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


def _equal(a: nn.Module, b: nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_round_trips_spec_and_modules(tmp_path):
    spec, linear = _Model(depth=3), nn.Linear(3, 2)
    save_pretrained(tmp_path, spec, {"module": linear})

    loaded, folder = ComponentConfig.load_pretrained(tmp_path)
    assert loaded == spec and folder == tmp_path
    assert _equal(load_module(nn.Linear(3, 2), folder), linear)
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
    assert _equal(load_module(_Tied(), tmp_path), model)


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
    assert not (tmp_path / "old").exists()


def test_overwrite_keeps_the_earlier_export_when_a_module_path_is_blocked(tmp_path):
    path = tmp_path / "export"
    first = nn.Linear(1, 1)
    save_pretrained(path, _Model(depth=2), {"module": first})
    (path / "blocked").write_text("unrelated file")

    with pytest.raises(FileExistsError, match="blocked"):
        save_pretrained(path, _Model(depth=3), {"blocked": nn.Linear(1, 1)}, overwrite=True)

    assert _Model.load_pretrained(path)[0] == _Model(depth=2)
    assert _equal(load_module(nn.Linear(1, 1), path), first)
    assert (path / "blocked").read_text() == "unrelated file"
    assert list(tmp_path.iterdir()) == [path]


def test_overwrite_rolls_back_after_publishing_some_files(tmp_path, monkeypatch):
    path = tmp_path / "export"
    save_pretrained(path, _Model(depth=2), {"module": nn.Linear(1, 1), "old": nn.Linear(1, 1)})
    before = {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()}
    replace = pretrained.os.replace

    def fail_config_publish(source, destination):
        if Path(source).parent.name == "new" and Path(destination) == path / "config.json":
            raise OSError("failed to publish config")
        replace(source, destination)

    monkeypatch.setattr(pretrained.os, "replace", fail_config_publish)
    with pytest.raises(OSError, match="failed to publish config"):
        save_pretrained(path, _Model(depth=3), {"new_module": nn.Linear(1, 1)}, overwrite=True)

    assert {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()} == before
    assert not (path / "new_module").exists()
    assert list(tmp_path.iterdir()) == [path]


def test_overwrite_keeps_the_backup_if_rollback_fails(tmp_path, monkeypatch):
    path = tmp_path / "export"
    save_pretrained(path, _Model(depth=2), {"module": nn.Linear(1, 1)})
    config = (path / "config.json").read_bytes()
    others = {name: (path / name).read_bytes() for name in ("README.md", "module/model.safetensors")}
    replace = pretrained.os.replace

    def fail_config_replace(source, destination):
        if Path(destination) == path / "config.json":
            raise OSError("failed to replace config")
        replace(source, destination)

    monkeypatch.setattr(pretrained.os, "replace", fail_config_replace)
    with pytest.raises(OSError, match="failed to replace config") as error:
        save_pretrained(path, _Model(depth=3), overwrite=True)

    backup = tmp_path / ".export.modelbinder-save" / "previous"
    assert str(backup) in error.value.__notes__[0]
    assert (backup / "config.json").read_bytes() == config
    assert {name: (path / name).read_bytes() for name in others} == others  # the other restores still ran
    monkeypatch.setattr(pretrained.os, "replace", replace)
    with pytest.raises(FileExistsError, match="one was interrupted"):
        save_pretrained(path, _Model(depth=3), overwrite=True)


def test_concurrent_save_cannot_replace_the_same_export(tmp_path, monkeypatch):
    path = tmp_path / "export"
    serialize = pretrained.save_model

    def try_second_save(module, filename, *, metadata):
        with pytest.raises(FileExistsError, match="modelbinder-save"):
            save_pretrained(path, _Model(depth=3), overwrite=True)
        serialize(module, filename, metadata=metadata)

    monkeypatch.setattr(pretrained, "save_model", try_second_save)
    save_pretrained(path, _Model(depth=2), {"module": nn.Linear(1, 1)})
    assert _Model.load_pretrained(path)[0] == _Model(depth=2)


def test_a_home_relative_folder_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_pretrained(tmp_path / "exp", _Model())
    assert _Model.load_pretrained("~/exp") == (_Model(), tmp_path / "exp")


def test_a_missing_local_folder_is_not_sent_to_the_hub(tmp_path):
    for missing in (tmp_path / "nope", "./nope", "/nope"):
        with pytest.raises(FileNotFoundError, match="No saved folder"):
            ComponentConfig.load_pretrained(missing)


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
        ({"config.json": nn.Linear(1, 1)}, ValueError),
        ({"README.md": nn.Linear(1, 1)}, ValueError),
        ({"ok": nn.Linear(1, 1), "meta": _Meta()}, NotImplementedError),
    ],
    ids=["escaping_name", "nested_name", "not_a_module", "config_name", "card_name", "unwritable_weights"],
)
def test_a_bad_save_leaves_the_earlier_save_intact(tmp_path, modules, error):
    linear = nn.Linear(1, 1)
    save_pretrained(tmp_path, _Model(depth=2), {"module": linear})
    with pytest.raises(error):
        save_pretrained(tmp_path, _Model(depth=3), modules, overwrite=True)
    spec, folder = ComponentConfig.load_pretrained(tmp_path)
    assert spec == _Model(depth=2)
    assert _equal(load_module(nn.Linear(1, 1), folder), linear)
    assert not (tmp_path.parent / "escape").exists()
    assert not tmp_path.with_name(f".{tmp_path.name}.modelbinder-save").exists()
