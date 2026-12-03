"""Save and load a spec with its modules' weights, in the Hugging Face Hub layout.

A folder holds ``config.json`` (the spec), one ``<name>/model.safetensors`` per module and a ``README.md``
model card. Weights go through ``safetensors.torch.save_model`` and ``load_model``, so tied weights are written once
and stay tied in a module built tied. A folder reads back under the package versions that wrote it.

Share one with ``huggingface_hub.HfApi``: ``create_repo(repo_id, exist_ok=True)``, then
``upload_folder(repo_id=repo_id, folder_path=path)``. Pass the repo ID to
:meth:`~modelbinder.registry.ComponentConfig.load_pretrained` to read the config.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from safetensors.torch import load_model, save_model
from torch import nn

from modelbinder.registry import ComponentConfig

__all__ = ["save_pretrained", "load_module"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


def save_pretrained(
    path: str | Path,
    spec: ComponentConfig,
    modules: Mapping[str, nn.Module] | None = None,
    *,
    overwrite: bool = False,
) -> None:
    """Writes ``spec`` and the weights of each named module (e.g. ``{"module": model.module}``) to the folder ``path``.

    The export is staged before the destination is updated. If publishing raises, the earlier files
    are restored. An interrupted save can leave the staging directory next to the destination.

    :raises FileExistsError: If ``path`` already holds a spec and ``overwrite`` is `False`, or a save is in progress.
    :raises ValueError: If a name is not a plain folder name, or safetensors cannot write a module's weights.
    :raises TypeError: If a value is not an ``nn.Module``.
    :raises modelbinder.registry.PortabilityError: If the spec holds a live object.
    """
    out = Path(path).resolve()
    document = spec.to_spec()
    modules = dict(modules or {})
    for name, module in modules.items():
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"State name {name!r} is not a plain folder name.")
        if not isinstance(module, nn.Module):
            raise TypeError(f"{name!r} is a {type(module).__name__}, not an nn.Module.")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_name(f".{out.name}.modelbinder-save")
    staging.mkdir()  # One writer per destination, including the overwrite check.
    backup = staging / "previous"
    try:
        if (out / CONFIG_NAME).exists() and not overwrite:
            raise FileExistsError(f"{out / CONFIG_NAME} already exists. Use overwrite=True.")
        files = [Path(name) / WEIGHTS_NAME for name in modules]
        files.extend((Path("README.md"), Path(CONFIG_NAME)))
        new = staging / "new"
        new.mkdir()
        for name, module in modules.items():
            (new / name).mkdir()
            save_model(module, str(new / name / WEIGHTS_NAME), metadata={"format": "pt"})
        (new / CONFIG_NAME).write_text(json.dumps(document, indent=2))
        (new / "README.md").write_text(_model_card(document))
        _publish(out, new, backup, files)
    finally:
        if not backup.exists():  # Keep the original files if rollback itself failed.
            shutil.rmtree(staging, ignore_errors=True)


def _publish(out: Path, new: Path, backup: Path, files: list[Path]) -> None:
    """Replace the managed files and roll back moves if publishing fails."""
    previous = []
    published = []
    created_dirs = []
    cleanup_backup = True
    try:
        for folder in dict.fromkeys((out, *(out / file.parent for file in files))):
            if folder.is_symlink():
                raise FileExistsError(f"Cannot save into symlinked module folder {folder}.")
            if not folder.is_dir():
                folder.mkdir()
                created_dirs.append(folder)
        old_files = dict.fromkeys(files)
        if (out / CONFIG_NAME).exists():
            old_files.update(
                dict.fromkeys(
                    file.relative_to(out) for file in out.glob(f"*/{WEIGHTS_NAME}") if not file.parent.is_symlink()
                )
            )
        for file in old_files:
            target = out / file
            if target.is_dir() and not target.is_symlink():
                raise IsADirectoryError(target)
            if target.exists() or target.is_symlink():
                (backup / file).parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, backup / file)
                previous.append(file)
        for file in files:
            os.replace(new / file, out / file)
            published.append(file)
    except BaseException as error:
        cleanup_backup = False
        try:
            for file in reversed(published):
                (out / file).unlink()
            for file in reversed(previous):
                os.replace(backup / file, out / file)
            for directory in reversed(created_dirs):
                directory.rmdir()
        except OSError as rollback_error:
            error.add_note(f"Could not restore the previous export. Check {backup} for its saved files.")
            raise error from rollback_error
        cleanup_backup = True
        raise
    finally:
        if cleanup_backup:
            shutil.rmtree(backup, ignore_errors=True)


def _read_spec(path_or_repo_id: str | Path, *, revision: str | None) -> tuple[Mapping[str, object], Path]:
    """Read the spec document from a local folder or a Hub snapshot."""
    src = Path(path_or_repo_id)
    if not src.is_dir():
        if isinstance(path_or_repo_id, Path) or src.exists() or str(path_or_repo_id).startswith((".", "/", "~")):
            raise FileNotFoundError(f"No saved folder at {src}.")
        src = Path(snapshot_download(str(path_or_repo_id), revision=revision))
    return json.loads((src / CONFIG_NAME).read_text()), src


def load_module(module: nn.Module, folder: str | Path, name: str = "module", *, strict: bool = True) -> nn.Module:
    """Load the weights saved as ``name`` in ``folder`` into ``module``, on CPU, and return it.

    :raises FileNotFoundError: If ``folder`` holds no weights under ``name``.
    :raises RuntimeError: If ``strict`` and the module's keys differ from the saved ones.
    """
    file = Path(folder) / name / WEIGHTS_NAME
    if not file.is_file():
        raise FileNotFoundError(f"No weights named {name!r} in {folder}.")
    load_model(module, file, strict=strict)
    return module


def _model_card(document: Mapping[str, Any]) -> str:
    tags = "\n".join(f"- {json.dumps(tag)}" for tag in ["modelbinder", *sorted(_types(document))])
    return f"---\nlibrary_name: modelbinder\ntags:\n{tags}\n---\n\nLoad with `modelbinder.registry.ComponentConfig.load_pretrained(repo_id)`.\n"


def _types(value: Any) -> set[str]:
    """Every component type a spec names, nested ones included."""
    if isinstance(value, Mapping):
        own = {value["type"]} if isinstance(value.get("type"), str) else set()
        return own.union(*(_types(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_types(v) for v in value))
    return set()
