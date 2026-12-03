"""Save and load a spec with its modules' weights, in the Hugging Face Hub layout.

A folder holds ``config.json`` (the spec), one ``<name>/model.safetensors`` per module and a ``README.md``
model card. Weights go through ``safetensors.torch.save_model`` and ``load_model``, so tied weights are written once
and stay tied in a module built tied. Each spec carries its component's version; a newer install reads an older spec
through :meth:`~modelbinder.registry.ComponentConfig.migrate_spec`, and an older install refuses a newer one.

Share one with ``huggingface_hub.HfApi``: ``create_repo(repo_id, exist_ok=True)``, then
``upload_folder(repo_id=repo_id, folder_path=path)``. Pass the repo ID to
:meth:`~modelbinder.registry.ComponentConfig.load_pretrained` to read the config.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping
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

    :raises FileExistsError: If ``path`` already holds a spec and ``overwrite`` is `False`, or the staging directory
        exists because another save is running or one was interrupted.
    :raises ValueError: If a name is not a plain folder name or is ``config.json`` / ``README.md``, or safetensors
        cannot write a module's weights.
    :raises NotImplementedError: If a module holds meta tensors, which have no data to write.
    :raises TypeError: If a value is not an ``nn.Module``.
    :raises modelbinder.registry.PortabilityError: If the spec holds a live object.
    """
    out = Path(path).resolve()
    document = spec.to_spec()
    modules = {} if modules is None else dict(modules)
    for name, module in modules.items():
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"State name {name!r} is not a plain folder name.")
        if name in (CONFIG_NAME, "README.md"):
            raise ValueError(f"State name {name!r} is taken by the export's own files.")
        if not isinstance(module, nn.Module):
            raise TypeError(f"{name!r} is a {type(module).__name__}, not an nn.Module.")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_name(f".{out.name}.modelbinder-save")
    try:
        staging.mkdir()  # One writer per destination, including the overwrite check.
    except FileExistsError:
        raise FileExistsError(
            f"{staging} exists: another save to {out} is running, or one was interrupted. "
            "If no save is running, check it for files to keep, then delete it."
        ) from None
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
    keep_backup = False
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
        failures = _roll_back(
            [lambda f=file: (out / f).unlink() for file in reversed(published)]
            + [lambda f=file: os.replace(backup / f, out / f) for file in reversed(previous)]
            + [d.rmdir for d in reversed(created_dirs)]
        )
        if failures:
            keep_backup = True
            error.add_note(
                f"Could not restore the previous export ({'; '.join(map(str, failures))}). "
                f"Check {backup} for its saved files."
            )
        raise
    finally:
        if not keep_backup:
            shutil.rmtree(backup, ignore_errors=True)
    for file in previous:  # a module the new export drops leaves its folder empty
        if file.parent != Path(".") and file not in files and not any((out / file.parent).iterdir()):
            (out / file.parent).rmdir()


def _roll_back(steps: list[Callable[[], object]]) -> list[OSError]:
    """Run every step, so one failed restore does not stop the others; return the failures."""
    failures = []
    for step in steps:
        try:
            step()
        except OSError as e:
            failures.append(e)
    return failures


def _read_spec(path_or_repo_id: str | Path, *, revision: str | None) -> tuple[Mapping[str, object], Path]:
    """Read the spec document from a local folder or a Hub snapshot."""
    src = Path(path_or_repo_id).expanduser()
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
