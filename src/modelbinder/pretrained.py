"""Save and load a spec with its modules' weights, in the Hugging Face Hub layout.

A folder holds ``config.json`` (the spec), one ``<name>/model.safetensors`` per module and a ``README.md``
model card. Weights go through ``safetensors.torch.save_model`` and ``load_model``, so tied weights are written once
and stay tied in a module built tied. A folder reads back under the package versions that wrote it.

Share one with ``huggingface_hub.HfApi``: ``create_repo(repo_id, exist_ok=True)``, then
``upload_folder(repo_id=repo_id, folder_path=path)``; :func:`load_pretrained` takes the repo id.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, overload

from huggingface_hub import snapshot_download
from safetensors.torch import load_model, save_model
from torch import nn

from modelbinder.registry import Component

__all__ = ["save_pretrained", "load_pretrained", "load_module"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


def save_pretrained(
    path: str | Path,
    spec: Component,
    modules: Mapping[str, nn.Module] | None = None,
    *,
    overwrite: bool = False,
) -> None:
    """Writes ``spec`` and the weights of each named module (e.g. ``{"module": model.module}``) to the folder ``path``.

    The weights are written to a temporary folder first, so a failure leaves an earlier save intact.

    :raises FileExistsError: If ``path`` already holds a spec and ``overwrite`` is `False`.
    :raises ValueError: If a name is not a plain folder name, or safetensors cannot write a module's weights.
    :raises TypeError: If a value is not an ``nn.Module``.
    :raises modelbinder.registry.PortabilityError: If the spec holds a live object.
    """
    out = Path(path)
    document = spec.to_spec()
    modules = dict(modules or {})
    for name, module in modules.items():
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"State name {name!r} is not a plain folder name.")
        if not isinstance(module, nn.Module):
            raise TypeError(f"{name!r} is a {type(module).__name__}, not an nn.Module.")
    if (out / CONFIG_NAME).exists() and not overwrite:
        raise FileExistsError(f"{out / CONFIG_NAME} already exists. Use overwrite=True.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:  # same filesystem, so the moves below are atomic
        for name, module in modules.items():
            (Path(staging) / name).mkdir()
            save_model(module, str(Path(staging) / name / WEIGHTS_NAME), metadata={"format": "pt"})
        if (out / CONFIG_NAME).exists():  # a module left from the earlier save would load back with this one
            for stale in out.glob(f"*/{WEIGHTS_NAME}"):
                stale.unlink()
        out.mkdir(exist_ok=True)
        for name in modules:
            (out / name).mkdir(exist_ok=True)
            os.replace(Path(staging) / name / WEIGHTS_NAME, out / name / WEIGHTS_NAME)
    (out / CONFIG_NAME).write_text(json.dumps(document, indent=2))
    (out / "README.md").write_text(_model_card(document))


@overload
def load_pretrained(path_or_repo_id: str | Path, *, revision: str | None = None) -> tuple[Component, Path]: ...
@overload
def load_pretrained[C: Component](
    path_or_repo_id: str | Path, cls: type[C], *, revision: str | None = None
) -> tuple[C, Path]: ...
def load_pretrained(
    path_or_repo_id: str | Path, cls: type[Component] = Component, *, revision: str | None = None
) -> tuple[Component, Path]:
    """The spec saved in a local folder, or in a Hub repo (``"org/name"``), and the local folder holding it.

    Build the modules from the spec, then fill each with :func:`load_module`.

    :raises TypeError: If the spec is not a ``cls``.
    """
    src = Path(path_or_repo_id)
    if not src.is_dir():
        if isinstance(path_or_repo_id, Path) or src.exists() or str(path_or_repo_id).startswith((".", "/", "~")):
            raise FileNotFoundError(f"No saved folder at {src}.")
        src = Path(snapshot_download(str(path_or_repo_id), revision=revision))
    spec = Component.from_spec(json.loads((src / CONFIG_NAME).read_text()))
    if not isinstance(spec, cls):
        raise TypeError(f"{path_or_repo_id} holds a {type(spec).__name__}, not a {cls.__name__}.")
    return spec, src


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
    return f"---\nlibrary_name: modelbinder\ntags:\n{tags}\n---\n\nLoad with `modelbinder.pretrained.load_pretrained(repo_id)`.\n"


def _types(value: Any) -> set[str]:
    """Every component type a spec names, nested ones included."""
    if isinstance(value, Mapping):
        own = {value["type"]} if isinstance(value.get("type"), str) else set()
        return own.union(*(_types(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_types(v) for v in value))
    return set()
