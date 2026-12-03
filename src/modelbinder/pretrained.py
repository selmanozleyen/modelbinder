"""Save and load a spec with its modules' weights, in the Hugging Face Hub layout.

A folder holds ``config.json`` (the spec), one ``<name>/model.safetensors`` per module and a ``README.md``
model card. Weights go through ``safetensors.torch.save_model`` and ``load_model``, so tied weights are written once
and stay tied in a module built tied.

Share one with ``huggingface_hub.HfApi``: ``create_repo(repo_id, exist_ok=True)``, then
``upload_folder(repo_id=repo_id, folder_path=path)``. Pass the repo ID to
:meth:`~modelbinder.registry.ComponentConfig.load_pretrained` to read the config.
"""

from __future__ import annotations

import json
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

    Files are written in place, as ``huggingface_hub`` does. ``config.json`` is removed first and written last, so a
    save that fails partway leaves a folder that does not load. Other files in the folder are left alone, except the
    weights of modules an overwritten save had and this one drops.

    :raises FileExistsError: If ``path`` already holds a spec and ``overwrite`` is `False`.
    :raises ValueError: If a name is not a plain folder name or is ``config.json`` / ``README.md``, or safetensors
        cannot write a module's weights.
    :raises NotImplementedError: If a module holds meta tensors, which have no data to write.
    :raises TypeError: If a value is not an ``nn.Module``.
    :raises modelbinder.registry.PortabilityError: If the spec holds a live object.
    """
    out = Path(path).expanduser()
    document = spec.to_spec()
    modules = {} if modules is None else dict(modules)
    for name, module in modules.items():
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"Module name {name!r} is not a plain folder name.")
        if name in (CONFIG_NAME, "README.md"):
            raise ValueError(f"Module name {name!r} is taken by the export's own files.")
        if not isinstance(module, nn.Module):
            raise TypeError(f"{name!r} is a {type(module).__name__}, not an nn.Module.")
    config = out / CONFIG_NAME
    stale = []
    if config.exists():
        if not overwrite:
            raise FileExistsError(f"{config} already exists. Use overwrite=True.")
        stale = [file for file in out.glob(f"*/{WEIGHTS_NAME}") if file.parent.name not in modules]
    out.mkdir(parents=True, exist_ok=True)
    config.unlink(missing_ok=True)
    for name, module in modules.items():
        (out / name).mkdir(exist_ok=True)
        save_model(module, str(out / name / WEIGHTS_NAME), metadata={"format": "pt"})
    for file in stale:
        file.unlink()
        if not any(file.parent.iterdir()):
            file.parent.rmdir()
    (out / "README.md").write_text(_model_card(document))
    config.write_text(json.dumps(document, indent=2))


def _read_spec(path_or_repo_id: str | Path, *, revision: str | None) -> tuple[Mapping[str, object], Path]:
    """Read the spec document from a local folder or a Hub snapshot."""
    src = Path(path_or_repo_id).expanduser()
    if not src.is_dir():
        if isinstance(path_or_repo_id, Path) or src.exists() or str(path_or_repo_id).startswith((".", "/", "~")):
            raise FileNotFoundError(f"No saved folder at {src}.")
        src = Path(snapshot_download(str(path_or_repo_id), revision=revision))
    return json.loads((src / CONFIG_NAME).read_text()), src


def load_module(module: nn.Module, folder: str | Path, name: str = "module", *, strict: bool = True) -> nn.Module:
    """Load the weights saved as ``name`` in ``folder`` into ``module`` and return it.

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
