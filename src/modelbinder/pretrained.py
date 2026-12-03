"""Save and load a spec with its weights, in the Hugging Face Hub layout.

A folder holds ``config.json`` (the spec), one ``<name>/model.safetensors`` per state and a ``README.md``
model card. Tied weights (several names for one tensor) are written once and come back as one tensor under every
name, so a state dict loads strictly. A folder reads back under the package versions that wrote it.

Share one with ``huggingface_hub.HfApi``: ``create_repo(repo_id, exist_ok=True)``, then
``upload_folder(repo_id=repo_id, folder_path=path)``; :func:`load_pretrained` takes the repo id.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from safetensors.torch import save as to_bytes

from modelbinder.registry import Component

__all__ = ["save_pretrained", "load_pretrained"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
ALIASES_KEY = "modelbinder.aliases"  # safetensors metadata: JSON {alias: name written}


def save_pretrained(
    path: str | Path,
    spec: Component,
    states: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    *,
    overwrite: bool = False,
) -> None:
    """Writes ``spec`` and each named state (e.g. ``{"module": module.state_dict()}``) to the folder ``path``.

    Everything is checked before the folder is touched. Names for the same tensor (tied weights: same memory, offset,
    shape, strides and dtype) are written once, as the alphabetically first name, and the others recorded as aliases.
    Tensors that only partly overlap in memory are refused.

    :raises FileExistsError: If ``path`` already holds a spec and ``overwrite`` is `False`.
    :raises ValueError: If a state name is not a plain folder name, or two of its tensors partly overlap.
    :raises modelbinder.registry.PortabilityError: If the spec holds a live object.
    """
    out = Path(path)
    document = spec.to_spec()
    files = {name: _file_bytes(*_checked(name, state)) for name, state in (states or {}).items()}
    if (out / CONFIG_NAME).exists():
        if not overwrite:
            raise FileExistsError(f"{out / CONFIG_NAME} already exists. Use overwrite=True.")
        for stale in out.glob(f"*/{WEIGHTS_NAME}"):  # a state left from the earlier save would load back with this one
            stale.unlink()
    out.mkdir(parents=True, exist_ok=True)
    (out / CONFIG_NAME).write_text(json.dumps(document, indent=2))
    for name, data in files.items():
        (out / name).mkdir(exist_ok=True)
        (out / name / WEIGHTS_NAME).write_bytes(data)
    (out / "README.md").write_text(_model_card(document))


def load_pretrained(
    path_or_repo_id: str | Path, *, revision: str | None = None
) -> tuple[Component, dict[str, dict[str, torch.Tensor]]]:
    """The spec and the named states saved in a local folder, or in a Hub repo (``"org/name"``)."""
    src = Path(path_or_repo_id)
    if not src.is_dir():
        if isinstance(path_or_repo_id, Path) or src.exists() or str(path_or_repo_id).startswith((".", "/", "~")):
            raise FileNotFoundError(f"No saved folder at {src}.")
        src = Path(snapshot_download(str(path_or_repo_id), revision=revision))
    spec = Component.from_spec(json.loads((src / CONFIG_NAME).read_text()))
    return spec, {f.parent.name: _load_state(f) for f in src.glob(f"*/{WEIGHTS_NAME}")}


def _load_state(file: Path) -> dict[str, torch.Tensor]:
    """The tensors in ``file``, each alias bound to the tensor it names."""
    state = load_file(file)
    with safe_open(file, "pt") as f:
        metadata = f.metadata() or {}
    aliases = json.loads(metadata.get(ALIASES_KEY, "{}"))
    if not (isinstance(aliases, dict) and all(isinstance(v, str) for v in aliases.values())):
        raise ValueError(f"{file}: {ALIASES_KEY} is not a mapping of names.")
    for alias, name in aliases.items():
        if alias in state or name not in state:
            raise ValueError(f"{file}: alias {alias!r} -> {name!r} does not match the tensors stored.")
        state[alias] = state[name]
    # safetensors' save_model and huggingface_hub's save_torch_state_dict write ties as {dropped: kept}
    for alias, name in metadata.items():
        if alias not in state and name in state:
            state[alias] = state[name]
    return state


def _file_bytes(written: dict[str, torch.Tensor], aliases: dict[str, str]) -> bytes:
    """The safetensors file for one state, built in memory so a failure leaves the folder untouched."""
    return to_bytes(written, {"format": "pt"} | ({ALIASES_KEY: json.dumps(aliases)} if aliases else {}))


def _checked(name: str, state: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """The tensors of ``state`` to write, contiguous, and ``{alias: name written}`` for its tied names."""
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError(f"State name {name!r} is not a plain folder name.")
    if not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise TypeError(f"State {name!r} holds values that are not tensors.")
    # conj/neg views are lazy flags over the same memory; resolve them so they are neither written raw nor tied
    state = {k: v.resolve_conj().resolve_neg() for k, v in state.items()}
    written: dict[str, torch.Tensor] = {}
    aliases: dict[str, str] = {}
    by_storage: dict[tuple[torch.device, int], list[str]] = defaultdict(list)
    for key in sorted(state):
        if state[key].numel():
            by_storage[state[key].device, state[key].untyped_storage().data_ptr()].append(key)
        else:
            written[key] = state[key]
    for keys in by_storage.values():
        first: dict[tuple, str] = {}  # one view of the storage -> the first name holding it
        spans = []
        for key in keys:
            t = state[key]
            view = (t.dtype, t.storage_offset(), tuple(t.shape), t.stride())
            if view in first:
                aliases[key] = first[view]
                continue
            first[view] = key
            written[key] = t
            if not t.is_contiguous():  # written as its own copy, so it cannot collide in the file
                continue
            start = t.storage_offset() * t.element_size()
            extent = 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride(), strict=True))
            spans.append((start, start + extent * t.element_size(), key))
        spans.sort()
        end, last = -1, None
        for start, stop, key in spans:
            if start < end:
                raise ValueError(
                    f"State {name!r}: {last!r} and {key!r} overlap in memory without being the same tensor, which cannot be saved."
                )
            if stop > end:
                end, last = stop, key
    return {k: v.contiguous() for k, v in written.items()}, aliases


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
