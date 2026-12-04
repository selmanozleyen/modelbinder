"""Save a config with its modules' weights to a folder in the Hugging Face Hub layout, and load them back.

A folder holds ``config.json`` (the spec), one ``<name>/model.safetensors`` per module and, if the config's family
writes one, a ``README.md`` model card. :meth:`PretrainedConfig.save_folder` writes one and
:meth:`PretrainedConfig.load_folder` reads its config. Weights go through ``safetensors.torch.save_model`` and
``load_model``, so tied weights are written once and stay tied in a module built tied.

Share one with ``huggingface_hub.HfApi``: ``create_repo(repo_id, exist_ok=True)``, then
``upload_folder(repo_id=repo_id, folder_path=path)``. Pass the repo ID to ``load_folder`` to read the config.

These are building blocks for package authors. A package gives its users ``save_pretrained`` and ``from_pretrained``
methods that call them with its own module names; the tutorial shows how.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

from huggingface_hub import snapshot_download
from huggingface_hub.utils import HFValidationError, RepositoryNotFoundError
from safetensors.torch import load_model, save_model
from torch import nn

from modelbinder.registry import ComponentConfig

__all__ = ["PretrainedConfig", "load_modules"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
_MODULE_NAME = re.compile(r"[a-z0-9_][a-z0-9_-]*")


class PretrainedConfig(ComponentConfig):
    """Base for a config saved with its modules' weights, e.g. a model's top-level config.

    Subclass it for the config your package saves; the configs nested in it stay plain
    :class:`~modelbinder.registry.ComponentConfig`. Unregistered, it is a family base, so
    ``PretrainedConfig.load_folder`` reads any saved folder.
    """

    def generate_model_card(self) -> str | None:
        """The ``README.md`` that :meth:`save_folder` writes into a folder that has none; `None` writes no card.

        Override it to describe a family's models, e.g. with a ``library_name`` and how your package loads them.
        """
        return None

    def save_folder(
        self, path: str | Path, modules: Mapping[str, nn.Module] | None = None, *, overwrite: bool = False
    ) -> None:
        """Write this config and the weights of each named module (e.g. ``{"module": model}``) to the folder ``path``.

        Files are written to a temporary folder inside ``path`` and moved into place at the end, so a save that fails
        while writing keeps the earlier one. An error or crash during the moves leaves a folder that does not load,
        and a killed save leaves its ``.save-*`` folder, which the next save removes. An overwrite removes any
        ``<name>/model.safetensors`` not in ``modules``. A ``README.md`` from :meth:`generate_model_card`, if any, is
        written when the folder has none. Other files are left alone.

        :raises FileExistsError: If ``path`` already holds a ``config.json`` and ``overwrite`` is `False`.
        :raises ValueError: If a module name is not lowercase letters, digits, ``_`` or ``-``.
        :raises TypeError: If a value is not an ``nn.Module``.
        :raises modelbinder.registry.PortabilityError: If the config holds a live object.
        """
        out = Path(path)
        document = self.to_spec()
        modules = {} if modules is None else dict(modules)
        for name, module in modules.items():
            if not _MODULE_NAME.fullmatch(name):  # one folder per name, on case-insensitive filesystems too
                raise ValueError(f"Module name {name!r} must be lowercase letters, digits, '_' or '-'.")
            if not isinstance(module, nn.Module):
                raise TypeError(f"{name!r} is a {type(module).__name__}, not an nn.Module.")
        card = out / "README.md"
        new_card = None if card.exists() else self.generate_model_card()
        config = out / CONFIG_NAME
        overwriting = config.exists()
        if overwriting and not overwrite:
            raise FileExistsError(f"{config} already exists. Use overwrite=True.")
        out.mkdir(parents=True, exist_ok=True)
        for leftover in out.glob(".save-*"):  # from a save that was killed
            shutil.rmtree(leftover)
        with TemporaryDirectory(dir=out, prefix=".save-") as stage:
            for name, module in modules.items():
                save_model(module, str(Path(stage, name)))
            Path(stage, CONFIG_NAME).write_text(json.dumps(document, indent=2), encoding="utf-8")
            for name in modules:
                (out / name).mkdir(exist_ok=True)
            config.unlink(missing_ok=True)  # while the weights move, the folder does not load rather than mix saves
            for name in modules:
                os.replace(Path(stage, name), out / name / WEIGHTS_NAME)
            os.replace(Path(stage, CONFIG_NAME), config)
        if overwriting:
            for file in out.glob(f"*/{WEIGHTS_NAME}"):
                if file.parent.name not in modules:
                    file.unlink()
                    if not any(file.parent.iterdir()):
                        file.parent.rmdir()
        if new_card is not None:
            card.write_text(new_card, encoding="utf-8")

    @classmethod
    def load_folder(cls, path_or_repo_id: str | Path, *, revision: str | None = None) -> tuple[Self, Path]:
        """Read a config of this family and return it with the local folder containing it.

        Pass a local folder or a Hugging Face Hub repo ID (``"org/name"``). For a Hub repo, ``revision`` selects the
        snapshot, and only ``config.json`` and the weights are downloaded. Build the modules from the config, then
        restore their weights with :func:`load_modules`.

        :raises FileNotFoundError: If there is no such local folder or Hub repo.
        :raises ValueError: If ``revision`` is given for a local folder.
        :raises pydantic_core.ValidationError: If ``config.json`` is not a spec, is outside this family, names an
            unknown type, or fails to validate.
        :raises ImportError: If the entry point of a type's namespace fails to import.
        """
        folder = Path(path_or_repo_id)
        if folder.is_dir():
            if revision is not None:
                raise ValueError(f"revision {revision!r} is for a Hub repo; {folder} is a local folder.")
        elif isinstance(path_or_repo_id, Path) or folder.exists() or str(path_or_repo_id).startswith((".", "/", "~")):
            raise FileNotFoundError(f"No saved folder at {folder}.")
        else:
            try:
                snapshot = snapshot_download(
                    str(path_or_repo_id), revision=revision, allow_patterns=[CONFIG_NAME, f"*/{WEIGHTS_NAME}"]
                )
            except (RepositoryNotFoundError, HFValidationError) as e:  # a mistyped local path reads as a repo id
                raise FileNotFoundError(
                    f"No local folder {folder}, and no Hub repo {path_or_repo_id!r} this machine can read."
                ) from e
            folder = Path(snapshot)
        return cls.from_spec(json.loads((folder / CONFIG_NAME).read_text(encoding="utf-8"))), folder


def load_modules(
    folder: str | Path, modules: Mapping[str, nn.Module], *, strict: bool = True
) -> tuple[list[str], list[str]]:
    """Load the weights saved in ``folder`` into each module of the mapping :meth:`~PretrainedConfig.save_folder` took.

    The names are checked before any weights are loaded. With ``strict=False``, ``modules`` may name a subset of the
    saved weights, and each module's keys may differ from the saved ones.

    :returns: The ``(missing, unexpected)`` keys, each prefixed with its module's name, as
        ``torch.nn.Module.load_state_dict`` returns them. Both are empty when ``strict``.
    :raises FileNotFoundError: If ``folder`` holds no weights under a name in ``modules``.
    :raises ValueError: If ``strict`` and ``folder`` holds weights under a name not in ``modules``.
    :raises RuntimeError: If ``strict`` and a module's keys differ from the saved ones.
    """
    folder = Path(folder)
    saved = {file.parent.name for file in folder.glob(f"*/{WEIGHTS_NAME}")}
    if missing := sorted(modules.keys() - saved):
        raise FileNotFoundError(f"No weights named {missing} in {folder}; it holds {sorted(saved)}.")
    if strict and (extra := sorted(saved - modules.keys())):
        raise ValueError(f"{folder} also holds weights {extra}; pass them or use strict=False.")
    missing_keys: list[str] = []
    unexpected_keys: list[str] = []
    for name, module in modules.items():
        missing_in, unexpected_in = load_model(module, folder / name / WEIGHTS_NAME, strict=strict)
        missing_keys += (f"{name}.{key}" for key in sorted(missing_in))
        unexpected_keys += (f"{name}.{key}" for key in sorted(unexpected_in))
    return missing_keys, unexpected_keys
