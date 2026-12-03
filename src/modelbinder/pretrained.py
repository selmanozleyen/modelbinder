"""Load a module's weights from a folder in the Hugging Face Hub layout.

A folder holds ``config.json`` (the spec), one ``<name>/model.safetensors`` per module and, if the config's family
writes one, a ``README.md`` model card. :meth:`~modelbinder.registry.ComponentConfig.save_folder` writes one and
:meth:`~modelbinder.registry.ComponentConfig.load_folder` reads its config. Weights go through
``safetensors.torch.save_model`` and ``load_model``, so tied weights are written once and stay tied in a module built
tied.

Share one with ``huggingface_hub.HfApi``: ``create_repo(repo_id, exist_ok=True)``, then
``upload_folder(repo_id=repo_id, folder_path=path)``. Pass the repo ID to ``load_folder`` to read the config.

These are building blocks for package authors. A package gives its users ``save_pretrained`` and ``from_pretrained``
methods that call them with its own module names; the tutorial shows how.
"""

from __future__ import annotations

from pathlib import Path

from safetensors.torch import load_model
from torch import nn

__all__ = ["load_module"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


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
