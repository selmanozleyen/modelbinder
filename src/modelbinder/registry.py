"""The component registry and portable specs for modelbinder, on pydantic.

A :class:`ComponentConfig` is a frozen pydantic model, registered under a stable ``type_id`` with :func:`component`.
A type id is namespaced by the top-level package that registers it, e.g. ``"sckitflow.model"``. A package makes its
components loadable before it is imported by naming, in the ``modelbinder.components`` entry-point group, the module
that registers them, under its namespace::

    [project.entry-points."modelbinder.components"]
    sckitflow = "sckitflow"

A spec is ``{"type": type_id, "version": n, **fields}``, plain JSON. Packages built on modelbinder subclass it, so a family stays
open: a spec's ``type`` picks the registered class, wherever a field names the family base. A newer install reads an
older spec through :meth:`ComponentConfig.migrate_spec`, and an older install refuses a newer one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, ValidationInfo, model_serializer, model_validator
from pydantic_core import PydanticSerializationError

__all__ = ["ComponentConfig", "PortabilityError", "component"]

_REGISTRY: dict[str, type[ComponentConfig]] = {}
ENTRY_POINT_GROUP = "modelbinder.components"


class PortabilityError(Exception):
    """Raised when a config holds something a spec cannot, e.g. a live object."""


class ComponentConfig(BaseModel):
    """Base for every portable config. Register a concrete one with :func:`component`.

    A subclass left unregistered is a family base, usable as the expected family in :meth:`from_spec` and as
    a field type; it is never built itself. How a config turns into a runtime object is up to its family,
    which declares its own typed ``build``.
    """

    # polymorphic: a member is written with its own fields, not those of the field's declared base
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, polymorphic_serialization=True)

    __type_id__: ClassVar[str | None] = None
    __version__: ClassVar[int] = 1

    @model_validator(mode="wrap")
    @classmethod
    def _dispatch(cls, value: Any, handler: Callable[[Any], Self], info: ValidationInfo) -> Self:
        """A spec's ``type`` picks the registered class, so a field typed as a family base stays open."""
        if isinstance(value, Mapping) and "type" not in value and cls.__type_id__ is None:
            raise ValueError(f"{cls.__name__} is a family base; give a spec with a 'type', or a member.")
        if not (isinstance(value, Mapping) and "type" in value):
            return handler(value)
        if "version" not in value:
            raise ValueError("A spec requires a 'version'.")
        type_id, version = value["type"], value["version"]
        if not isinstance(type_id, str):
            raise ValueError(f"A spec's type is a string, got {type_id!r}.")
        if type(version) is not int or version < 1:
            raise ValueError(f"A spec's version is a positive integer, got {version!r}.")
        target = _REGISTRY.get(type_id)
        if target is None:
            target = _discover(type_id)
        if not issubclass(target, cls):
            raise ValueError(f"type {type_id!r} ({target.__name__}) is not a {cls.__name__}.")
        if version > target.__version__:
            raise ValueError(
                f"{type_id!r} spec has version {version}, newer than the {target.__version__} this install reads; "
                f"upgrade the package that registers it."
            )
        fields = {k: v for k, v in value.items() if k not in ("type", "version")}
        if version < target.__version__:
            fields = target.migrate_spec(fields, from_version=version)
        if target is not cls:
            return target.model_validate(fields, context=info.context)  # pyright: ignore[reportReturnType]
        return handler(fields)

    @classmethod
    def migrate_spec(cls, fields: dict[str, Any], *, from_version: int) -> dict[str, Any]:
        """Upgrade this config's older spec fields before validation.

        Override this method when older fields need changing. Return the fields in the
        current schema. The input excludes the spec's ``type`` and ``version`` keys.
        Leave nested specs tagged so their own config classes can migrate them. Raise `ValueError` for fields that
        cannot be migrated, so loading raises a `ValidationError`; other exceptions propagate as they are.
        """
        return fields

    @model_serializer(mode="wrap")
    def _tag(self, handler: Callable[[Self], dict[str, Any]]) -> dict[str, Any]:
        if _REGISTRY.get(self.__type_id__ or "") is not type(self):  # e.g. a subclass of a registered config
            raise TypeError(f"{type(self).__name__} is not registered; decorate it with @component(type_id).")
        return {"type": self.__type_id__, "version": self.__version__, **handler(self)}

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """As pydantic's, but ``update`` is validated; pydantic's skips validation."""
        if update is None:
            return super().model_copy(deep=deep)
        return type(self).model_validate({**dict(self), **update})

    @classmethod
    def model_construct(cls, _fields_set: set[str] | None = None, **values: Any) -> Self:
        """Validates like the constructor; pydantic's skips validation."""
        return cls.model_validate(values)

    def to_spec(self) -> dict[str, Any]:
        """Return the portable JSON spec; raises :class:`PortabilityError` on anything that is not JSON."""
        try:
            spec = self.model_dump(mode="json")
        except PydanticSerializationError as e:
            raise PortabilityError(f"{type(self).__name__} holds something a spec cannot: {e}") from None
        if type(self).model_validate(spec) != self:  # pydantic coerces e.g. NaN, sets, enums in `Any` fields
            raise PortabilityError(f"{type(self).__name__} does not read back from its spec; it holds non-JSON values.")
        return spec

    @classmethod
    def from_spec(cls, spec: Mapping[str, object]) -> Self:
        """Parse a spec with a type and version, rejecting types outside this family."""
        if not (isinstance(spec, Mapping) and "type" in spec):
            raise ValueError("A spec is a mapping with a 'type'.")
        return cls.model_validate(spec)

    @classmethod
    def load_pretrained(cls, path_or_repo_id: str | Path, *, revision: str | None = None) -> tuple[Self, Path]:
        """Read a config of this family and return it with the local folder containing it.

        Pass a local folder or a Hugging Face Hub repo ID (``"org/name"``). For a Hub repo,
        ``revision`` selects the snapshot. Build any modules from the config, then restore their
        weights with :func:`modelbinder.pretrained.load_module`.

        :raises FileNotFoundError: If a local folder does not exist.
        :raises pydantic_core.ValidationError: If the saved config is outside this family, names an unknown type, or
            fails to validate.
        """
        from modelbinder.pretrained import _read_spec

        spec, folder = _read_spec(path_or_repo_id, revision=revision)
        return cls.from_spec(spec), folder


def _discover(type_id: str) -> type[ComponentConfig]:
    """Import the module an installed package registered for ``type_id``'s namespace, then look ``type_id`` up.

    Only modules named in the ``modelbinder.components`` entry points are imported, never a path from a spec.
    """
    namespace = type_id.partition(".")[0]
    for ep in entry_points(group=ENTRY_POINT_GROUP, name=namespace):
        try:
            ep.load()
        except ImportError as e:
            raise ValueError(f"The {namespace!r} entry point names {ep.value!r}, which failed to import: {e}") from e
    if (target := _REGISTRY.get(type_id)) is not None:
        return target
    raise ValueError(
        f"Unknown type {type_id!r}: no installed package registers it under the {namespace!r} namespace "
        f"(entry-point group {ENTRY_POINT_GROUP!r}). Install or import the package that provides it."
    )


def component[C: ComponentConfig](type_id: str, *, version: int = 1) -> Callable[[type[C]], type[C]]:
    """Register a `ComponentConfig` subclass under ``type_id``, the stable name its specs carry.

    ``type_id`` is ``"<package>.<name>"``, where ``<package>`` is the top-level package of the class's module (any
    namespace is allowed in ``__main__``, e.g. a notebook). Specs are written at ``version``, and an install that
    registers an older one refuses them. Bump it when the fields change, and override
    :meth:`ComponentConfig.migrate_spec` if older specs need conversion.
    """
    if not isinstance(type_id, str) or not type_id:
        raise TypeError("type_id must be a non-empty string.")
    if type(version) is not int or version < 1:
        raise TypeError("version must be a positive integer.")

    def register(cls: type[C]) -> type[C]:
        if not (isinstance(cls, type) and issubclass(cls, ComponentConfig)):
            raise TypeError(f"@component needs a ComponentConfig subclass, got {cls!r}.")
        package = cls.__module__.partition(".")[0]
        namespace, dot, name = type_id.partition(".")
        if not (dot and name) or (namespace != package and package != "__main__"):
            raise ValueError(
                f"type_id {type_id!r} must be '{package}.<name>', namespaced by the package that registers it."
            )
        if reserved := {"type", "version"} & cls.model_fields.keys():
            raise TypeError(f"{cls.__name__}: {sorted(reserved)} are reserved for the spec.")
        existing = _REGISTRY.get(type_id)
        if existing is not None and existing is not cls:
            raise ValueError(f"type_id {type_id!r} already registered to {existing.__name__}.")
        cls.__type_id__, cls.__version__ = type_id, version
        _REGISTRY[type_id] = cls
        return cls

    return register
