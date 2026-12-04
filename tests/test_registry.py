"""The registry's public surface: specs, open families, versions, portability and discovery."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ConfigDict, Field, ValidationError, model_validator

from modelbinder.registry import ComponentConfig, PortabilityError, component


@component("tests.widget")
class _Widget(ComponentConfig):
    width: int = 3

    @model_validator(mode="after")
    def _check(self) -> _Widget:
        if self.width <= 0:
            raise ValueError("width must be positive")
        return self


class _Enc(ComponentConfig):  # an open family: members register anywhere
    pass


@component("tests.one_hot")
class _OneHot(_Enc):
    categories: tuple[str, ...] | None = None


@component("tests.label")
class _Label(_Enc):
    classes: tuple[str, ...] | None = None


@component("tests.encoders")
class _Encoders(ComponentConfig):
    by_key: dict[str, _Enc] = {}
    ordered: list[_Enc] = []
    one: _Enc | None = None
    either: _OneHot | _Label | None = None


@component("tests.node")
class _Node(ComponentConfig):
    children: list[_Node] = []


@component("tests.versioned", version=2)
class _Versioned(ComponentConfig):
    width: int
    depth: int = 1


@component("tests.renamed", version=2)
class _Renamed(ComponentConfig):
    """v1 called ``width`` ``size``."""

    width: int

    @classmethod
    def migrate_spec(cls, fields: dict[str, Any], *, from_version: int) -> dict[str, Any]:
        assert from_version == 1
        fields["width"] = fields.pop("size")
        return fields


@component("tests.renamed_holder", version=3)
class _RenamedHolder(ComponentConfig):
    inner: _Renamed

    @classmethod
    def migrate_spec(cls, fields: dict[str, Any], *, from_version: int) -> dict[str, Any]:
        assert from_version == 2
        fields["inner"] = fields.pop("child")
        return fields


def test_a_spec_carries_its_type_and_version():
    assert _Widget(width=5).to_spec() == {"type": "tests.widget", "version": 1, "width": 5}
    assert _Versioned(width=2).to_spec() == {"type": "tests.versioned", "version": 2, "width": 2, "depth": 1}


@pytest.mark.parametrize(
    "config",
    [
        _Widget(width=5),
        _Encoders(
            by_key={"a": _OneHot(categories=("x",)), "b": _Label()},
            ordered=[_Label(classes=("y",))],
            one=_OneHot(),
            either=_Label(),
        ),
        _Node(children=[_Node(), _Node(children=[_Node()])]),
        _Versioned(width=2),
    ],
    ids=["widget", "family_members", "self_reference", "versioned"],
)
def test_round_trips_through_a_json_spec(config):
    assert ComponentConfig.from_spec(json.loads(json.dumps(config.to_spec()))) == config


@pytest.mark.parametrize(
    ("family", "spec", "match"),
    [
        (ComponentConfig, {"type": "tests.nonexistent", "version": 1}, "Unknown type"),
        (ComponentConfig, {"type": ["tests.widget"], "version": 1}, "is a string"),
        (ComponentConfig, {"type": "tests.widget"}, "requires a 'version'"),
        (_Encoders, {"type": "tests.encoders", "version": 1, "one": {"type": "tests.one_hot"}}, "requires a 'version'"),
        (
            _Encoders,
            {"type": "tests.encoders", "version": 1, "one": {"type": "tests.widget", "version": 1}},
            "is not a _Enc",
        ),
        (_Encoders, {"type": "tests.encoders", "version": 1, "one": {"categories": ["x"]}}, "family base"),
        (ComponentConfig, {"type": "tests.versioned", "version": 3, "width": 2}, "newer than the 2"),
        (ComponentConfig, {"type": "tests.versioned", "version": 0, "width": 2}, "positive integer"),
        (ComponentConfig, {"type": "tests.versioned", "version": True, "width": 2}, "positive integer"),
        (ComponentConfig, {"type": "tests.versioned", "version": "2", "width": 2}, "positive integer"),
        (ComponentConfig, {"type": "tests.renamed", "version": 2, "size": 2}, "size"),
        (ComponentConfig, {"type": "tests.versioned", "version": 1, "width": 2}, "no migrate_spec for version 1"),
        (_Widget, {"width": 5}, "type\n  Field required"),
    ],
    ids=[
        "unknown_type",
        "list_type",
        "missing_version",
        "nested_missing_version",
        "wrong_family",
        "family_needs_type",
        "newer_version",
        "zero_version",
        "bool_version",
        "string_version",
        "current_version_old_field",
        "older_version_without_migration",
        "registered_class_needs_type",
    ],
)
def test_bad_specs_are_rejected(family, spec, match):
    with pytest.raises(ValidationError, match=match):
        family.from_spec(spec)


_HOLDER_V2 = {"type": "tests.renamed_holder", "version": 2}


@pytest.mark.parametrize(
    ("family", "spec", "expected"),
    [
        (_Renamed, {"type": "tests.renamed", "version": 1, "size": 2}, _Renamed(width=2)),
        (ComponentConfig, {"type": "tests.renamed", "version": 1, "size": 2}, _Renamed(width=2)),
        (
            _RenamedHolder,
            {**_HOLDER_V2, "child": {"type": "tests.renamed", "version": 1, "size": 2}},
            _RenamedHolder(inner=_Renamed(width=2)),
        ),
        (
            _RenamedHolder,
            {**_HOLDER_V2, "child": {"type": "tests.renamed", "version": 2, "width": 2}},
            _RenamedHolder(inner=_Renamed(width=2)),
        ),
        (_RenamedHolder, {**_HOLDER_V2, "child": {"width": 2}}, _RenamedHolder(inner=_Renamed(width=2))),
    ],
    ids=["renamed_v1", "renamed_v1_via_family", "nested_old", "nested_current", "nested_untagged"],
)
def test_older_specs_load(family, spec, expected):
    assert family.from_spec(spec) == expected


@pytest.mark.parametrize(
    "make",
    [
        lambda: _Widget().model_copy(update={"width": 0}),
        lambda: _Widget.model_construct(width=0),
        lambda: _Renamed(size=2),  # pyright: ignore[reportCallIssue]
    ],
    ids=["copy", "construct", "constructor_does_not_migrate"],
)
def test_construction_is_validated(make):
    with pytest.raises(ValidationError):
        make()


@component("tests.counted", version=2)
class _Counted(ComponentConfig):
    width: int

    @classmethod
    def migrate_spec(cls, fields: dict[str, Any], *, from_version: int) -> dict[str, Any]:
        return fields

    @model_validator(mode="after")
    def _count(self) -> _Counted:
        _COUNTED_CALLS.append(self.width)
        return self


_COUNTED_CALLS: list[int] = []


def test_an_older_spec_of_the_class_itself_is_validated_once():
    _COUNTED_CALLS.clear()
    loaded = _Counted.from_spec({"type": "tests.counted", "version": 1, "width": 2})
    assert _COUNTED_CALLS == [2]
    assert loaded.width == 2


@component("tests.holder")
class _Holder(ComponentConfig):
    obj: Any = None
    n: int = 0


def test_a_deep_copy_with_an_update_copies_values():
    config = _Holder(obj={"a": [1]})
    copy = config.model_copy(update={"n": 1}, deep=True)
    assert copy == _Holder(obj={"a": [1]}, n=1) and copy.obj["a"] is not config.obj["a"]


@component("tests.aliased")
class _Aliased(ComponentConfig):
    width: int = Field(1, alias="w")


@component("tests.dumped_by_alias")
class _DumpedByAlias(ComponentConfig):
    model_config = ConfigDict(serialize_by_alias=True)
    width: int = Field(1, serialization_alias="w")


@component("tests.alias_or_name")
class _AliasOrName(ComponentConfig):
    model_config = ConfigDict(validate_by_name=True)
    width: int = Field(1, alias="w")


@pytest.mark.parametrize("config", [_Aliased(w=2), _DumpedByAlias(width=2)], ids=["read_by_alias", "written_by_alias"])
def test_a_spec_that_does_not_read_back_is_refused(config):
    with pytest.raises(PortabilityError, match="does not read back"):
        config.to_spec()


def test_an_alias_read_by_name_too_round_trips():
    config = _AliasOrName(w=2)
    assert config.to_spec() == {"type": "tests.alias_or_name", "version": 1, "width": 2}
    assert ComponentConfig.from_spec(config.to_spec()) == config


@pytest.mark.parametrize(
    "live",
    [object(), len, float("nan"), {1, 2}, {1: "a"}, b"ab"],
    ids=["instance", "callable", "nan", "set", "int_key", "bytes"],
)
def test_live_objects_have_no_spec(live):
    with pytest.raises(PortabilityError):
        _Holder(obj=live).to_spec()


def test_an_unregistered_subclass_has_no_spec():
    class _Unregistered(_OneHot):
        pass

    for config in (_Unregistered(), _Encoders(one=_Unregistered())):  # top level and nested
        with pytest.raises(PortabilityError, match="not registered"):
            config.to_spec()


def test_only_a_config_of_the_spec_type_is_built_from_its_keys():
    member = _OneHot(categories=("x",))
    assert _OneHot(**member.to_spec()) == member
    for family in (_Enc, ComponentConfig):
        with pytest.raises(TypeError, match="use from_spec"):
            family(**member.to_spec())


@pytest.mark.parametrize(
    ("type_id", "version", "fields", "error", "match"),
    [
        ("tests.widget", 1, {}, ValueError, "already registered"),
        ("tests.reserved_type", 1, {"type": "x"}, TypeError, "reserved"),
        ("tests.reserved_version", 1, {"version": "x"}, TypeError, "reserved"),
        ("tests.version_zero", 0, {}, TypeError, "positive integer"),
        ("tests.version_bool", True, {}, TypeError, "positive integer"),
    ],
    ids=[
        "duplicate",
        "reserved_type",
        "reserved_version",
        "version_zero",
        "version_bool",
    ],
)
def test_bad_registrations_are_refused(type_id, version, fields, error, match):
    namespace = {"__module__": __name__, "__annotations__": dict.fromkeys(fields, Any), **fields}
    with pytest.raises(error, match=match):
        component(type_id, version=version)(type("_Bad", (ComponentConfig,), namespace))


def test_the_version_is_given_only_to_component():
    with pytest.raises(TypeError, match="not in the class body"):

        @component("tests.body_version")
        class _BodyVersion(ComponentConfig):
            __version__ = 2


def test_registering_a_class_again_replaces_it():  # a notebook cell run twice
    source = "@component('tests.rerun')\nclass _Rerun(ComponentConfig):\n    n: int = 1\n"
    runs = [{"__name__": __name__, "component": component, "ComponentConfig": ComponentConfig} for _ in range(2)]
    for namespace in runs:
        exec(source, namespace)
    assert type(ComponentConfig.from_spec({"type": "tests.rerun", "version": 1})) is runs[1]["_Rerun"]


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    """Modules in ``tmp_path`` on the path, entry points limited to the ones a test adds, and the registry restored."""
    import sys
    from importlib.metadata import EntryPoint

    from modelbinder import registry

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))
    available: list[EntryPoint] = []
    monkeypatch.setattr(
        registry, "entry_points", lambda group, name: [ep for ep in available if (ep.group, ep.name) == (group, name)]
    )

    def add(module: str, source: str, *, entry_point: bool = True) -> None:
        (tmp_path / f"{module}.py").write_text(source)
        monkeypatch.delitem(sys.modules, module, raising=False)
        if entry_point:
            available.append(EntryPoint(name=module, value=module, group="modelbinder.components"))

    yield add
    for ep in available:
        sys.modules.pop(ep.value, None)


def test_an_unknown_namespace_is_imported_from_its_entry_point(plugins):
    plugins(
        "plugin_pkg",
        "from modelbinder.registry import ComponentConfig, component\n"
        "@component('plugin_pkg.thing')\n"
        "class Thing(ComponentConfig):\n"
        "    n: int = 1\n",
    )
    config = ComponentConfig.from_spec({"type": "plugin_pkg.thing", "version": 1, "n": 2})
    assert type(config).__module__ == "plugin_pkg" and config.to_spec()["n"] == 2
    with pytest.raises(ValidationError, match=r"'plugin_pkg' registers \['plugin_pkg.thing'\]. Check the spelling"):
        ComponentConfig.from_spec({"type": "plugin_pkg.missing", "version": 1})


def test_a_namespace_without_an_entry_point_is_never_imported(plugins, tmp_path):
    plugins("sneaky_pkg", "open(__file__ + '.imported', 'w').close()\n", entry_point=False)
    with pytest.raises(ValidationError, match="under the 'sneaky_pkg' namespace"):
        ComponentConfig.from_spec({"type": "sneaky_pkg.thing", "version": 1})
    assert not (tmp_path / "sneaky_pkg.py.imported").exists()


def test_an_entry_point_that_fails_to_import_raises_its_import_error(plugins):
    plugins("broken_pkg", "import a_module_that_does_not_exist\n")
    with pytest.raises(ModuleNotFoundError, match="a_module_that_does_not_exist"):
        ComponentConfig.from_spec({"type": "broken_pkg.thing", "version": 1})
