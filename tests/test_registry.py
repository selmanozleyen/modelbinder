"""The registry's public surface: specs, open families, portability, and the config-to-implementation link."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import Field, ValidationError, model_validator

from modelbinder.registry import ComponentConfig, PortabilityError, component


@component("tests.widget")
class _Widget(ComponentConfig):
    width: int = 3


def test_round_trips_through_a_json_spec():
    spec = _Widget(width=5).to_spec()
    assert spec == {"type": "tests.widget", "version": 1, "width": 5}
    assert ComponentConfig.from_spec(json.loads(json.dumps(spec))) == _Widget(width=5)


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"type": "tests.nonexistent", "version": 1}, "Unknown type"),
        ({"type": ["tests.widget"], "version": 1}, "is a string"),
        ({"type": "tests.widget"}, "requires a 'version'"),
    ],
    ids=["unknown_type", "list_type", "missing_version"],
)
def test_bad_specs_are_rejected(spec, match):
    with pytest.raises(ValidationError, match=match):
        ComponentConfig.from_spec(spec)


@component("tests.positive")
class _Positive(ComponentConfig):
    n: int = 1

    @model_validator(mode="after")
    def _check(self) -> _Positive:
        if self.n <= 0:
            raise ValueError("n must be positive")
        return self


def test_copies_and_construction_are_validated():
    with pytest.raises(ValidationError, match="positive"):
        _Positive().model_copy(update={"n": 0})
    with pytest.raises(ValidationError, match="positive"):
        _Positive.model_construct(n=0)
    assert _Positive().model_copy(update={"n": 2}) == _Positive(n=2)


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


def test_a_family_field_keeps_each_members_class_and_fields():
    config = _Encoders(
        by_key={"a": _OneHot(categories=("x",)), "b": _Label()},
        ordered=[_Label(classes=("y",))],
        one=_OneHot(),
        either=_Label(),
    )
    spec = config.to_spec()
    assert spec["by_key"]["a"] == {
        "type": "tests.one_hot",
        "version": 1,
        "categories": ["x"],
    }  # not cut to the base's fields
    assert ComponentConfig.from_spec(json.loads(json.dumps(spec))) == config


def test_a_family_field_needs_a_type():
    with pytest.raises(ValidationError, match="family base"):
        _Encoders.model_validate({"one": {"categories": ("x",)}})


def test_a_spec_of_the_wrong_family_is_rejected():
    with pytest.raises(ValidationError, match="is not a _Enc"):
        _Encoders.from_spec({"type": "tests.encoders", "version": 1, "one": {"type": "tests.widget", "version": 1}})


def test_a_nested_spec_needs_a_version():
    with pytest.raises(ValidationError, match="requires a 'version'"):
        _Encoders.from_spec({"type": "tests.encoders", "version": 1, "one": {"type": "tests.one_hot"}})


@component("tests.node")
class _Node(ComponentConfig):
    children: list[_Node] = []


def test_a_component_may_name_itself():
    tree = _Node(children=[_Node(), _Node(children=[_Node()])])
    assert ComponentConfig.from_spec(tree.to_spec()) == tree


@component("tests.holder")
class _Holder(ComponentConfig):
    obj: Any = None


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


@pytest.mark.parametrize("name", ["type", "version"])
def test_type_and_version_are_reserved(name):
    with pytest.raises(TypeError, match="reserved"):
        component(f"tests.reserved_{name}")(
            type("_Reserved", (ComponentConfig,), {"__module__": __name__, "__annotations__": {name: str}, name: "x"})
        )


def test_type_ids_are_unique():
    with pytest.raises(ValueError, match="already registered"):

        @component("tests.widget")
        class _Again(ComponentConfig):
            pass


@component("tests.versioned", version=2)
class _Versioned(ComponentConfig):
    width: int
    depth: int = 1


def test_specs_carry_their_version_and_older_ones_parse_as_is():
    assert _Versioned(width=2).to_spec() == {"type": "tests.versioned", "version": 2, "width": 2, "depth": 1}
    assert ComponentConfig.from_spec({"type": "tests.versioned", "version": 1, "width": 2}) == _Versioned(width=2)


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


@component("tests.aliased", version=2)
class _Aliased(ComponentConfig):
    width: int = Field(alias="w")

    @model_validator(mode="after")
    def _count(self) -> _Aliased:
        _ALIASED_CALLS.append(self.width)
        return self


_ALIASED_CALLS: list[int] = []


def test_an_older_spec_of_the_class_itself_is_validated_once():
    _ALIASED_CALLS.clear()
    loaded = _Aliased.from_spec({"type": "tests.aliased", "version": 1, "w": 2})
    assert _ALIASED_CALLS == [2]
    assert loaded.width == 2


def test_only_older_specs_are_migrated():
    v1 = {"type": "tests.renamed", "version": 1, "size": 2}
    assert ComponentConfig.from_spec(v1) == _Renamed.from_spec(v1) == _Renamed(width=2)
    with pytest.raises(ValidationError, match="size"):
        ComponentConfig.from_spec({**v1, "version": 2})
    with pytest.raises(ValidationError, match="size"):
        _Renamed(size=2)  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize(
    "child",
    [
        {"type": "tests.renamed", "version": 1, "size": 2},
        {"type": "tests.renamed", "version": 2, "width": 2},
        {"width": 2},
    ],
    ids=["old", "current", "untagged"],
)
def test_nested_configs_migrate_at_their_own_version(child):
    spec = {"type": "tests.renamed_holder", "version": 2, "child": child}
    assert _RenamedHolder.from_spec(spec) == _RenamedHolder(inner=_Renamed(width=2))


@pytest.mark.parametrize(
    ("version", "match"),
    [(3, "newer than the 2"), (0, "positive integer"), (True, "positive integer"), ("2", "positive integer")],
    ids=["newer", "zero", "bool", "string"],
)
def test_bad_versions_are_rejected(version, match):
    with pytest.raises(ValidationError, match=match):
        ComponentConfig.from_spec({"type": "tests.versioned", "version": version, "width": 2})


def test_type_ids_are_namespaced_by_the_registering_package():
    for bad in ("widget2", "other_pkg.widget", "tests."):
        with pytest.raises(ValueError, match="must be 'tests.<name>'"):

            @component(bad)
            class _Bad(ComponentConfig):
                pass


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    """Modules in ``tmp_path`` on the path, entry points limited to the ones a test adds, and the registry restored."""
    import sys
    from importlib.metadata import EntryPoint

    from modelbinder import registry

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))
    available: list[EntryPoint] = []
    monkeypatch.setattr(registry, "entry_points", lambda group, name: [ep for ep in available if ep.name == name])

    def add(module: str, source: str, *, entry_point: bool = True) -> None:
        (tmp_path / f"{module}.py").write_text(source)
        monkeypatch.delitem(sys.modules, module, raising=False)
        if entry_point:
            available.append(EntryPoint(name=module, value=module, group=registry.ENTRY_POINT_GROUP))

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
    with pytest.raises(ValidationError, match="no installed package registers it under the 'plugin_pkg'"):
        ComponentConfig.from_spec({"type": "plugin_pkg.missing", "version": 1})


def test_a_namespace_without_an_entry_point_is_never_imported(plugins, tmp_path):
    plugins("sneaky_pkg", "open(__file__ + '.imported', 'w').close()\n", entry_point=False)
    with pytest.raises(ValidationError, match="under the 'sneaky_pkg' namespace"):
        ComponentConfig.from_spec({"type": "sneaky_pkg.thing", "version": 1})
    assert not (tmp_path / "sneaky_pkg.py.imported").exists()


def test_an_entry_point_that_fails_to_import_is_a_validation_error(plugins):
    plugins("broken_pkg", "import a_module_that_does_not_exist\n")
    with pytest.raises(ValidationError, match="'broken_pkg' entry point names 'broken_pkg', which failed to import"):
        ComponentConfig.from_spec({"type": "broken_pkg.thing", "version": 1})
