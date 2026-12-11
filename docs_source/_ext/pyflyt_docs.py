"""Sphinx directives that generate PyFlyt documentation from the live code.

- ``pyflyt-config``: the field table of a pydantic model.
- ``pyflyt-space``: the observation space or the action space of an env.
- ``pyflyt-info``: the info keys of an env.
- ``pyflyt-presets``: the table of the vehicle presets.
- ``pyflyt-diagram``: an inline SVG from ``_diagrams/`` with a caption.
- ``pyflyt-clip``: a looping video from ``_static/clips/`` with a poster.
- ``pyflyt-unverified``: the standard mark of an unverified env page.

The env directives build the env without a display (PyBullet ``DIRECT``).
"""

from __future__ import annotations

import html
import importlib
import inspect
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import numpy as np
from docutils import nodes
from docutils.parsers.rst import Directive, directives
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined
from sphinx import addnodes
from sphinx.application import Sphinx

from PyFlyt.base import Randomizer

DOCS_DIR = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def import_object(path: str) -> Any:
    """Imports ``package.module.Name`` and returns ``Name``."""
    module_name, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module_name), name)


def inline(text: str) -> list[nodes.Node]:
    """Converts text with `code` or ``code`` spans to docutils nodes."""
    out: list[nodes.Node] = []
    for index, part in enumerate(re.split(r"``(.+?)``|`(.+?)`", text)):
        if part is None or part == "":
            continue
        if index % 3 == 0:
            out.append(nodes.Text(part))
        else:
            out.append(nodes.literal(part, part))
    return out


def code(text: str) -> list[nodes.Node]:
    """One literal node."""
    return [nodes.literal(text, text)]


def make_table(
    headers: list[str], rows: list[list[list[nodes.Node]]], classes: list[str]
) -> nodes.Node:
    """Builds a table node. A cell is a list of inline nodes."""
    table = nodes.table(classes=["pyflyt-table", *classes])
    group = nodes.tgroup(cols=len(headers))
    table += group
    for _ in headers:
        group += nodes.colspec(colwidth=1)
    head = nodes.thead()
    group += head
    head_row = nodes.row()
    head += head_row
    for header in headers:
        entry = nodes.entry()
        entry += nodes.paragraph("", header)
        head_row += entry
    body = nodes.tbody()
    group += body
    for row in rows:
        row_node = nodes.row()
        body += row_node
        for header, cell in zip(headers, row):
            entry = nodes.entry()
            paragraph = nodes.paragraph()
            # on a narrow screen the row is stacked and this label names the cell
            if cell:
                paragraph += nodes.inline("", header, classes=["pyflyt-cell-label"])
                paragraph += nodes.Text(" ")
            paragraph += cell
            entry += paragraph
            row_node += entry
    # a wrapper so that a wide table scrolls inside itself on a narrow screen
    wrapper = nodes.container(classes=["pyflyt-table-wrap"])
    wrapper += table
    return wrapper


def class_xref(cls: type, text: None | str = None) -> nodes.Node:
    """A link to the reference entry of a class, if the entry exists."""
    target = f"{cls.__module__}.{cls.__qualname__}"
    label = text or cls.__name__
    xref = addnodes.pending_xref(
        "",
        refdomain="py",
        reftype="class",
        reftarget=target,
        refwarn=False,
        refexplicit=True,
    )
    xref += nodes.literal(label, label)
    return xref


# --------------------------------------------------------------------------- #
# pyflyt-config
# --------------------------------------------------------------------------- #

ATTRIBUTE_RE = re.compile(r"^(\w+)\s*(?:\((.*)\))?:\s*(.*)$")


def parse_attributes(doc: None | str) -> dict[str, tuple[str, str]]:
    """Parses the ``Attributes:`` section of a Google docstring.

    Returns ``{name: (type text, description)}``.
    """
    if not doc:
        return {}
    lines = inspect.cleandoc(doc).splitlines()
    try:
        start = lines.index("Attributes:") + 1
    except ValueError:
        return {}
    out: dict[str, tuple[str, str]] = {}
    current: None | str = None
    for line in lines[start:]:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            break
        match = ATTRIBUTE_RE.match(line.strip())
        if indent == 4 and match:
            current = match.group(1)
            out[current] = (match.group(2) or "", match.group(3).strip())
        elif current is not None:
            type_text, description = out[current]
            out[current] = (type_text, f"{description} {line.strip()}".strip())
    return out


def origin_class(cls: type) -> type:
    """The generic origin of a parametrized pydantic model, else the class."""
    metadata = getattr(cls, "__pydantic_generic_metadata__", None)
    if metadata and metadata.get("origin") is not None:
        return metadata["origin"]
    return cls


def model_lineage(model: type[BaseModel]) -> list[type]:
    """The pydantic ancestors of a model, itself first, generics collapsed."""
    lineage: list[type] = []
    for klass in model.__mro__:
        klass = origin_class(klass)
        if klass is BaseModel or not issubclass(klass, BaseModel):
            continue
        if klass not in lineage:
            lineage.append(klass)
    return lineage


def field_origins(model: type[BaseModel]) -> dict[str, type]:
    """Maps each field to the first class that declares it."""
    origins: dict[str, type] = {}
    for klass in reversed(model_lineage(model)):
        for name in vars(klass).get("__annotations__", {}):
            if name in model.model_fields and name not in origins:
                origins[name] = klass
    for name in model.model_fields:
        origins.setdefault(name, origin_class(model))
    return origins


def preset_name(value: BaseModel) -> None | str:
    """The name of the preset constant that equals a Config, if there is one."""
    presets = importlib.import_module("PyFlyt.core.vehicles.presets")
    for name, preset in vars(presets).items():
        if name.isupper() and not name.startswith("_") and type(preset) is type(value):
            if preset == value:
                return name
    return None


def short_repr(value: Any, limit: int = 48) -> str:
    """A repr that names presets and keeps nested models short."""
    if isinstance(value, Randomizer):
        rules = len(value.rules)
        # the base is a preset name or only its class: the whole repr of a
        # nested Config is one long word that widens the column
        base = preset_name(value.base) or f"{type(value.base).__name__}(...)"
        return f"Randomizer({base}, {rules} rules)"
    if isinstance(value, tuple) and value and all(isinstance(v, BaseModel) for v in value):
        # a sequence of models, such as a vehicle pool: name each entry
        items = [short_repr(v, limit) for v in value]
        text = f"({', '.join(items)}{',' if len(items) == 1 else ''})"
        if len(text) <= 2 * limit:
            return text
        return f"({items[0]}, ... {len(items)} entries)"
    if isinstance(value, BaseModel):
        name = preset_name(value)
        if name is not None:
            return name
        cls = type(value)
        changed = []
        for field_name, field in cls.model_fields.items():
            if field_name == "variant":
                continue
            current = getattr(value, field_name)
            if field.is_required() or current != field.get_default(
                call_default_factory=True
            ):
                changed.append(f"{field_name}={short_repr(current, 24)}")
        text = f"{cls.__name__}({', '.join(changed)})"
        return text if len(text) <= limit + 24 else f"{cls.__name__}(...)"
    if isinstance(value, float):
        return float_text(value)
    if isinstance(value, tuple) and any(isinstance(v, float) for v in value):
        items = [short_repr(v, limit) for v in value]
        text = f"({', '.join(items)}{',' if len(items) == 1 else ''})"
    else:
        text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def float_text(value: float) -> str:
    """A readable text for one float value, such as a default.

    A short ``repr`` stays as it is: ``0.1``, ``1e-06``. A float that is
    exactly a small fraction reads as the fraction: ``1.0 / 7.0`` gives
    ``1/7``, not ``0.14285714285714285``. A multiple of pi reads as ``pi``.
    Any other long value is rounded to 6 significant digits, the precision of
    the space bounds: ``39777.8642087865`` gives ``39777.9``.
    """
    if value in (float("inf"), float("-inf")):
        return "inf" if value > 0 else "-inf"
    if value in (np.pi, -np.pi, np.pi / 2, 2 * np.pi):
        return number(value)
    text = repr(float(value))
    if len(text.lstrip("-")) <= 10:
        return text
    fraction = Fraction(value).limit_denominator(100)
    if fraction.denominator > 1 and float(fraction) == value:
        return f"{fraction.numerator}/{fraction.denominator}"
    return f"{value:.6g}"


def type_text(annotation: Any) -> str:
    """A short, readable form of a type annotation."""
    if isinstance(annotation, type):
        return annotation.__name__
    text = str(annotation)
    text = re.sub(r"\b[\w.]+\.(\w+)", r"\1", text)
    return text.replace("NoneType", "None").replace("Union", "").replace("typing.", "")


# the type aliases of `PyFlyt.base.types` and the `Any*Config` aliases, as the
# plain Python type that a reader writes; `constraint_text` reads the alias
# names first, so the constraint of an alias is not lost
READABLE_TYPES = {
    "StrictBool": "bool",
    "StrictInt": "int",
    "StrictStr": "str",
    "PositiveFloat": "float",
    "NonNegativeFloat": "float",
    "UnitInterval": "float",
    "PositiveInt": "int",
    "NonNegativeInt": "int",
    "Vec2": "tuple[float, float]",
    "Vec3": "tuple[float, float, float]",
    "NonNegativeVec3": "tuple[float, float, float]",
    "UnitVec3": "tuple[float, float, float]",
    "Vec4": "tuple[float, float, float, float]",
}


def _close_bracket(text: str, start: int) -> int:
    """The index of the ``]`` that closes the ``[`` at ``start``."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "[":
            depth += 1
        elif text[index] == "]":
            depth -= 1
            if depth == 0:
                return index
    return len(text) - 1


def readable_type(declared: str, annotation: Any) -> str:
    """The declared type of a field, in the names of plain Python.

    A ``Literal`` shows its values. ``FrozenSequence[X]`` becomes
    ``tuple[X, ...]``, the type that the field stores. ``AnyXConfig`` becomes
    ``XConfig``: the field accepts each member of that variant family.
    """
    if get_origin(annotation) is Literal:
        return " | ".join(repr(value) for value in get_args(annotation))
    text = declared
    while "FrozenSequence[" in text:
        start = text.index("FrozenSequence[")
        open_index = start + len("FrozenSequence")
        end = _close_bracket(text, open_index)
        inner = text[open_index + 1 : end]
        text = f"{text[:start]}tuple[{inner}, ...]{text[end + 1 :]}"
    text = re.sub(r"\bAny(\w+Config)\b", r"\1", text)
    return re.sub(
        r"\b(\w+)\b", lambda match: READABLE_TYPES.get(match[1], match[1]), text
    )


# a strict type accepts only its own Python type; the plain words say what a
# lax pydantic field would convert and this field rejects
STRICT_TEXT = {
    bool: "`True` or `False` only, not `0` or `1`",
    int: "an `int` only, not `1.0` or `'1'`",
    str: "a `str` only, not a number",
}
STRICT_NAMES = {"StrictBool": bool, "StrictInt": int, "StrictStr": str}


def constraint_text(field: FieldInfo, declared_type: str) -> str:
    """The constraints of a field, from its metadata and its declared type."""
    parts: list[str] = []
    symbols = {"gt": ">", "ge": "≥", "lt": "<", "le": "≤"}
    for item in field.metadata:
        for attribute, symbol in symbols.items():
            bound = getattr(item, attribute, None)
            if bound is not None:
                parts.append(f"{symbol} {bound:g}")
        if getattr(item, "strict", None) and field.annotation in STRICT_TEXT:
            parts.append(STRICT_TEXT[field.annotation])
        for attribute in ("min_length", "max_length"):
            bound = getattr(item, attribute, None)
            if bound is not None:
                parts.append(f"{attribute.replace('_', ' ')} {bound}")
    by_name = {
        "Positive": "> 0",
        "NonNegative": "≥ 0",
        **{name: STRICT_TEXT[kind] for name, kind in STRICT_NAMES.items()},
        "UnitVec3": "normalized to length 1",
        "UnitInterval": "0 to 1",
    }
    for key, text in by_name.items():
        if key in declared_type and text not in parts:
            parts.append(text)
    return ", ".join(parts)


def summary_line(cls: type) -> str:
    """The first paragraph of the own docstring of a class, as one line.

    A Sphinx role such as ``:class:`X``` becomes the code span ```X```.
    """
    doc = vars(cls).get("__doc__")
    if not doc:
        return ""
    paragraph = inspect.cleandoc(doc).split("\n\n")[0]
    text = " ".join(line.strip() for line in paragraph.splitlines())
    return re.sub(r":\w+:`~?([^`]+)`", r"`\1`", text)


def variant_line(model: type[BaseModel]) -> None | nodes.Node:
    """One short line that gives the variant of a member of a variant family.

    The field tables do not list the ``variant`` field: it is the same field in
    each member, and the class sets it. A member gets ``Variant: `name```; the
    root of a family gets one line that says so. The word links to the concept
    page that explains variant families. A model without a ``variant`` field
    gets no line.
    """
    field = model.model_fields.get("variant")
    if field is None:
        return None
    line = nodes.paragraph(classes=["pyflyt-variant"])
    link = addnodes.pending_xref(
        "",
        refdomain="std",
        reftype="doc",
        reftarget="/concepts/variant_families",
        refexplicit=True,
        refwarn=True,
    )
    if get_origin(field.annotation) is Literal:
        link += nodes.Text("Variant")
        line += link
        line += nodes.Text(": ")
        line += code(str(field.default))
    else:
        line += nodes.Text("The root of a ")
        link += nodes.Text("variant family")
        line += link
        line += nodes.Text(". Each member sets its own ")
        line += code("variant")
        line += nodes.Text(".")
    return line


def section_id(document: nodes.document, name: str) -> str:
    """A free element id for the section of a class, the plain name first."""
    base = nodes.make_id(name)
    candidate, index = base, 1
    while candidate in document.ids:
        index += 1
        candidate = f"{base}-{index}"
    return candidate


class ConfigDirective(Directive):
    """Renders the field table of a pydantic model under a heading.

    The output is a section: its title is the class name, then the first line
    of the docstring, then the variant line of a variant family member, then
    the table. The section gets the id of the class name in lower case, for
    example ``#constantwindconfig``, so that a page can link to it. If the
    heading of the page section already is the class name (``## `AviaryConfig```),
    the directive makes no second heading: the table goes under that one.

    The table lists each field that a reader can set, the inherited fields
    included, in one table: the fields of the model first, then the fields of
    each base class. The ``variant`` field is not a row: the variant line
    gives it. ``:no-inherited:`` keeps only the fields of the model.
    ``:no-heading:`` gives only the variant line and the table; the autodoc
    entry of a class uses it, because its signature line is the heading.
    ``:flat:`` is accepted for old pages and changes nothing.
    """

    required_arguments = 1
    option_spec = {
        "no-inherited": directives.flag,
        "no-heading": directives.flag,
        "flat": directives.flag,
    }

    def run(self) -> list[nodes.Node]:
        """Builds the heading, the lines below it and the field table."""
        model = import_object(self.arguments[0])
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise self.error(f"{self.arguments[0]} is not a pydantic model")
        table = self.field_table(model)
        variant = variant_line(model)
        if "no-heading" in self.options:
            return [variant, table] if variant is not None else [table]

        name = model.__name__
        if self.section_title() == name:
            # the page heading already names the class, for example
            # "## `AviaryConfig`": the table goes under it, after the page text
            return [variant, table] if variant is not None else [table]
        document = self.state.document
        section = nodes.section(classes=["pyflyt-config-section"])
        section["ids"].append(section_id(document, name))
        section += nodes.title("", "", nodes.literal(name, name))
        document.note_implicit_target(section, section)
        summary = summary_line(model)
        if summary:
            section += nodes.paragraph("", "", *inline(summary))
        if variant is not None:
            section += variant
        section += table
        return [section]

    def section_title(self) -> str:
        """The title text of the section that holds the directive."""
        # a MyST page gives a mock state whose renderer holds the current node;
        # a reStructuredText parse gives the node as `state.parent`
        renderer = getattr(self.state, "_renderer", None)
        node = (
            renderer.current_node
            if renderer is not None
            else getattr(self.state, "parent", None)
        )
        while node is not None and not isinstance(node, nodes.section):
            node = node.parent
        if node is None or not node.children or not isinstance(node[0], nodes.title):
            return ""
        return node[0].astext()

    def field_table(self, model: type[BaseModel]) -> nodes.Node:
        """The field table of a model, or one line if it has no field."""
        lineage = model_lineage(model)
        docs: dict[str, tuple[str, str]] = {}
        for klass in reversed(lineage):
            docs.update(parse_attributes(klass.__doc__))
        origins = field_origins(model)

        groups: dict[type, list[list[list[nodes.Node]]]] = {}
        for name, field in model.model_fields.items():
            origin = origins[name]
            if "no-inherited" in self.options and origin is not origin_class(model):
                continue
            if name == "variant":
                # the variant line below the heading gives it
                continue
            declared, description = docs.get(name, ("", ""))
            declared = declared or type_text(field.annotation)
            shown_type = readable_type(declared, field.annotation)
            if field.is_required():
                default: list[nodes.Node] = [nodes.emphasis("", "required")]
            else:
                value = field.get_default(call_default_factory=True)
                default = code(short_repr(value))
            constraint = constraint_text(field, declared)
            if description:
                description = description[0].upper() + description[1:]
            # three columns so that the table fits the content column: the type
            # goes under the field name, the constraint under the description
            # the text between the name and the type keeps them apart in the
            # page text (a search engine, a screen reader, a copy of the page);
            # the CSS puts the type on its own line
            field_cell: list[nodes.Node] = [
                *code(name),
                nodes.inline("", ": ", classes=["pyflyt-field-sep"]),
                nodes.inline("", shown_type, classes=["pyflyt-field-type"]),
            ]
            description_cell: list[nodes.Node] = inline(description)
            if constraint:
                description_cell.append(
                    nodes.inline(
                        "",
                        "",
                        *inline(f"Constraint: {constraint}"),
                        classes=["pyflyt-constraint"],
                    )
                )
            groups.setdefault(origin, []).append(
                [field_cell, default, description_cell]
            )

        headers = ["Field and type", "Default", "Description"]
        if not groups:
            return nodes.paragraph("", "This model has no fields that a reader sets.")
        rows = [row for klass in lineage for row in groups.get(klass, [])]
        # the class names the model of the table for `docs_structure_check.py`
        return make_table(
            headers, rows, ["pyflyt-config-table", f"pyflyt-config-{model.__name__}"]
        )


# --------------------------------------------------------------------------- #
# pyflyt-space, pyflyt-info
# --------------------------------------------------------------------------- #

_ENV_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def probe_env(path: str, config_json: str) -> dict[str, Any]:
    """Builds an env without a display and records its spaces and info.

    For a PettingZoo env, ``observation``, ``action`` and ``info`` are dicts
    keyed by agent name, one entry for each of ``possible_agents``.
    """
    key = (path, config_json)
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    env_class = import_object(path)
    overrides = json.loads(config_json) if config_json else {}
    signature = inspect.signature(env_class.__init__)
    config = None
    if overrides:
        annotation = signature.parameters["config"].annotation
        module = importlib.import_module(env_class.__module__)
        config_name = re.findall(r"\w+Config", str(annotation))[-1]
        config = getattr(module, config_name)(**overrides)
    env = env_class(config, None)
    try:
        if hasattr(env, "possible_agents"):
            agents = list(env.possible_agents)
            _, infos = env.reset(seed=0)
            record = {
                "observation": {a: env.observation_space(a) for a in agents},
                "action": {a: env.action_space(a) for a in agents},
                "info": {a: infos[a] for a in agents},
                "agents": agents,
            }
        else:
            _, info = env.reset(seed=0)
            record = {
                "observation": env.observation_space,
                "action": env.action_space,
                "info": info,
                "agents": None,
            }
        record["info_type"] = env.info_type
    finally:
        env.close()
    _ENV_CACHE[key] = record
    return record


def agent_entry(
    directive: Directive, record: dict[str, Any], key: str
) -> tuple[Any, None | str]:
    """Selects one entry of a probed env, for the agent of the ``:agent:`` option.

    A Gymnasium env has one entry. A PettingZoo env has one entry for each
    agent; without ``:agent:`` the first of ``possible_agents`` is used.

    Returns ``(entry, agent name or None)``.
    """
    agent = directive.options.get("agent")
    agents = record["agents"]
    if agents is None:
        if agent is not None:
            raise directive.error(
                f"{directive.arguments[0]} is not a PettingZoo env: remove :agent:"
            )
        return record[key], None
    if agent is None:
        return record[key][agents[0]], None
    if agent not in agents:
        raise directive.error(
            f"{directive.arguments[0]} has no agent {agent!r}; "
            f"the agents are {', '.join(agents)}"
        )
    return record[key][agent], agent


def number(value: float) -> str:
    """A short text for one bound."""
    if np.isposinf(value):
        return "inf"
    if np.isneginf(value):
        return "-inf"
    for name, constant in (("pi", np.pi), ("2 pi", 2 * np.pi), ("pi/2", np.pi / 2)):
        if np.isclose(abs(value), constant) and value != 0:
            return name if value > 0 else f"-{name}"
    return f"{value:g}"


def bound_text(array: np.ndarray) -> str:
    """A short text for the lower or the upper bound of a Box."""
    flat = np.asarray(array, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return ""
    if np.all(flat == flat[0]):
        return number(flat[0])
    if flat.size <= 8:
        return ", ".join(number(v) for v in flat)
    values, counts = np.unique(flat, return_counts=True)
    common = values[np.argmax(counts)]
    others = np.flatnonzero(flat != common)
    if others.size <= 3:
        exceptions = ", ".join(f"[{i}]: {number(flat[i])}" for i in others)
        return f"{number(common)}; {exceptions}"
    return f"{number(flat.min())} to {number(flat.max())} (differs by element)"


def space_rows(key: str, space: Any) -> list[list[list[nodes.Node]]]:
    """The table rows that describe a Gymnasium space."""
    from gymnasium import spaces

    name = code(key) if key else [nodes.Text("(whole space)")]
    if isinstance(space, spaces.Dict):
        rows = []
        for child_key, child in space.spaces.items():
            rows += space_rows(f"{key}.{child_key}" if key else child_key, child)
        return rows
    if isinstance(space, spaces.Box):
        return [
            [
                name,
                code("Box"),
                code(str(space.shape)),
                code(str(space.dtype)),
                code(bound_text(space.low)),
                code(bound_text(space.high)),
            ]
        ]
    if isinstance(space, spaces.Sequence):
        inner = space.feature_space
        row = space_rows(key, inner)[0]
        shape = getattr(inner, "shape", None)
        if getattr(space, "stack", False):
            stacked = f"(n, {', '.join(str(s) for s in shape)})" if shape else "(n,)"
        else:
            stacked = f"n x {shape}" if shape else "n items"
        row[1] = code(f"Sequence of {type(inner).__name__}")
        row[2] = code(stacked)
        return [row]
    return [[name, code(type(space).__name__), code(str(space)), [], [], []]]


class SpaceDirective(Directive):
    """Renders the observation space or the action space of an env."""

    required_arguments = 1
    option_spec = {
        "kind": lambda arg: directives.choice(arg, ("observation", "action")),
        "config": directives.unchanged,
        "agent": directives.unchanged_required,
    }

    def run(self) -> list[nodes.Node]:
        """Builds the env and describes one of its spaces."""
        kind = self.options.get("kind", "observation")
        config_json = self.options.get("config", "")
        try:
            record = probe_env(self.arguments[0], config_json)
        except Exception as error:  # noqa: BLE001
            raise self.error(f"cannot build {self.arguments[0]}: {error!r}") from error
        space, agent = agent_entry(self, record, kind)
        rows = space_rows("", space)
        headers = ["Key", "Space", "Shape", "Dtype", "Low", "High"]
        if len(rows) == 1 and not isinstance(rows[0][0][0], nodes.literal):
            headers = headers[1:]
            rows = [rows[0][1:]]
        caption = nodes.paragraph(classes=["pyflyt-table-caption"])
        label = f"{kind.capitalize()} space"
        if agent is not None:
            caption += nodes.Text(f"{label} of agent ")
            caption += nodes.literal(agent, agent)
            label = f" ({len(record['agents'])} agents)"
        elif record["agents"]:
            label += f" of one agent ({len(record['agents'])} agents)"
        if config_json:
            label += " with "
            caption += nodes.Text(label)
            overrides = json.loads(config_json)
            text = ", ".join(f"{k}={v!r}" for k, v in overrides.items())
            caption += nodes.literal(text, text)
        else:
            caption += nodes.Text(f"{label} with the default config")
        caption += nodes.Text(".")
        return [caption, make_table(headers, rows, ["pyflyt-space-table"])]


class InfoDirective(Directive):
    """Renders the info keys of an env from its info model and a real reset."""

    required_arguments = 1
    option_spec = {
        "config": directives.unchanged,
        "agent": directives.unchanged_required,
    }

    def run(self) -> list[nodes.Node]:
        """Builds the env, resets it and lists the keys of its info."""
        try:
            record = probe_env(self.arguments[0], self.options.get("config", ""))
        except Exception as error:  # noqa: BLE001
            raise self.error(f"cannot build {self.arguments[0]}: {error!r}") from error
        info, agent = agent_entry(self, record, "info")
        info_type = record["info_type"]
        docs: dict[str, tuple[str, str]] = {}
        for klass in reversed(model_lineage(info_type)):
            docs.update(parse_attributes(klass.__doc__))
        rows = []
        for key, value in info.items():
            description = docs.get(key, ("", ""))[1]
            if description:
                description = description[0].upper() + description[1:]
            rows.append(
                [
                    code(key),
                    code(type(value).__name__),
                    code(float_text(value) if isinstance(value, float) else repr(value)),
                    inline(description),
                ]
            )
        caption = nodes.paragraph(classes=["pyflyt-table-caption"])
        caption += nodes.Text("Keys of ")
        caption += nodes.literal("info", "info")
        if agent is not None:
            caption += nodes.Text(" of agent ")
            caption += nodes.literal(agent, agent)
        elif record["agents"]:
            caption += nodes.Text(" of one agent")
        caption += nodes.Text(", from the info model ")
        caption += class_xref(info_type)
        caption += nodes.Text(".")
        headers = ["Key", "Type", "Value after reset", "Description"]
        return [caption, make_table(headers, rows, ["pyflyt-info-table"])]


# --------------------------------------------------------------------------- #
# pyflyt-presets
# --------------------------------------------------------------------------- #


class PresetsDirective(Directive):
    """Renders the table of the vehicle presets.

    The content of the directive gives the description of each preset for a
    reader, one line each: ``NAME: description``. The build fails if a preset
    has no line, or if a line names no preset, so that the table stays
    complete when a preset is added.
    """

    has_content = True

    def descriptions(self, names: list[str]) -> dict[str, str]:
        """Reads the ``NAME: description`` lines of the content."""
        out: dict[str, str] = {}
        for line in self.content:
            if not line.strip():
                continue
            name, separator, text = line.partition(":")
            if not separator or not text.strip():
                raise self.error(f"write each line as 'NAME: description': {line!r}")
            out[name.strip()] = text.strip()
        missing = [name for name in names if name not in out]
        unknown = [name for name in out if name not in names]
        if missing or unknown:
            raise self.error(
                f"pyflyt-presets: no description for {missing}; "
                f"no preset for the descriptions {unknown}"
            )
        return out

    def run(self) -> list[nodes.Node]:
        """Lists each preset constant with its builder and its class."""
        presets = importlib.import_module("PyFlyt.core.vehicles.presets")
        vehicles = importlib.import_module("PyFlyt.core.vehicles")
        names = [
            name
            for name, value in vars(presets).items()
            if name.isupper()
            and isinstance(value, BaseModel)
            and not name.startswith("_")
        ]
        summaries = self.descriptions(names)
        rows = []
        for name in names:
            value = getattr(presets, name)
            builder = getattr(presets, name.lower(), None)
            summary = summaries[name]
            module = (
                "PyFlyt.core.vehicles"
                if hasattr(vehicles, name)
                else "PyFlyt.core.vehicles.presets"
            )
            rows.append(
                [
                    code(name),
                    inline(summary),
                    [class_xref(type(value))],
                    code(", ".join(str(m) for m in value.builtin_modes())),
                    code(f"{name.lower()}()") if builder else [],
                    code(module),
                ]
            )
        headers = [
            "Constant",
            "Vehicle",
            "Class",
            "Built-in modes",
            "Builder function",
            "Import from",
        ]
        return [make_table(headers, rows, ["pyflyt-presets-table"])]


# --------------------------------------------------------------------------- #
# pyflyt-diagram, pyflyt-clip
# --------------------------------------------------------------------------- #


class DiagramDirective(Directive):
    """Inlines a hand-authored SVG from ``_diagrams/`` in a captioned figure.

    The SVG is inline so that it can use ``currentColor`` and the CSS
    variables of the theme. The content of the directive is the caption.
    """

    required_arguments = 1
    has_content = True
    option_spec = {"alt": directives.unchanged_required}

    def run(self) -> list[nodes.Node]:
        """Reads the SVG file and wraps it in a figure."""
        name = self.arguments[0]
        path = DOCS_DIR / "_diagrams" / f"{name}.svg"
        self.state.document.settings.env.note_dependency(str(path))
        svg = path.read_text(encoding="utf-8")
        alt = html.escape(self.options["alt"])
        label = f"diagram-{name}"
        # the alt text is the accessible description of the inline SVG
        svg = svg.replace(
            "<svg ",
            f'<svg role="img" aria-labelledby="{label}-title" ',
            1,
        )
        svg = re.sub(
            r"(<svg[^>]*>)", rf'\1<title id="{label}-title">{alt}</title>', svg, count=1
        )
        figure = nodes.container(classes=["pyflyt-diagram", f"pyflyt-diagram-{name}"])
        figure += nodes.raw("", f'<div class="pyflyt-diagram-svg">{svg}</div>', format="html")
        caption = nodes.paragraph(classes=["pyflyt-diagram-caption"])
        caption += inline(" ".join(self.content))
        figure += caption
        return [figure]


class ClipDirective(Directive):
    """Embeds a looping, muted clip from ``_static/clips/`` with a poster.

    When the video file does not exist, only the poster image is shown.
    """

    required_arguments = 1
    has_content = True
    option_spec = {"alt": directives.unchanged_required}

    def run(self) -> list[nodes.Node]:
        """Writes the video element; the path is relative to the page."""
        name = self.arguments[0]
        env = self.state.document.settings.env
        depth = env.docname.count("/")
        prefix = "../" * depth + "_static/clips/"
        clips = DOCS_DIR / "_static" / "clips"
        alt = html.escape(self.options["alt"])
        poster = f"{prefix}{name}.jpg"
        sources = "".join(
            f'<source src="{prefix}{name}.{ext}" type="video/{ext}">'
            for ext in ("mp4",)
            if (clips / f"{name}.{ext}").exists()
        )
        if sources:
            media = (
                # `_static/pyflyt.js` starts the video when it is on screen
                f'<video class="pyflyt-clip-video" data-autoplay loop muted '
                f'playsinline preload="none" poster="{poster}" aria-label="{alt}" '
                f'width="480" height="360">{sources}</video>'
            )
        else:
            media = (
                f'<img class="pyflyt-clip-video" src="{poster}" alt="{alt}" '
                f'loading="lazy" width="480" height="360">'
            )
        figure = nodes.container(classes=["pyflyt-clip"])
        figure += nodes.raw("", media, format="html")
        if self.content:
            caption = nodes.paragraph(classes=["pyflyt-diagram-caption"])
            caption += inline(" ".join(self.content))
            figure += caption
        return [figure]


# --------------------------------------------------------------------------- #
# pyflyt-unverified
# --------------------------------------------------------------------------- #

# the one text of the mark; `PyFlyt.gymnasium_envs.UNVERIFIED_ENV_IDS` and
# `PyFlyt.pettingzoo_envs.UNVERIFIED_ENVS` list the environments that carry it, and
# `tools/docs_unverified_check.py` checks that each one has a page with it
UNVERIFIED_TITLE = "Unverified environment"
UNVERIFIED_TEXT = (
    "No trained policy confirms that an agent can learn this task.",
    "A later release can change the task: the reward, the spaces and the "
    "termination.",
)


class UnverifiedDirective(Directive):
    """Marks an environment page as unverified.

    The directive has no argument and no content. Put it directly below the
    title of the page. It renders one admonition with a fixed text, so that
    each unverified page shows the same mark.
    """

    def run(self) -> list[nodes.Node]:
        """Builds the admonition."""
        admonition = nodes.admonition(classes=["pyflyt-unverified"])
        admonition += nodes.title(UNVERIFIED_TITLE, UNVERIFIED_TITLE)
        for sentence in UNVERIFIED_TEXT:
            admonition += nodes.paragraph(sentence, sentence)
        return [admonition]


# --------------------------------------------------------------------------- #
# pyflyt-glossary
# --------------------------------------------------------------------------- #


def vocabulary(style_path: Path) -> list[tuple[str, str, str]]:
    """Reads the controlled vocabulary table of ``STYLE.md``.

    Returns ``(approved term, meaning, unapproved synonyms)`` rows.
    """
    rows: list[tuple[str, str, str]] = []
    in_table = False
    for line in style_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| Approved term"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if set(cells[0]) <= {"-", " ", ":"}:
                continue
            rows.append((cells[0], cells[1], cells[2] if len(cells) > 2 else ""))
    return rows


class GlossaryDirective(Directive):
    """Renders the controlled vocabulary of ``STYLE.md`` as a glossary."""

    def run(self) -> list[nodes.Node]:
        """Builds a Sphinx glossary so that ``{term}`` references resolve.

        The directive runs the Sphinx ``glossary`` directive directly. A nested
        parse of reStructuredText source does not work here: on a MyST page,
        the nested parse reads Markdown, and the directive text shows as prose.
        """
        from docutils.statemachine import StringList
        from sphinx.domains.std import Glossary

        style_path = DOCS_DIR / "STYLE.md"
        self.state.document.settings.env.note_dependency(str(style_path))
        # the page is for readers: it shows each definition, not the words that
        # STYLE.md tells writers to avoid
        lines: list[str] = []
        for term, meaning, _avoid in vocabulary(style_path):
            lines.append(term.strip("`"))
            lines.append(f"   {meaning}")
            lines.append("")
        glossary = Glossary(
            "glossary",
            [],
            {"sorted": None},
            StringList(lines, str(style_path)),
            self.lineno,
            self.content_offset,
            "",
            self.state,
            self.state_machine,
        )
        container = nodes.container(classes=["pyflyt-glossary"])
        container += glossary.run()
        return [container]


def strip_model_attributes(
    app: Sphinx, what: str, name: str, obj: Any, options: Any, lines: list[str]
) -> None:
    """Replaces the ``Attributes:`` section of a pydantic model by its table.

    The section and the table say the same thing; the table also shows the
    default and the constraints of each field, read from the live model.
    """
    if not (what == "class" and isinstance(obj, type) and issubclass(obj, BaseModel)):
        return
    if "Attributes:" in lines:
        start = lines.index("Attributes:")
        end = start + 1
        while end < len(lines) and (not lines[end].strip() or lines[end][:1] == " "):
            end += 1
        del lines[start:end]
    if obj.model_fields and "[" not in obj.__name__:
        path = f"{obj.__module__}.{obj.__qualname__}"
        # the signature line of the autodoc entry is the heading of the table
        lines += ["", f".. pyflyt-config:: {path}", "   :no-heading:", ""]


def shorten_config_values(app: Sphinx, doctree: nodes.document) -> None:
    """Shortens the value of a module constant that holds a Config.

    Autodoc writes the whole ``repr`` of a constant after ``=``. For a preset,
    that is thousands of characters of nested Configs, with every float in
    full. The signature keeps the class: ``QUADX_CF2X: MultirotorConfig =
    MultirotorConfig(...)``; the presets page and the class entry give the
    values.
    """
    for desc in doctree.findall(addnodes.desc):
        if desc.get("domain") != "py" or desc.get("objtype") != "data":
            continue
        for signature in desc.findall(addnodes.desc_signature):
            try:
                module = importlib.import_module(signature.get("module", ""))
                value = getattr(module, signature.get("fullname", ""))
            except (ImportError, AttributeError, ValueError):
                continue
            if isinstance(value, BaseModel):
                text = f"{type(value).__name__}(...)"
            elif isinstance(value, tuple) and any(
                isinstance(v, BaseModel) for v in value
            ):
                text = short_repr(value)
            else:
                continue
            for annotation in signature.findall(addnodes.desc_annotation):
                if annotation.astext().strip().startswith("=") and annotation.children:
                    annotation.replace(annotation.children[-1], nodes.Text(text))


def setup(app: Sphinx) -> dict[str, Any]:
    """Registers the directives."""
    app.add_directive("pyflyt-config", ConfigDirective)
    app.add_directive("pyflyt-space", SpaceDirective)
    app.add_directive("pyflyt-info", InfoDirective)
    app.add_directive("pyflyt-presets", PresetsDirective)
    app.add_directive("pyflyt-diagram", DiagramDirective)
    app.add_directive("pyflyt-clip", ClipDirective)
    app.add_directive("pyflyt-unverified", UnverifiedDirective)
    app.add_directive("pyflyt-glossary", GlossaryDirective)
    # before napoleon (priority 500), which would turn the section into fields
    app.connect("autodoc-process-docstring", strip_model_attributes, priority=400)
    app.connect("doctree-read", shorten_config_values)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
