"""Sphinx directives that generate PyFlyt documentation from the live code.

- ``pyflyt-config``: the field table of a pydantic model.
- ``pyflyt-space``: the observation space or the action space of an env.
- ``pyflyt-info``: the info keys of an env.
- ``pyflyt-presets``: the table of the vehicle presets.
- ``pyflyt-flight-modes``: the action and the bounds of each QuadX flight mode
  of an env, from ``PyFlyt.env_base.action_bounds``.
- ``pyflyt-diagram``: an inline SVG from ``_diagrams/`` with a caption.
- ``pyflyt-clip``: a looping video from ``_static/clips/`` with a poster.
- ``pyflyt-unverified``: the standard mark of an unverified env page.
- ``pyflyt-glossary``: the controlled vocabulary of ``STYLE.md``.

The env directives build the env without a display (PyBullet ``DIRECT``).
The extension also holds the autodoc hooks of the reference pages.
"""

from __future__ import annotations

import html
import importlib
import inspect
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, Literal, NamedTuple, Union, get_args, get_origin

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
TOOLS_DIR = DOCS_DIR.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

# a table cell: a list of inline nodes; a row: one cell for each column
Cell = list[nodes.Node]
Row = list[Cell]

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


# a break point in a long word of code: after "_", "(", "[", "=", "," or "/"
# (not before a closing bracket or a space), at a "." between two names, and
# between the words of a CamelCase name
BREAK_RE = re.compile(
    r"(?<=[_(\[=,/])(?=[^\s)\],])|(?<=[A-Za-z_]\.)(?=[A-Za-z_])|(?<=[a-z])(?=[A-Z])"
)
# a word of code up to this length gets no break point
BREAK_MIN = 12


def break_points(text: str) -> list[nodes.Node]:
    """Text with a ``<wbr>`` break point in each long word of code.

    A browser breaks a line at a ``<wbr>`` before it breaks inside a word, and
    a copy of the text does not contain it. Short words stay as they are.
    """
    out: list[nodes.Node] = []
    for word in re.split(r"(\s+)", text):
        parts = BREAK_RE.split(word) if len(word) > BREAK_MIN else [word]
        for index, part in enumerate(parts):
            if index:
                out.append(nodes.raw("", "<wbr>", format="html"))
            if part:
                out.append(nodes.Text(part))
    return out


def add_break_points(node: nodes.Element) -> None:
    """Puts break points in the code and the field types under a node."""
    targets = list(node.findall(nodes.literal)) + [
        inline
        for inline in node.findall(nodes.inline)
        if "pyflyt-field-type" in inline["classes"]
    ]
    for target in targets:
        text = target.astext()
        target.children = []
        target.extend(break_points(text))


def make_table(headers: list[str], rows: list[Row], classes: list[str]) -> nodes.Node:
    """Builds a table node. A cell is a list of inline nodes.

    Each long word of code in a cell gets break points (`break_points`), so
    that a column can be narrower than the word.
    """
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
            add_break_points(paragraph)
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
    """Maps each field to the most derived class that declares it.

    A task Config that declares a field of its base again, to give it a new
    default, owns that field: the field is listed with the fields of the task,
    and ``:no-inherited:`` keeps it.
    """
    origins: dict[str, type] = {}
    for klass in model_lineage(model):
        for name in vars(klass).get("__annotations__", {}):
            if name in model.model_fields and name not in origins:
                origins[name] = klass
    for name in model.model_fields:
        origins.setdefault(name, origin_class(model))
    return origins


def preset_constants() -> dict[str, BaseModel]:
    """Each vehicle preset constant of ``PyFlyt.core.vehicles.presets``.

    A preset is a public ``UPPER_SNAKE`` module constant that holds a Config.
    The presets table and the names in the Default column use this one rule.
    """
    presets = importlib.import_module("PyFlyt.core.vehicles.presets")
    return {
        name: value
        for name, value in vars(presets).items()
        if name.isupper() and not name.startswith("_") and isinstance(value, BaseModel)
    }


def preset_name(value: BaseModel) -> None | str:
    """The name of the preset constant that equals a Config, if there is one."""
    for name, preset in preset_constants().items():
        if type(preset) is type(value) and preset == value:
            return name
    return None


# the length of the text of a default; a nested Config gets its own fields at
# NESTED_LIMIT each, and NESTED_LIMIT more for its class name
DEFAULT_LIMIT = 48
NESTED_LIMIT = 24
# a tuple of this many values or fewer, such as a position, is always whole
SHORT_TUPLE = 4


def tuple_text(items: list[str]) -> str:
    """The text of a tuple from the texts of its items: ``(a, b)``, ``(a,)``."""
    return f"({', '.join(items)}{',' if len(items) == 1 else ''})"


def model_text(value: BaseModel) -> str:
    """A preset name, or the class with the fields that differ from the default."""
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
            changed.append(f"{field_name}={short_repr(current, NESTED_LIMIT)}")
    text = f"{cls.__name__}({', '.join(changed)})"
    return text if len(text) <= DEFAULT_LIMIT + NESTED_LIMIT else f"{cls.__name__}(...)"


def is_short_numbers(value: object) -> bool:
    """Whether a value is a number, or a short tuple of short tuples of numbers.

    A position ``(0.0, 0.0, 1.0)`` and the 4 spawn positions of a fleet are
    short; a default of this kind is always shown whole.
    """
    if isinstance(value, int | float):
        return True
    return (
        isinstance(value, tuple)
        and len(value) <= SHORT_TUPLE
        and all(is_short_numbers(v) for v in value)
    )


def sequence_text(value: tuple[object, ...], limit: int) -> str:
    """A tuple whole, or its first item and its length; never cut in an item."""
    items = [short_repr(v, limit) for v in value]
    text = tuple_text(items)
    # a sequence of models, such as a vehicle pool, has room for 2 names
    budget = 2 * limit if any(isinstance(v, BaseModel) for v in value) else limit
    if len(text) <= budget or is_short_numbers(value):
        return text
    return f"({items[0]}, ... {len(items)} entries)"


def short_repr(value: object, limit: int = DEFAULT_LIMIT) -> str:
    """A readable text for a default: presets by name, nested models short."""
    if isinstance(value, Randomizer):
        # the base is a preset name or only its class: the whole repr of a
        # nested Config is one long word
        base = preset_name(value.base) or f"{type(value.base).__name__}(...)"
        return f"Randomizer({base}, {len(value.rules)} rules)"
    if isinstance(value, BaseModel):
        return model_text(value)
    if isinstance(value, float):
        return float_text(value)
    if isinstance(value, tuple) and value:
        return sequence_text(value, limit)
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


def plain_type(annotation: object) -> str:
    """A type annotation in the names of plain Python, without its constraints.

    ``Annotated[float, Gt(0)]`` gives ``float``; ``tuple[PositiveFloat, ...]``
    gives ``tuple[float, ...]``.
    """
    if get_origin(annotation) is Annotated:
        return plain_type(get_args(annotation)[0])
    if annotation is Ellipsis:
        return "..."
    if isinstance(annotation, type) and not get_args(annotation):
        return annotation.__name__
    origin = get_origin(annotation)
    if origin is tuple:
        return f"tuple[{', '.join(plain_type(a) for a in get_args(annotation))}]"
    return type_text(annotation)


def readable_types() -> dict[str, str]:
    """The constrained aliases of ``PyFlyt.base.types``, as plain Python types.

    For example ``PositiveFloat`` gives ``float`` and ``Vec3`` gives
    ``tuple[float, float, float]``. The table is read from the module, so a new
    alias needs no change here. The constraint of an alias is not lost: the
    table reads it from the live field (`constraint_text`).
    """
    module = importlib.import_module("PyFlyt.base.types")
    out: dict[str, str] = {}
    for name in module.__all__:
        alias = getattr(module, name)
        if get_origin(alias) is Annotated or get_origin(alias) is tuple:
            out[name] = plain_type(alias)
    return out


READABLE_TYPES = readable_types()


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


# a private name in a declared type, such as `_HalfExtents`: the reader cannot
# import it, and its constraints do not show
PRIVATE_NAME_RE = re.compile(r"(?<![\w.])_[A-Za-z]\w*")
BOUND_SYMBOLS = {"gt": ">", "ge": "≥", "lt": "<", "le": "≤"}


def bound_parts(metadata: list[object] | tuple[object, ...]) -> list[str]:
    """The numeric bounds and length limits of a list of pydantic metadata.

    A lower bound and an upper bound together read as a range, ``0 to 1``.
    The strictness of a type (``StrictBool``) is not a constraint here: the
    type column names the type, and the concept page explains strict types.
    """
    bounds: dict[str, float] = {}
    lengths: list[str] = []
    for item in metadata:
        for attribute in BOUND_SYMBOLS:
            bound = getattr(item, attribute, None)
            if bound is not None:
                bounds[attribute] = bound
        for attribute in ("min_length", "max_length"):
            length = getattr(item, attribute, None)
            if length is not None:
                lengths.append(f"{attribute.replace('_', ' ')} {length}")
    if "ge" in bounds and "le" in bounds:
        parts = [f"{bounds.pop('ge'):g} to {bounds.pop('le'):g}"]
    else:
        parts = []
    parts += [f"{BOUND_SYMBOLS[key]} {value:g}" for key, value in bounds.items()]
    return parts + lengths


def nested_constraints(annotation: object, element: bool = False) -> list[str]:
    """The bounds inside a type, such as each value of ``NonNegativeVec3``.

    Args:
        annotation (object): the type, or a part of it.
        element (bool): whether the type is an element of a tuple.
    """
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        parts = bound_parts(args[1:])
        if element:
            parts = [f"each value {part}" for part in parts]
        return parts + nested_constraints(args[0], element)
    if origin is tuple:
        return [p for a in args if a is not Ellipsis for p in nested_constraints(a, True)]
    if origin in (Union, UnionType):
        return [p for a in args for p in nested_constraints(a, element)]
    return []


def constraint_text(field: FieldInfo) -> str:
    """The constraints of a field, read from the live field, each one time."""
    unit_vector = get_args(importlib.import_module("PyFlyt.base.types").UnitVec3)[1:]
    parts = bound_parts(field.metadata)
    parts += nested_constraints(field.annotation)
    if any(item in unit_vector for item in field.metadata):
        parts.append("normalized to length 1")
    return ", ".join(dict.fromkeys(parts))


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


def rates_caption(model: type[BaseModel]) -> None | nodes.Node:
    """The rates of the default Config of an environment, as one caption.

    An environment Config gives ``agent_hz``; its vehicle gives ``control_hz``;
    ``env_step_ratio`` is the count of control steps in one agent step. A
    model that is not an environment Config, or that has no default (a base
    class with a required field), gets no caption.
    """
    env_config = importlib.import_module("PyFlyt.env_base.env_config")
    if not issubclass(model, env_config.BaseEnvConfig):
        return None
    try:
        config = model()
    except (TypeError, ValueError):
        return None
    caption = nodes.paragraph(classes=["pyflyt-table-caption"])
    caption += nodes.Text("With the default Config, the agent acts at ")
    caption += code(f"agent_hz={config.agent_hz}")
    caption += nodes.Text(" and the vehicle at ")
    caption += code(f"control_hz={config.vehicle.control_hz}")
    caption += nodes.Text(
        f". Thus one agent step contains {config.env_step_ratio} control steps ("
    )
    caption += code("env_step_ratio")
    caption += nodes.Text(").")
    return caption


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

    The table of an environment Config has a caption with the rates of its
    default Config: ``agent_hz``, ``control_hz`` and ``env_step_ratio``.
    """

    required_arguments = 1
    option_spec = {
        "no-inherited": directives.flag,
        "no-heading": directives.flag,
    }

    def run(self) -> list[nodes.Node]:
        """Builds the heading, the lines below it and the field table."""
        model = import_object(self.arguments[0])
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise self.error(f"{self.arguments[0]} is not a pydantic model")
        table = self.field_table(model)
        variant = variant_line(model)
        blocks = [
            block
            for block in (variant, rates_caption(model), table)
            if block is not None
        ]
        if "no-heading" in self.options:
            return blocks

        name = model.__name__
        if self.section_title() == name:
            # the page heading already names the class, for example
            # "## `AviaryConfig`": the table goes under it, after the page text
            return blocks
        document = self.state.document
        section = nodes.section(classes=["pyflyt-config-section"])
        section["ids"].append(section_id(document, name))
        section += nodes.title("", "", nodes.literal(name, name))
        document.note_implicit_target(section, section)
        summary = summary_line(model)
        if summary:
            section += nodes.paragraph("", "", *inline(summary))
        section += blocks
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

        groups: dict[type, list[Row]] = {}
        for name, field in model.model_fields.items():
            origin = origins[name]
            if "no-inherited" in self.options and origin is not origin_class(model):
                continue
            if name == "variant":
                # the variant line below the heading gives it
                continue
            declared, description = docs.get(name, ("", ""))
            private = PRIVATE_NAME_RE.search(declared)
            if private:
                raise self.error(
                    f"{model.__name__}.{name}: the docstring type {declared!r} "
                    f"names the private {private[0]!r}; write the public type"
                )
            declared = declared or type_text(field.annotation)
            shown_type = readable_type(declared, field.annotation)
            if field.is_required():
                default: Cell = [nodes.emphasis("", "required")]
            else:
                value = field.get_default(call_default_factory=True)
                default = code(short_repr(value))
            constraint = constraint_text(field)
            if description:
                description = description[0].upper() + description[1:]
            # three columns so that the table fits the content column: the type
            # goes under the field name, the constraint under the description
            # the text between the name and the type keeps them apart in the
            # page text (a search engine, a screen reader, a copy of the page);
            # the CSS puts the type on its own line
            field_cell: Cell = [
                *code(name),
                nodes.inline("", ": ", classes=["pyflyt-field-sep"]),
                nodes.inline("", shown_type, classes=["pyflyt-field-type"]),
            ]
            description_cell: Cell = inline(description)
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

class EnvProbe(NamedTuple):
    """The spaces and the info of an env after one ``reset``.

    Each entry is keyed by agent name: one entry for each of
    ``possible_agents`` of a PettingZoo env, and one entry with the key ``""``
    for a Gymnasium env.

    Attributes:
        agents (tuple[str, ...]): the agent names; empty for a Gymnasium env.
        observation (dict[str, object]): the observation space of each agent.
        action (dict[str, object]): the action space of each agent.
        info (dict[str, dict[str, object]]): the info of each agent.
        info_type (type[BaseModel]): the info model of the env.
    """

    agents: tuple[str, ...]
    observation: dict[str, object]
    action: dict[str, object]
    info: dict[str, dict[str, object]]
    info_type: type[BaseModel]


_ENV_CACHE: dict[tuple[str, str], EnvProbe] = {}


def env_config_class(env_class: type) -> type[BaseModel]:
    """The Config class of an env class, from the annotation of ``config``."""
    annotation = inspect.signature(env_class.__init__).parameters["config"].annotation
    module = importlib.import_module(env_class.__module__)
    return getattr(module, re.findall(r"\w+Config", str(annotation))[-1])


def probe_env(path: str, config_json: str) -> EnvProbe:
    """Builds an env without a display and records its spaces and info."""
    key = (path, config_json)
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    env_class = import_object(path)
    overrides = json.loads(config_json) if config_json else {}
    config = env_config_class(env_class)(**overrides) if overrides else None
    env = env_class(config, None)
    try:
        if hasattr(env, "possible_agents"):
            agents = tuple(env.possible_agents)
            _, infos = env.reset(seed=0)
            probe = EnvProbe(
                agents=agents,
                observation={a: env.observation_space(a) for a in agents},
                action={a: env.action_space(a) for a in agents},
                info={a: infos[a] for a in agents},
                info_type=env.info_type,
            )
        else:
            _, info = env.reset(seed=0)
            probe = EnvProbe(
                agents=(),
                observation={"": env.observation_space},
                action={"": env.action_space},
                info={"": info},
                info_type=env.info_type,
            )
    finally:
        env.close()
    _ENV_CACHE[key] = probe
    return probe


def entry_shape(entry: object) -> object:
    """What must be the same for each agent: a space, or the keys and types of an info."""
    if isinstance(entry, dict):
        return {key: type(value) for key, value in entry.items()}
    return entry


def same_for_each_agent(entries: list[object]) -> bool:
    """Whether the entries of all agents have the same shape (`entry_shape`)."""
    return all(entry_shape(entry) == entry_shape(entries[0]) for entry in entries)


def agent_entry(
    directive: Directive, probe: EnvProbe, kind: Literal["observation", "action", "info"]
) -> tuple[object, None | str]:
    """Selects one entry of a probed env, for the agent of the ``:agent:`` option.

    A Gymnasium env has one entry. A PettingZoo env has one entry for each
    agent. Without ``:agent:``, each agent must have the same entry, and the
    first one is used; if the agents differ, the build fails and asks for
    ``:agent:``.

    Returns ``(entry, agent name or None)``.
    """
    agent = directive.options.get("agent")
    entries: dict[str, object] = getattr(probe, kind)
    if not probe.agents:
        if agent is not None:
            raise directive.error(
                f"{directive.arguments[0]} is not a PettingZoo env: remove :agent:"
            )
        return entries[""], None
    if agent is None:
        if not same_for_each_agent([entries[a] for a in probe.agents]):
            raise directive.error(
                f"{directive.arguments[0]}: the agents have different {kind} "
                f"entries; add `:agent:` with one of {', '.join(probe.agents)}"
            )
        return entries[probe.agents[0]], None
    if agent not in probe.agents:
        raise directive.error(
            f"{directive.arguments[0]} has no agent {agent!r}; "
            f"the agents are {', '.join(probe.agents)}"
        )
    return entries[agent], agent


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


def space_rows(key: str, space: object) -> list[Row]:
    """The table rows that describe a Gymnasium space."""
    from gymnasium import spaces

    name = code(key) if key else [nodes.Text("(whole space)")]
    if isinstance(space, spaces.Dict):
        rows: list[Row] = []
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
        from gymnasium import spaces

        kind = self.options.get("kind", "observation")
        config_json = self.options.get("config", "")
        try:
            probe = probe_env(self.arguments[0], config_json)
        except Exception as error:  # noqa: BLE001
            raise self.error(f"cannot build {self.arguments[0]}: {error!r}") from error
        space, agent = agent_entry(self, probe, kind)
        rows = space_rows("", space)
        headers = ["Key", "Space", "Shape", "Dtype", "Low", "High"]
        if not isinstance(space, spaces.Dict):
            # one space, not a dict of spaces: the table has no key column
            headers = headers[1:]
            rows = [row[1:] for row in rows]
        caption = nodes.paragraph(classes=["pyflyt-table-caption"])
        label = f"{kind.capitalize()} space"
        if agent is not None:
            caption += nodes.Text(f"{label} of agent ")
            caption += nodes.literal(agent, agent)
            label = f" ({len(probe.agents)} agents)"
        elif probe.agents:
            label += f" of each agent ({len(probe.agents)} agents)"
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
    """Renders the info keys of an env from its info model and a real reset.

    ``:unset:`` names the keys that the env never sets, for example
    ``env_complete``; the row of each says so. A name that is not a key of the
    info fails the build.
    """

    required_arguments = 1
    option_spec = {
        "config": directives.unchanged,
        "agent": directives.unchanged_required,
        "unset": directives.unchanged_required,
    }

    def run(self) -> list[nodes.Node]:
        """Builds the env, resets it and lists the keys of its info."""
        try:
            probe = probe_env(self.arguments[0], self.options.get("config", ""))
        except Exception as error:  # noqa: BLE001
            raise self.error(f"cannot build {self.arguments[0]}: {error!r}") from error
        info, agent = agent_entry(self, probe, "info")
        if not isinstance(info, dict):
            raise self.error(f"{self.arguments[0]}: the info is not a dict")
        info_type = probe.info_type
        docs: dict[str, tuple[str, str]] = {}
        for klass in reversed(model_lineage(info_type)):
            docs.update(parse_attributes(klass.__doc__))
        unset = set(self.options.get("unset", "").replace(",", " ").split())
        if unset - set(info):
            raise self.error(f"{self.arguments[0]}: no info key {sorted(unset - set(info))}")
        rows: list[Row] = []
        for key, value in info.items():
            description = docs.get(key, ("", ""))[1]
            if description:
                description = description[0].upper() + description[1:]
            if key in unset:
                description = f"{description} This environment never sets it.".strip()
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
        elif probe.agents:
            caption += nodes.Text(" of each agent")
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
        constants = preset_constants()
        summaries = self.descriptions(list(constants))
        rows: list[Row] = []
        for name, value in constants.items():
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
# pyflyt-flight-modes
# --------------------------------------------------------------------------- #

# the words for each kind of action value of `QUADX_SETPOINT_KINDS`: one
# value, more than one value
KIND_WORDS = {
    "rate": ("an angular rate in rad/s", "angular rates in rad/s"),
    "angle": ("an angle in rad", "angles in rad"),
    "thrust": ("a thrust command", "thrust commands"),
    "velocity": ("a velocity in m/s", "velocities in m/s"),
    "height": ("a height in m", "heights in m"),
    "position": ("a position in m", "positions in m"),
}
# a line of the flight mode list in the docstring of the QuadX controller:
# "- 0: vp, vq, vr, T          (angular velocities, thrust)"
SETPOINT_LINE_RE = re.compile(r"^- (\d+): ([\w, ]+?)\s{2,}\(")


def setpoint_names() -> dict[int, str]:
    """The names of the setpoint values of each QuadX flight mode.

    The names (``vp, vq, vr, T``) are read from the flight mode list in the
    docstring of ``PyFlyt.core.vehicles.controllers.quadx_cascade``.
    """
    module = importlib.import_module("PyFlyt.core.vehicles.controllers.quadx_cascade")
    names: dict[int, str] = {}
    for line in (module.__doc__ or "").splitlines():
        match = SETPOINT_LINE_RE.match(line.strip())
        if match:
            names[int(match[1])] = match[2].strip()
    return names


def kinds_text(kinds: tuple[str, ...]) -> str:
    """The kinds of the values of a setpoint in words, runs of a kind joined.

    ``("rate", "rate", "rate", "thrust")`` gives ``3 angular rates in rad/s,
    then a thrust command``.
    """
    runs: list[list[str]] = []
    for kind in kinds:
        if runs and runs[-1][0] == kind:
            runs[-1].append(kind)
        else:
            runs.append([kind])
    parts = [
        KIND_WORDS[run[0]][0] if len(run) == 1 else f"{len(run)} {KIND_WORDS[run[0]][1]}"
        for run in runs
    ]
    return ", then ".join(parts)


def bounds_text(values: list[float], per_rotor: bool) -> str:
    """The text of the lower or the upper bounds of one flight mode."""
    if per_rotor and len(set(values)) == 1:
        return f"{number(values[0])} for each rotor"
    return ", ".join(number(value) for value in values)


def parse_modes(argument: str) -> list[int]:
    """Parses the ``:modes:`` option: flight modes, separated by spaces or commas."""
    try:
        return [int(part) for part in re.split(r"[\s,]+", argument.strip()) if part]
    except ValueError as error:
        raise ValueError(f"write the flight modes as integers: {argument!r}") from error


class FlightModesDirective(Directive):
    """Renders the action and the bounds of each QuadX flight mode of an env.

    The argument is an env class or its Config class, for example
    ``PyFlyt.gymnasium_envs.QuadXHoverEnv``. The table reads the default
    Config of the env: its ``flight_mode`` (marked "default"), its
    ``flight_dome_size`` and ``max_setpoint_velocity``, and the rotor count of
    its vehicle. The kinds and the bounds come from
    ``PyFlyt.env_base.action_bounds`` (``QUADX_SETPOINT_KINDS`` and
    ``quadx_action_bounds``), the code that the env uses. ``:modes:`` selects
    the flight modes and their order, for example ``0 -1 7``; without it the
    table has each built-in flight mode, -1 to 7.
    """

    required_arguments = 1
    option_spec = {"modes": directives.unchanged_required}

    def run(self) -> list[nodes.Node]:
        """Builds the caption and the table."""
        action_bounds = importlib.import_module("PyFlyt.env_base.action_bounds")
        kinds_of = action_bounds.QUADX_SETPOINT_KINDS
        target = import_object(self.arguments[0])
        config_class = target if issubclass(target, BaseModel) else env_config_class(target)
        config = config_class()
        for name in ("flight_mode", "flight_dome_size", "max_setpoint_velocity"):
            if not hasattr(config, name):
                raise self.error(
                    f"{config_class.__name__} has no {name}: it is not a QuadX env"
                )
        try:
            modes = parse_modes(self.options.get("modes", "")) or sorted(kinds_of)
        except ValueError as error:
            raise self.error(str(error)) from error
        names = setpoint_names()
        rotors = len(config.vehicle.rotors.rotors)
        rows: list[Row] = []
        for mode in modes:
            if mode not in kinds_of:
                raise self.error(f"{mode} is not a built-in QuadX flight mode")
            if mode != -1 and len(names.get(mode, "").split(",")) != len(kinds_of[mode]):
                raise self.error(
                    f"flight mode {mode}: the docstring of quadx_cascade lists no "
                    f"setpoint names that match QUADX_SETPOINT_KINDS"
                )
            label = code(str(mode))
            if mode == config.flight_mode:
                label = [*label, nodes.Text(" (default)")]
            if mode == -1:
                action: Cell = [nodes.Text("The pwm of each rotor, a fraction of "), *code("max_rpm")]
            else:
                action = [*code(names[mode]), nodes.Text(f": {kinds_text(kinds_of[mode])}")]
            try:
                bounds = action_bounds.quadx_action_bounds(
                    mode,
                    config.flight_dome_size,
                    config.max_setpoint_velocity,
                    config.vehicle.mode_controllers,
                    rotors,
                )
            except ValueError:
                low = high = [
                    nodes.Text("needs a finite "),
                    *code("flight_dome_size"),
                ]
            else:
                low = code(bounds_text(list(bounds.low), mode == -1))
                high = code(bounds_text(list(bounds.high), mode == -1))
            rows.append([label, action, low, high])
        caption = nodes.paragraph(classes=["pyflyt-table-caption"])
        caption += nodes.Text("Action of each flight mode, with the default Config: ")
        caption += code(f"flight_dome_size={float_text(config.flight_dome_size)}")
        caption += nodes.Text(", ")
        caption += code(
            f"max_setpoint_velocity={float_text(config.max_setpoint_velocity)}"
        )
        caption += nodes.Text(f", {rotors} rotors. The environment does not clip an action.")
        headers = ["flight_mode", "Action", "Low", "High"]
        return [caption, make_table(headers, rows, ["pyflyt-flight-modes-table"])]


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

    When the video file does not exist, only the poster image is shown. The
    build fails when the poster does not exist.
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
        if not (clips / f"{name}.jpg").is_file():
            raise self.error(
                f"pyflyt-clip: no poster _static/clips/{name}.jpg; render the clip "
                f"with tools/docs_render_clips.py or correct the name"
            )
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


class GlossaryDirective(Directive):
    """Renders the controlled vocabulary of ``STYLE.md`` as a glossary."""

    def run(self) -> list[nodes.Node]:
        """Builds a Sphinx glossary so that ``{term}`` references resolve.

        The directive runs the Sphinx ``glossary`` directive directly. A nested
        parse of reStructuredText source does not work here: on a MyST page,
        the nested parse reads Markdown, and the directive text shows as prose.
        """
        from docs_style_check import style_table  # the one reader of STYLE.md
        from docutils.statemachine import StringList
        from sphinx.domains.std import Glossary

        style_path = DOCS_DIR / "STYLE.md"
        self.state.document.settings.env.note_dependency(str(style_path))
        # the page is for readers: it shows each definition, not the words that
        # STYLE.md tells writers to avoid
        lines: list[str] = []
        for row in style_table(style_path, "| Approved term"):
            lines.append(row[0].strip("`"))
            lines.append(f"   {row[1]}")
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


def drop_model_signature(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    signature: None | str,
    return_annotation: None | str,
) -> None | tuple[str, None]:
    """Hides the constructor signature of pydantic models.

    The signature of a model is every field with its default. For an env config
    that default is a whole vehicle preset, printed in full; the field table
    already says the same in a readable form.

    Returns:
        None | tuple[str, None]: an empty signature for a pydantic model,
            ``None`` to keep the signature of anything else.
    """
    if what == "class" and isinstance(obj, type) and issubclass(obj, BaseModel):
        return "", None
    return None


def skip_parametrized_generic(
    app: Sphinx, what: str, name: str, obj: object, skip: bool, options: object
) -> None | bool:
    """Skips the parametrized copies of generic models.

    Pydantic stores every parametrization of a generic model, for example
    ``EnvConfig[MultirotorConfig]``, in the module of the generic itself.
    Autodoc would document each of them as one more ``EnvConfig``.

    Returns:
        None | bool: ``True`` to skip a parametrized generic, ``None`` to
            leave the decision to autodoc.
    """
    if "[" in name:
        return True
    return None


def setup(app: Sphinx) -> dict[str, Any]:
    """Registers the directives and the autodoc hooks."""
    # the autodoc hooks below need the autodoc events
    app.setup_extension("sphinx.ext.autodoc")
    app.add_directive("pyflyt-config", ConfigDirective)
    app.add_directive("pyflyt-space", SpaceDirective)
    app.add_directive("pyflyt-info", InfoDirective)
    app.add_directive("pyflyt-presets", PresetsDirective)
    app.add_directive("pyflyt-flight-modes", FlightModesDirective)
    app.add_directive("pyflyt-diagram", DiagramDirective)
    app.add_directive("pyflyt-clip", ClipDirective)
    app.add_directive("pyflyt-unverified", UnverifiedDirective)
    app.add_directive("pyflyt-glossary", GlossaryDirective)
    # before napoleon (priority 500), which would turn the section into fields
    app.connect("autodoc-process-docstring", strip_model_attributes, priority=400)
    app.connect("doctree-read", shorten_config_values)
    app.connect("autodoc-process-signature", drop_model_signature)
    app.connect("autodoc-skip-member", skip_parametrized_generic)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
