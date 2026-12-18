"""Inert JSON operations with allocation, alias and cycle limits.

This module never resolves attributes on model values. Methods are a fixed set
of operations on exact JSON types; Python objects cannot cross this boundary.
"""
from __future__ import annotations

import json
import math


class ProgramRejected(ValueError):
    """A program exceeded its language or execution contract."""

    def __init__(self, message, *, node=None, code="program_contract", hint=None):
        super().__init__(message)
        self.line = getattr(node, "lineno", None)
        self.column = getattr(node, "col_offset", None)
        self.code, self.hint = code, hint


JSON_METHODS = {"get", "keys", "values", "items", "update", "append", "extend", "replace", "split", "join",
                "strip", "lstrip", "rstrip", "find", "startswith", "endswith"}


def json_size(value, limits, *, max_bytes=None, replacement=None):
    """Count serialized bytes without expanding shared subtrees; reject cycles.

    Aliases count on every occurrence in serialized JSON. A tentative collection
    replacement is checked before mutation, including aliases in the environment.
    """
    ceiling = limits.max_value_bytes if max_bytes is None else max_bytes
    cache, active = {}, set()

    def visit(item, depth):
        if depth > limits.max_depth:
            raise ProgramRejected("JSON nesting exceeds depth limit")
        key = id(item)
        if replacement and key == replacement[0]:
            item = replacement[1]
        if key in active:
            raise ProgramRejected("Cyclic JSON collections are forbidden")
        if key in cache:
            size, height = cache[key]
            if depth + height > limits.max_depth:
                raise ProgramRejected("JSON nesting exceeds depth limit")
            return size, height
        kind, height = type(item), 0
        if item is None or kind is bool:
            size = len(json.dumps(item))
        elif kind is int:
            if item.bit_length() > limits.max_integer_bits:
                raise ProgramRejected("Integer exceeds bit limit")
            size = len(str(item))
        elif kind is float:
            if not math.isfinite(item):
                raise ProgramRejected("Nonfinite JSON numbers are forbidden")
            size = len(json.dumps(item))
        elif kind is str:
            if len(item) > ceiling:
                raise ProgramRejected("Program value exceeds byte limit")
            size = len(json.dumps(item, ensure_ascii=True))
        elif kind in (list, dict):
            if len(item) > limits.max_items:
                raise ProgramRejected("Program collection exceeds item limit")
            active.add(key)
            size = 2
            children = item if kind is list else item.values()
            if kind is dict:
                if any(type(k) is not str for k in item):
                    raise ProgramRejected("JSON object keys must be strings")
                for k in item:
                    size += visit(k, depth + 1)[0] + 2
            for index, child in enumerate(children):
                child_size, child_height = visit(child, depth + 1)
                size += child_size + (2 if index else 0)
                height = max(height, 1 + child_height)
                if size > ceiling:
                    raise ProgramRejected("Program value exceeds byte limit")
            active.remove(key)
        else:
            raise ProgramRejected(f"Only JSON values are allowed, received {kind.__name__}")
        if size > ceiling:
            raise ProgramRejected("Program value exceeds byte limit")
        cache[key] = (size, height)
        return size, height

    return visit(value, 0)[0]


def replace_collection(receiver, proposed, executor):
    """Validate the entire alias graph before changing one exact JSON collection."""
    replacement = (id(receiver), proposed)
    json_size(receiver, executor.limits, replacement=replacement)
    executor.check_environment(replacement=replacement)
    if type(receiver) is list:
        receiver[:] = proposed
    else:
        receiver.clear()
        receiver.update(proposed)


def json_setitem(receiver, key, value, executor):
    """Bounded dict-key/list-index writes; no Python object or slice mutation."""
    if type(receiver) is dict:
        if type(key) is not str:
            raise ProgramRejected("JSON object assignment requires a string key")
        proposed = {**receiver, key: value}
    elif type(receiver) is list:
        if type(key) is not int or not -len(receiver) <= key < len(receiver):
            raise ProgramRejected("List assignment requires an existing integer index")
        proposed = list(receiver)
        proposed[key] = value
    else:
        raise ProgramRejected("Subscript assignment requires a JSON dictionary or list")
    replace_collection(receiver, proposed, executor)


def json_method(name, receiver, args, executor):
    """Fixed JSON/string API; no getattr, descriptors, imports or arbitrary calls."""
    kind, limits = type(receiver), executor.limits

    def arity(low, high=None):
        if not low <= len(args) <= (low if high is None else high):
            raise ProgramRejected(f"{name} has an invalid number of positional arguments")

    def strings():
        if any(type(arg) is not str for arg in args):
            raise ProgramRejected(f"{name} expects string arguments")

    if kind is dict and name in {"get", "keys", "values", "items"}:
        if name == "get":
            arity(1, 2)
            if type(args[0]) is not str:
                raise ProgramRejected("get expects a string key")
            return receiver.get(*args)
        arity(0)
        return {"keys": lambda: list(receiver), "values": lambda: list(receiver.values()),
                "items": lambda: [[k, v] for k, v in receiver.items()]}[name]()
    if kind is dict and name == "update":
        arity(1)
        if type(args[0]) is not dict:
            raise ProgramRejected("update expects a JSON dictionary")
        replace_collection(receiver, {**receiver, **args[0]}, executor)
        return None
    if kind is list and name in {"append", "extend"}:
        arity(1)
        if name == "extend" and type(args[0]) is not list:
            raise ProgramRejected("extend expects a JSON list")
        added = [args[0]] if name == "append" else args[0]
        proposed = receiver + added
        # Replacing receiver also substitutes all references to it in proposed:
        # self append and indirect cycles fail before modifying any shared value.
        replace_collection(receiver, proposed, executor)
        return None
    if kind is str:
        if name == "replace":
            arity(2, 3)
            if any(type(arg) is not str for arg in args[:2]) or (len(args) == 3 and type(args[2]) is not int):
                raise ProgramRejected("replace expects old, new strings and optional integer count")
            old, new = args[:2]
            occurrences = receiver.count(old)
            if len(args) == 3 and args[2] >= 0:
                occurrences = min(occurrences, args[2])
            # Bound encoded JSON size *before* allocating the expanded string.
            encoded = lambda value: len(json.dumps(value, ensure_ascii=True)) - 2
            if encoded(receiver) + occurrences * (encoded(new) - encoded(old)) + 2 > limits.max_value_bytes:
                raise ProgramRejected("replace result exceeds byte limit")
            return receiver.replace(*args)
        if name == "split":
            arity(0, 2)
            sep = args[0] if args else None
            count = args[1] if len(args) == 2 else -1
            if sep is not None and type(sep) is not str or type(count) is not int:
                raise ProgramRejected("split expects a string/None separator and optional integer maxsplit")
            bounded_count = limits.max_items if count < 0 else min(count, limits.max_items)
            return executor.bounded(receiver.split(sep, bounded_count))
        if name == "join":
            arity(1)
            if type(args[0]) is not list or any(type(v) is not str for v in args[0]):
                raise ProgramRejected("join expects a JSON list of strings")
            size = sum(len(json.dumps(v, ensure_ascii=True)) - 2 for v in args[0])
            size += max(0, len(args[0]) - 1) * (len(json.dumps(receiver, ensure_ascii=True)) - 2) + 2
            if size > limits.max_value_bytes:
                raise ProgramRejected("join result exceeds byte limit")
            return receiver.join(args[0])
        if name in {"strip", "lstrip", "rstrip"}:
            arity(0, 1)
            strings()
            return {"strip": str.strip, "lstrip": str.lstrip, "rstrip": str.rstrip}[name](receiver, *args)
        if name in {"find", "startswith", "endswith"}:
            arity(1)
            strings()
            return {"find": str.find, "startswith": str.startswith, "endswith": str.endswith}[name](receiver, args[0])
    raise ProgramRejected(f"{name} is not supported for JSON {kind.__name__}")
