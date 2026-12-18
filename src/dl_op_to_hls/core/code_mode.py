"""Bounded Python-subset tool programs; never exec/eval model-supplied code.

Programs can compose registered tools and JSON values, but cannot access Python
objects, imports, files, processes, credentials or the network directly. Tool
implementations retain their own schema, permission and postcondition checks.
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import operator
from pathlib import Path
import threading
import time
import uuid

from .process_control import check_cancelled
from .json_schema import validate_json_schema
from .code_mode_values import ProgramRejected, JSON_METHODS, json_size, json_method, json_setitem


LANGUAGE_VERSION = 7


class _LoopBreak(Exception):
    pass


class _LoopContinue(Exception):
    pass


class _LoopScope(ast.NodeVisitor):
    """Validate loop exits before effects; loop else belongs to the outer scope."""
    depth = 0

    def visit_For(self, node):
        self.depth += 1
        for statement in node.body:
            self.visit(statement)
        self.depth -= 1
        for statement in node.orelse:
            self.visit(statement)

    visit_While = visit_For

    def visit_Break(self, node):
        if not self.depth:
            raise ProgramRejected('Loop exit outside a loop body', node=node)

    visit_Continue = visit_Break


class _JsonToolSyntax(ast.NodeTransformer):
    """Lower familiar JSON/tool notation to the existing inert interpreter API.

    No Python attribute lookup takes place. A dotted tool name must be a literal
    member of this task's tool allowlist. JSON methods lower to a type-checked,
    fixed dispatch table. Remaining attributes are rejected by the validator.
    """
    def __init__(self, allowed_tools):
        self.allowed_tools = frozenset(allowed_tools)

    @staticmethod
    def dotted_name(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        parts.append(node.id)
        if any(part.startswith("_") for part in parts):
            return None
        return ".".join(reversed(parts))

    def visit_Call(self, node):
        # Namespaced tool calls are static SDK syntax, not object methods.
        name = self.dotted_name(node.func)
        if isinstance(node.func, ast.Attribute) and name in self.allowed_tools:
            if node.args or any(k.arg is None for k in node.keywords):
                raise ProgramRejected("Namespaced tools accept explicit keyword arguments only; use call(name, dict) for dynamic arguments", node=node)
            keys = [k.arg for k in node.keywords]
            if len(keys) != len(set(keys)):
                raise ProgramRejected("Duplicate tool keyword argument")
            lowered = ast.Call(func=ast.Name(id="call", ctx=ast.Load()),
                args=[ast.Constant(value=name), ast.Dict(keys=[ast.Constant(value=k) for k in keys],
                      values=[self.visit(k.value) for k in node.keywords])], keywords=[])
            return ast.copy_location(lowered, node)
        if isinstance(node.func, ast.Attribute) and node.func.attr in JSON_METHODS:
            if node.keywords:
                raise ProgramRejected("JSON methods accept positional arguments only", node=node)
            lowered = ast.Call(func=ast.Name(id="json_method", ctx=ast.Load()),
                args=[ast.Constant(node.func.attr), self.visit(node.func.value), *[self.visit(a) for a in node.args]], keywords=[])
            return ast.copy_location(lowered, node)
        return self.generic_visit(node)


@dataclass(frozen=True)
class CodeModeLimits:
    max_calls: int | None = 24
    max_parallel: int = 4
    max_steps: int = 8000
    max_items: int = 2048
    max_value_bytes: int = 262144
    max_output_bytes: int = 16384
    max_source_bytes: int = 32768
    max_environment_bytes: int = 1048576
    max_depth: int = 32
    max_integer_bits: int = 4096
    deadline_seconds: float = 1800


class ToolGateway:
    """One authority and accounting boundary shared by direct and program calls."""

    def __init__(self, registry, context, allowed_tools, limits=None, *, program_id=None, replay_records=None, on_result=None):
        self.registry, self.context = registry, context
        self.allowed = frozenset(allowed_tools) | frozenset(registry.get(n).alias_of or n for n in allowed_tools)
        self.limits = limits or CodeModeLimits()
        self.calls = 0
        self.results = []
        self.lock = threading.Lock()
        self.semaphore = threading.BoundedSemaphore(self.limits.max_parallel)
        self.program_id = program_id or uuid.uuid4().hex
        self.replay_records = {r["call_id"]: r for r in replay_records or []}
        self.on_result = on_result

    def emit_event(self, event, **payload):
        if self.context.get("hooks"):
            self.context["hooks"].emit(event, {"run_id": self.context.get("run_id"),
                "todo_id": self.context.get("todo_id"), "program_id": self.program_id, **payload})

    def authorize(self, name):
        if not isinstance(name, str) or name not in self.allowed:
            raise ProgramRejected(f"Tool is outside this task's capabilities: {name}")
        spec = self.registry.get(name)
        if spec.alias_of and spec.alias_of not in self.allowed:
            raise ProgramRejected("Alias cannot bypass the canonical tool allowlist")
        if name.startswith("runtime.code"):
            raise ProgramRejected("Recursive Code Mode is forbidden")
        return spec

    def call(self, name, arguments):
        return self._invoke(name, arguments, self._reserve(1))

    def _reserve(self, count):
        with self.lock:
            if self.limits.max_calls is not None and self.calls + count > self.limits.max_calls:
                raise ProgramRejected("Program tool-call budget exhausted")
            start = self.calls + 1
            self.calls += count
            return start

    def _invoke(self, name, arguments, ordinal):
        self.authorize(name)
        if not isinstance(arguments, dict):
            raise ProgramRejected("Tool arguments must be a JSON object")
        check_cancelled(self.context.get("cancellation_token"))
        call_id = f"{self.program_id}:{ordinal}"
        arguments_hash = hashlib.sha256(json.dumps(arguments, sort_keys=True).encode()).hexdigest()
        replay = self.replay_records.get(call_id)
        if replay:
            if replay["tool"] != name or replay.get("arguments_hash") != arguments_hash:
                raise ProgramRejected("Interrupted program replay diverged from its recorded call sequence")
            with self.lock:
                self.results.append(replay)
            self.emit_event("ProgramToolReplayed", call_id=call_id, tool=name)
            return json.loads(json.dumps(replay["result"]))
        with self.semaphore:
            self.emit_event("ProgramToolStarted", call_id=call_id, tool=name)
            scoped = {**self.context, "allowed_tools": sorted(self.allowed),
                      "program_id": self.program_id, "parent_call_id": call_id}
            result = self.registry.call(name, arguments, scoped)
            if result.get("status") == "interrupted":
                raise InterruptedError((result.get("error") or {}).get("message", "Tool execution interrupted"))
            # Values crossing the interpreter boundary must be inert JSON.
            raw = json.dumps(result, ensure_ascii=False, allow_nan=False)
            if len(raw.encode()) > self.limits.max_value_bytes:
                directory = Path(self.context["run_dir"]) / "tool_results"
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"{hashlib.sha256(raw.encode()).hexdigest()}.json"
                path.write_text(raw, encoding="utf-8")
                from .observation_store import ObservationStore, OBSERVATION_POLICY, READER_TOOL, receipt_facts
                facts = receipt_facts([{'tool':name, 'call_id':call_id, 'result':result}])[0]
                facts.pop('tool'); facts.pop('call_id')
                facts.pop('retrieved', None)
                facts.pop('working_value', None)
                result = {**facts, "artifact_ref": str(path),
                          "bytes": len(raw.encode()), "externalized": True}
                if READER_TOOL in self.allowed and len(raw.encode('utf-8')) <= OBSERVATION_POLICY['max_source_bytes']:
                    reference = ObservationStore(self.context).seal(json.loads(raw))
                    result['observation_ref'] = {'reference':reference, 'pointer':'', 'reader':READER_TOOL}
                else:
                    result['reference_readable'] = False
            else:
                result = json.loads(raw)
            with self.lock:
                record = {"call_id": call_id, "tool": name, "arguments_hash": arguments_hash,
                          "arguments": json.loads(json.dumps(arguments)), "result": result}
                self.results.append(record)
                if self.on_result:
                    self.on_result(record)
            self.emit_event("ProgramToolFinished", call_id=call_id, tool=name, status=result.get("status"))
            # Programs may transform JSON observations, never the retained tool
            # receipt. Match the existing replay path's detached return values.
            return json.loads(json.dumps(result, allow_nan=False))

    def parallel(self, requests):
        if not isinstance(requests, list) or (self.limits.max_calls is not None and len(requests) > self.limits.max_calls):
            raise ProgramRejected("parallel expects a bounded list of requests")
        # Validate the entire batch before invoking any tool.
        for request in requests:
            if not isinstance(request, dict) or set(request) != {"tool", "arguments"}:
                raise ProgramRejected("A parallel request needs tool and arguments")
            spec = self.authorize(request["tool"])
            if not spec.parallel_safe:
                raise ProgramRejected(f"Tool is not declared parallel-safe: {spec.name}")
            validate_json_schema(request["arguments"], spec.schema_for(self.context))
        # Allocate stable positions before scheduling threads. Completion and
        # worker-start order may differ on replay, but request identity cannot.
        first = self._reserve(len(requests))
        with ThreadPoolExecutor(max_workers=self.limits.max_parallel) as pool:
            futures = [pool.submit(self._invoke, req["tool"], req["arguments"], first+i) for i,req in enumerate(requests)]
            return [future.result() for future in futures]


class CodeModeExecutor:
    """Interpret bounded assignments, for/if, JSON expressions and gateway calls."""
    _nodes = (ast.Module, ast.Assign, ast.Expr, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.If, ast.Name, ast.Load,
              ast.Store, ast.Constant, ast.List, ast.Dict, ast.Subscript, ast.Call,
              ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Add, ast.Sub,
              ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Not, ast.USub, ast.UAdd,
              ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
              ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.IfExp, ast.Slice)
    _functions = {"call", "parallel", "emit", "get", "str", "len", "range", "append", "min", "max", "sum", "json_method"}

    def __init__(self, gateway):
        self.gateway = gateway
        self.limits = gateway.limits
        self.variables = {}
        self.output = []
        self.steps = 0
        self.active_node = None
        self.execution_started = False
        self.statement_node = None
        self.deadline = time.monotonic() + self.limits.deadline_seconds

    def tick(self):
        self.steps += 1
        check_cancelled(self.gateway.context.get("cancellation_token"))
        if self.steps > self.limits.max_steps or time.monotonic() > self.deadline:
            raise ProgramRejected("Program instruction/deadline budget exhausted")

    def bounded(self, value):
        json_size(value, self.limits)
        return value

    def check_environment(self, variables=None, *, replacement=None):
        json_size([self.variables if variables is None else variables, self.output], self.limits,
                  max_bytes=self.limits.max_environment_bytes, replacement=replacement)

    def assign(self, name, value):
        proposed = {**self.variables, name: self.bounded(value)}
        self.check_environment(proposed)
        self.variables = proposed

    def diagnostic(self, exc, source):
        node = self.active_node or self.statement_node
        line = getattr(exc, 'line', None) or getattr(exc, 'lineno', None) or getattr(node, 'lineno', None)
        column = getattr(exc, 'column', None)
        if column is None:
            offset = getattr(exc, 'offset', None)
            column = offset - 1 if offset is not None else getattr(node, 'col_offset', None)
        lines = source.splitlines() if isinstance(source, str) else []
        return {'code': getattr(exc, 'code', type(exc).__name__), 'message': str(exc)[:1000],
                'phase': 'execution' if self.execution_started else 'preflight', 'line': line,
                'column_zero_based': column, 'source_line': lines[line - 1][:600] if line and line <= len(lines) else None,
                'hint': getattr(exc, 'hint', None), 'language_version': LANGUAGE_VERSION}

    def compile(self, source):
        """Validate the whole source before any effect; expose deterministic diagnostics."""
        if not isinstance(source, str) or len(source.encode()) > self.limits.max_source_bytes:
            raise ProgramRejected("Program source exceeds limit")
        tree = ast.parse(source)
        if len(list(ast.walk(tree))) > 3000:
            raise ProgramRejected("Program syntax exceeds limit")
        # Only SDK namespaces actually used as dotted calls are reserved. A
        # catalog entry such as answer.submit must not ban a local `answer`
        # value in programs using call("answer.submit", ...).
        namespaces = {_JsonToolSyntax.dotted_name(n.func).split('.')[0]
                      for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                      and _JsonToolSyntax.dotted_name(n.func) in self.gateway.allowed}
        tree = ast.fix_missing_locations(_JsonToolSyntax(self.gateway.allowed).visit(tree))
        _LoopScope().visit(tree)
        for node in ast.walk(tree):
            if not isinstance(node, self._nodes):
                raise ProgramRejected(f"Unsupported syntax: {type(node).__name__}", node=node, code="unsupported_syntax",
                    hint="Use bounded for/while/if and JSON operations; no comprehensions, unpacking, imports or arbitrary attributes.")
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in self._functions or node.keywords):
                raise ProgramRejected("Only documented positional gateway/helper calls are permitted", node=node, code="unsupported_call",
                    hint="Use call(tool_name, args) or an exact registered SDK name; JSON methods are type checked.")
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                raise ProgramRejected("Private names are forbidden", node=node)
            if isinstance(node, ast.Dict) and any(key is None for key in node.keys):
                raise ProgramRejected("Dictionary unpacking is forbidden", node=node)
            if isinstance(node, (ast.Assign, ast.For)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    root = target
                    while isinstance(root, ast.Subscript):
                        if isinstance(root.slice, ast.Slice):
                            raise ProgramRejected("Slice assignment is not supported", node=target)
                        root = root.value
                    local_name = isinstance(root, ast.Name) and root.id not in self._functions | namespaces
                    if isinstance(target, ast.Name):
                        valid = local_name and root.id not in {"inputs", "bindings"}
                    else:
                        valid = local_name and isinstance(node, ast.Assign) and len(targets) == 1
                    if not valid:
                        raise ProgramRejected("Assign a local name or one name-rooted JSON subscript; for targets must be names", node=target)
        return tree

    def run(self, source, inputs=None, bindings=None):
        tree = self.compile(source)
        self.execution_started = True
        self.assign("inputs", json.loads(json.dumps(inputs or {})))
        if bindings:
            self.assign("bindings", json.loads(json.dumps(bindings)))
        digest = hashlib.sha256(source.encode()).hexdigest()
        self.gateway.emit_event("CodeProgramStarted", source_sha256=digest)
        try:
            self.statements(tree.body)
        except Exception as exc:
            self.gateway.emit_event("CodeProgramFailed", error_type=type(exc).__name__, message=str(exc)[:1000], calls=self.gateway.calls)
            raise
        self.gateway.emit_event("CodeProgramFinished", calls=self.gateway.calls, steps=self.steps)
        return {"status": "success", "output": self.output, "tool_calls": self.gateway.calls,
                "program_id": self.gateway.program_id, "source_sha256": digest}

    def statements(self, statements):
        for node in statements:
            self.statement_node = node
            self.tick()
            if isinstance(node, ast.Assign):
                value = self.expression(node.value)
                self.statement_node = node
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.assign(target.id, value)
                    else:
                        self.active_node = target
                        json_setitem(self.expression(target.value), self.expression(target.slice), value, self)
                        self.active_node = None
            elif isinstance(node, ast.Expr):
                self.expression(node.value)
            elif isinstance(node, ast.If):
                self.statements(node.body if self.expression(node.test) else node.orelse)
            elif isinstance(node, ast.For):
                values = self.expression(node.iter)
                if not isinstance(values, (list, dict)) or len(values) > self.limits.max_items:
                    raise ProgramRejected("for requires a bounded JSON collection")
                for value in list(values):
                    self.tick()
                    self.assign(node.target.id, value)
                    try:
                        self.statements(node.body)
                    except _LoopBreak:
                        break
                    except _LoopContinue:
                        continue
                else:
                    self.statements(node.orelse)
            elif isinstance(node, ast.While):
                while self.expression(node.test):
                    self.tick()  # Includes empty bodies/continue; same step/deadline/cancel limits.
                    try:
                        self.statements(node.body)
                    except _LoopBreak:
                        break
                    except _LoopContinue:
                        continue
                else:
                    self.statements(node.orelse)
            elif isinstance(node, ast.Break):
                raise _LoopBreak()
            elif isinstance(node, ast.Continue):
                raise _LoopContinue()
            elif isinstance(node, ast.Pass):
                continue
            else:
                raise ProgramRejected("Unsupported statement")

    def expression(self, node):
        # Keep the smallest failing expression for actionable diagnostics.
        try:
            return self._expression(node)
        except (ValueError, KeyError, TypeError, SyntaxError, IndexError, ArithmeticError, RecursionError):
            if self.active_node is None:
                self.active_node = node
            raise

    def _expression(self, node):
        self.tick()
        if isinstance(node, ast.Constant):
            return self.bounded(node.value)
        if isinstance(node, ast.Name):
            if node.id not in self.variables:
                raise ProgramRejected(f"Unknown variable: {node.id}")
            return self.variables[node.id]
        if isinstance(node, ast.List):
            return self.bounded([self.expression(n) for n in node.elts])
        if isinstance(node, ast.Dict):
            return self.bounded({self.expression(k): self.expression(v) for k, v in zip(node.keys, node.values)})
        if isinstance(node, ast.Subscript):
            value = self.expression(node.value)
            if isinstance(node.slice, ast.Slice):
                if type(value) not in (list, str):
                    raise ProgramRejected("Slicing requires a JSON list or string")
                indexes = [self.expression(n) if n is not None else None
                           for n in (node.slice.lower, node.slice.upper, node.slice.step)]
                if any(n is not None and type(n) is not int for n in indexes):
                    raise ProgramRejected("Slice indexes must be integers")
                return self.bounded(value[slice(*indexes)])
            return self.bounded(value[self.expression(node.slice)])
        if isinstance(node, ast.IfExp):
            return self.expression(node.body if self.expression(node.test) else node.orelse)
        if isinstance(node, ast.UnaryOp):
            op = {ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos}[type(node.op)]
            return self.bounded(op(self.expression(node.operand)))
        if isinstance(node, ast.BoolOp):
            value = self.expression(node.values[0])
            for operand in node.values[1:]:
                if (isinstance(node.op, ast.And) and not value) or (isinstance(node.op, ast.Or) and value):
                    break
                value = self.expression(operand)
            return value
        if isinstance(node, ast.Compare):
            left = self.expression(node.left)
            ops = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
                   ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a,b: a in b, ast.NotIn: lambda a,b: a not in b}
            for op, right_node in zip(node.ops, node.comparators):
                right = self.expression(right_node)
                if isinstance(op, (ast.Is, ast.IsNot)):
                    if not (left is None or right is None or type(left) is bool or type(right) is bool):
                        raise ProgramRejected('Use == for JSON values; is is limited to null/boolean identity')
                    compared = (left is right) if isinstance(op, ast.Is) else (left is not right)
                else:
                    compared = ops[type(op)](left, right)
                if not compared:
                    return False
                left = right
            return True
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left), self.expression(node.right)
            if isinstance(node.op, ast.Mult) and (not isinstance(left, (int, float)) or not isinstance(right, (int, float))):
                raise ProgramRejected("Sequence multiplication is forbidden")
            if isinstance(node.op, ast.Mod) and (not isinstance(left, (int, float)) or not isinstance(right, (int, float))):
                raise ProgramRejected("String formatting is forbidden")
            ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                   ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
            return self.bounded(ops[type(node.op)](left, right))
        if isinstance(node, ast.Call):
            args = [self.expression(arg) for arg in node.args]
            name = node.func.id
            if name == "call":
                return self.bounded(self.gateway.call(*args))
            if name == "parallel":
                return self.bounded(self.gateway.parallel(*args))
            if name == "json_method":
                if len(args) < 2 or type(args[0]) is not str or args[0] not in JSON_METHODS:
                    raise ProgramRejected("Unknown JSON method")
                return self.bounded(json_method(args[0], args[1], args[2:], self))
            if name == "emit":
                if len(args) != 1:
                    raise ProgramRejected("emit expects one JSON value")
                if json_size(self.output + args, self.limits, max_bytes=self.limits.max_environment_bytes) > self.limits.max_output_bytes:
                    raise ProgramRejected("Program output exceeds byte limit; emit a projection or reference")
                # emit is a snapshot, unaffected by later collection mutation.
                self.output.extend(json.loads(json.dumps(args)))
                self.check_environment()
                return None
            if name == "get":
                if not 2 <= len(args) <= 3 or type(args[0]) is not dict:
                    raise ProgramRejected("get expects a JSON object, a key and optional default")
                return self.bounded(args[0].get(*args[1:]))
            if name == "str":
                if len(args) != 1:
                    raise ProgramRejected("str expects one JSON value")
                return self.bounded(str(args[0]))
            if name == "append":
                if len(args) != 2 or not isinstance(args[0], list):
                    raise ProgramRejected("append expects a list and an item")
                # Return a new list so programs cannot create cyclic containers.
                return self.bounded(args[0] + [args[1]])
            if name == "range":
                sequence = range(*args)
                if len(sequence) > self.limits.max_items:
                    raise ProgramRejected("range exceeds limit")
                return list(sequence)
            return self.bounded({"len": len, "min": min, "max": max, "sum": sum}[name](*args))
        raise ProgramRejected(f"Unsupported expression: {type(node).__name__}")
