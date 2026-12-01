"""Record which source lines of a scene actually run while a frame is drawn.

Uses ``sys.monitoring`` (PEP 669) under its own tool id, with line events
switched on only for the scene file's functions. It runs alongside debuggers,
profilers and coverage tools instead of replacing their tracer.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any, TypeVar

T = TypeVar("T")

_mon = sys.monitoring
_PREFERRED_TOOLS = (4, 3, 5)  # 0-2 are reserved by convention for debugger/coverage/profiler
_tool: int | None = None


def _tool_id() -> int:
    """Claim a free monitoring tool id once per process."""
    global _tool
    if _tool is None:
        for tid in _PREFERRED_TOOLS:
            if _mon.get_tool(tid) is None:
                _mon.use_tool_id(tid, "dotscape")
                _tool = tid
                break
        else:
            raise RuntimeError("no free sys.monitoring tool id for the line tracer")
    return _tool


def _nested(code: CodeType) -> Iterator[CodeType]:
    yield code
    for const in code.co_consts:
        if isinstance(const, CodeType):
            yield from _nested(const)


def code_objects(paths: set[str]) -> set[CodeType]:
    """Every function body defined in the already-imported module(s) at ``paths``."""
    found: set[CodeType] = set()
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file or (file not in paths and str(Path(file).resolve()) not in paths):
            continue
        stack = list(vars(module).values())
        while stack:
            obj = stack.pop()
            if isinstance(obj, FunctionType) and obj.__code__.co_filename in paths:
                found.update(_nested(obj.__code__))
            elif isinstance(obj, type) and obj.__module__ == module.__name__:
                stack.extend(vars(obj).values())
            elif isinstance(obj, (staticmethod, classmethod)):
                stack.append(obj.__func__)
            elif isinstance(obj, property) and obj.fget is not None:
                stack.append(obj.fget)
    return found


class LineTracer:
    """Collects the executed line numbers of one source file, in order.

    Loops would flood the record, so each line is kept at most ``max_repeats``
    times per call and consecutive repeats collapse into one entry.
    """

    def __init__(self, path: Path | str, max_repeats: int = 2) -> None:
        self.paths = {str(path), str(Path(path).resolve())}
        self.max_repeats = max_repeats
        self.tape: list[int] = []
        self._counts: dict[int, int] = {}
        self._codes: set[CodeType] | None = None  # found on first run, once imported

    def _on_line(self, code: CodeType, line: int) -> Any:
        seen = self._counts.get(line, 0)
        if seen < self.max_repeats and (not self.tape or self.tape[-1] != line):
            self.tape.append(line)
            self._counts[line] = seen + 1
        return None

    def run(self, fn: Callable[..., T], *args: Any) -> T:
        """Call ``fn(*args)`` with line monitoring on and return its result."""
        self.tape = []
        self._counts = {}
        tool = _tool_id()
        # only the scene's own functions report lines; numpy and helpers cost nothing
        if self._codes is None:
            self._codes = code_objects(self.paths)
        codes = self._codes
        _mon.register_callback(tool, _mon.events.LINE, self._on_line)
        for code in codes:
            _mon.set_local_events(tool, code, _mon.events.LINE)
        try:
            return fn(*args)
        finally:
            for code in codes:
                _mon.set_local_events(tool, code, _mon.events.NO_EVENTS)
            _mon.register_callback(tool, _mon.events.LINE, None)
