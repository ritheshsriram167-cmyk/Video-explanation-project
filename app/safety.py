"""AST static security checker and subprocess resource-limit helpers."""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Callable

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "manim",
        "numpy",
        "math",
        "random",
        "itertools",
        "colorsys",
        "typing",
    }
)

BANNED_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "requests",
        "urllib",
        "http",
        "ftplib",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "marshal",
        "tempfile",
        "glob",
        "io",
        "multiprocessing",
        "threading",
        "pty",
        "fcntl",
        "signal",
        "webbrowser",
    }
)

BANNED_CALLS: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "__import__",
        "compile",
        "breakpoint",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "exit",
        "quit",
    }
)

BANNED_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__globals__",
        "__code__",
        "__closure__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__import__",
        "__dict__",
        "__class__",
        "system",
        "popen",
        "spawn",
        "fork",
    }
)


@dataclass
class SafetyResult:
    """Result of static AST safety inspection."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    scene_classes: list[str] = field(default_factory=list)


class _SafetyVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.scene_classes: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top in BANNED_IMPORTS or top not in ALLOWED_IMPORTS:
                self.errors.append(
                    f"Line {node.lineno}: Disallowed import '{alias.name}'. Allowed: {sorted(ALLOWED_IMPORTS)}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level and node.level > 0:
            self.errors.append(f"Line {node.lineno}: Relative imports are disallowed.")
            return
        module_name = node.module or ""
        top = module_name.split(".")[0]
        if top in BANNED_IMPORTS or top not in ALLOWED_IMPORTS:
            self.errors.append(
                f"Line {node.lineno}: Disallowed from-import '{module_name}'. Allowed: {sorted(ALLOWED_IMPORTS)}"
            )
        for alias in node.names:
            if alias.name in BANNED_IMPORTS or alias.name in BANNED_CALLS:
                self.errors.append(f"Line {node.lineno}: Disallowed imported symbol '{alias.name}'.")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALLS:
                self.errors.append(f"Line {node.lineno}: Disallowed call '{node.func.id}()'.")
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr in BANNED_CALLS or node.func.attr in BANNED_ATTRS:
                self.errors.append(f"Line {node.lineno}: Disallowed attribute call '.{node.func.attr}()'.")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in BANNED_ATTRS:
            self.errors.append(f"Line {node.lineno}: Disallowed dunder/dangerous attribute '.{node.attr}'.")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in {"__builtins__", "__loader__", "__spec__"}:
            self.errors.append(f"Line {node.lineno}: Disallowed builtin identifier '{node.id}'.")
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        base_names = []
        for b in node.bases:
            if isinstance(b, ast.Name):
                base_names.append(b.id)
            elif isinstance(b, ast.Attribute):
                base_names.append(b.attr)
        if any(name in {"Scene", "MovingCameraScene", "ThreeDScene", "ZoomedScene"} for name in base_names):
            self.scene_classes.append(node.name)
        self.generic_visit(node)


def check_manim_code(code: str, require_scene_class: bool = True) -> SafetyResult:
    """Parse generated Manim Python source with ast and enforce the sandbox allow-list."""
    if not code or not code.strip():
        return SafetyResult(ok=False, errors=["Generated code is empty."])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return SafetyResult(ok=False, errors=[f"SyntaxError at line {exc.lineno}: {exc.msg}"])

    visitor = _SafetyVisitor()
    visitor.visit(tree)

    if require_scene_class and not visitor.scene_classes:
        visitor.errors.append("No Manim Scene subclass (e.g., class Scene1(Scene):) found.")

    return SafetyResult(
        ok=len(visitor.errors) == 0,
        errors=visitor.errors,
        scene_classes=visitor.scene_classes,
    )


def make_preexec_limits(memory_limit_mb: int = 4096, cpu_seconds: int = 180) -> Callable[[], None] | None:
    """Create a POSIX preexec_fn applying CPU and virtual/data memory rlimits."""
    if os.name != "posix":
        return None

    def _apply() -> None:
        import resource

        cpu_soft, cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)
        new_cpu_soft = cpu_seconds if cpu_hard == resource.RLIM_INFINITY else min(cpu_seconds, cpu_hard)
        resource.setrlimit(resource.RLIMIT_CPU, (new_cpu_soft, cpu_hard))

        mem_bytes = int(memory_limit_mb) * 1024 * 1024
        try:
            _, as_hard = resource.getrlimit(resource.RLIMIT_AS)
            new_as = mem_bytes if as_hard == resource.RLIM_INFINITY else min(mem_bytes, as_hard)
            resource.setrlimit(resource.RLIMIT_AS, (new_as, as_hard))
        except (ValueError, OSError):
            pass

    return _apply
