"""Unit tests for the AST static safety checker."""

from __future__ import annotations

from pathlib import Path

from app.config import REPO_ROOT
from app.safety import check_manim_code


def test_valid_manim_scene_passes() -> None:
    code = """
from manim import *
import math
import numpy as np
from typing import List

class Scene1(Scene):
    def construct(self):
        sq = Square(side_length=2.0, color=BLUE)
        self.play(Create(sq))
        self.wait(1.0)
"""
    res = check_manim_code(code)
    assert res.ok, f"Expected safe code to pass, got: {res.errors}"
    assert "Scene1" in res.scene_classes


def test_examples_and_helpers_pass_safety() -> None:
    helpers_code = (REPO_ROOT / "prompts" / "helpers.py").read_text(encoding="utf-8")
    res_helpers = check_manim_code(helpers_code, require_scene_class=False)
    assert res_helpers.ok, f"helpers.py failed safety: {res_helpers.errors}"

    for ex_file in sorted((REPO_ROOT / "prompts" / "examples").glob("*.py")):
        res_ex = check_manim_code(ex_file.read_text(encoding="utf-8"))
        assert res_ex.ok, f"{ex_file.name} failed safety: {res_ex.errors}"


def test_banned_imports_rejected() -> None:
    for mod in ("os", "sys", "subprocess", "socket", "shutil", "pathlib", "requests"):
        code = f"""
import {mod}
from manim import *
class Scene1(Scene):
    def construct(self):
        pass
"""
        res = check_manim_code(code)
        assert not res.ok, f"Import '{mod}' should have been rejected"

    from_code = """
from os import system
from manim import *
class Scene1(Scene):
    def construct(self):
        pass
"""
    assert not check_manim_code(from_code).ok

    rel_code = """
from . import helper
from manim import *
class Scene1(Scene):
    def construct(self):
        pass
"""
    assert not check_manim_code(rel_code).ok


def test_banned_calls_and_dunder_escapes_rejected() -> None:
    dangerous_snippets = [
        'open("/etc/passwd", "r")',
        'eval("1+1")',
        'exec("import os")',
        '__import__("os")',
        'getattr(self, "__class__")',
        '().__class__.__mro__[1].__subclasses__()',
        '__builtins__["open"]("x")',
    ]
    for snippet in dangerous_snippets:
        code = f"""
from manim import *
class Scene1(Scene):
    def construct(self):
        x = {snippet}
"""
        res = check_manim_code(code)
        assert not res.ok, f"Dangerous snippet should fail: {snippet}"


def test_missing_scene_and_syntax_error_rejected() -> None:
    assert not check_manim_code("x = 1\n").ok
    assert not check_manim_code("class Scene1(Scene)\n    pass\n").ok
