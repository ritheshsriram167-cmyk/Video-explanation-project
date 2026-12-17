"""Tested Manim CE helper functions obeying the strict import allow-list."""

from typing import Dict
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    UP,
    Mobject,
    RoundedRectangle,
    Text,
    VGroup,
)

PALETTES: Dict[str, Dict[str, str]] = {
    "Midnight": {
        "bg": "#0B0F1A",
        "text": "#F8FAFC",
        "primary": "#3B82F6",
        "highlight": "#FACC15",
        "result": "#10B981",
        "warning": "#EF4444",
        "muted": "#94A3B8",
    },
    "Chalkboard": {
        "bg": "#112218",
        "text": "#F1F5F9",
        "primary": "#38BDF8",
        "highlight": "#FDE047",
        "result": "#4ADE80",
        "warning": "#FB7185",
        "muted": "#94A3B8",
    },
    "Light": {
        "bg": "#F8FAFC",
        "text": "#0F172A",
        "primary": "#2563EB",
        "highlight": "#D97706",
        "result": "#059669",
        "warning": "#DC2626",
        "muted": "#475569",
    },
}


def get_palette(style: str) -> Dict[str, str]:
    return PALETTES.get(style, PALETTES["Midnight"])


def make_title(label: str, color: str = "#F8FAFC", font_size: int = 48) -> Text:
    title = Text(label, font_size=max(36, font_size), color=color)
    if title.width > 12.2:
        title.scale_to_fit_width(12.2)
    return title.to_edge(UP, buff=0.6)


def make_takeaway(label: str, color: str = "#FACC15", font_size: int = 32) -> Text:
    note = Text(label, font_size=max(26, font_size), color=color)
    if note.width > 12.2:
        note.scale_to_fit_width(12.2)
    return note.to_edge(DOWN, buff=0.6)


def make_card(
    label: str,
    border_color: str = "#3B82F6",
    text_color: str = "#F8FAFC",
    width: float = 3.6,
    height: float = 1.5,
    font_size: int = 32,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.2,
        width=width,
        height=height,
        color=border_color,
        stroke_width=4,
        fill_color=border_color,
        fill_opacity=0.14,
    )
    txt = Text(label, font_size=max(24, font_size), color=text_color)
    if txt.width > width - 0.4:
        txt.scale_to_fit_width(width - 0.4)
    txt.move_to(box.get_center())
    return VGroup(box, txt)


def fit_to_safe_frame(mob: Mobject, max_width: float = 12.4, max_height: float = 5.4) -> Mobject:
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    if mob.height > max_height:
        mob.scale_to_fit_height(max_height)
    if mob.get_center()[0] == 0 and mob.get_center()[1] == 0:
        return mob
    return mob


def safe_arrange_vertical(items: VGroup, buff: float = 0.45) -> VGroup:
    items.arrange(DOWN, buff=buff, aligned_edge=LEFT)
    fit_to_safe_frame(items)
    items.move_to(ORIGIN)
    return items
