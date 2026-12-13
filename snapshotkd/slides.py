"""Helpers for building the formal presentation deck with python-pptx."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

WIDTH = Inches(13.333)
HEIGHT = Inches(7.5)
NAVY = RGBColor(0x14, 0x21, 0x3D)
ACCENT = RGBColor(0xC4, 0x4E, 0x52)
GOLD = RGBColor(0xC9, 0xA2, 0x27)
GREY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF3, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BODY_FONT = "Liberation Serif"


def create_deck() -> Presentation:
    presentation = Presentation()
    presentation.slide_width = WIDTH
    presentation.slide_height = HEIGHT
    return presentation


def _blank(presentation: Presentation):
    return presentation.slides.add_slide(presentation.slide_layouts[6])


def _textbox(slide, left, top, width, height, text, size, bold=False, color=NAVY,
             align=PP_ALIGN.LEFT, italic=False):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = BODY_FONT
    return box


def _footer(slide, number: int, total: int) -> None:
    _textbox(slide, Inches(0.6), Inches(7.05), Inches(10.0), Inches(0.3),
             "Snapshot Ensembles and Knowledge Distillation on CIFAR-100", 9, color=GREY)
    _textbox(slide, Inches(11.8), Inches(7.05), Inches(1.0), Inches(0.3),
             f"{number} / {total}", 9, color=GREY, align=PP_ALIGN.RIGHT)


def title_slide(presentation: Presentation, title: str, subtitle: str, authors: list[str]) -> None:
    slide = _blank(presentation)
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = NAVY
    _textbox(slide, Inches(0.9), Inches(1.7), Inches(11.5), Inches(1.4), title, 34, bold=True, color=WHITE)
    _textbox(slide, Inches(0.9), Inches(3.1), Inches(11.5), Inches(0.9), subtitle, 20, color=GOLD)
    _textbox(slide, Inches(0.9), Inches(4.3), Inches(11.5), Inches(1.6), "\n".join(authors), 15, color=WHITE)
    _textbox(slide, Inches(0.9), Inches(6.1), Inches(11.5), Inches(0.5),
             "Introduction to Deep Learning - Final Project  |  November 2026", 13, color=WHITE)


def section_slide(presentation: Presentation, number: int, total: int, title: str, subtitle: str = "") -> None:
    slide = _blank(presentation)
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = LIGHT
    _textbox(slide, Inches(0.9), Inches(2.4), Inches(2.0), Inches(1.0), f"{number:02d}", 44, bold=True, color=ACCENT)
    _textbox(slide, Inches(2.6), Inches(2.45), Inches(9.8), Inches(1.0), title, 32, bold=True, color=NAVY)
    if subtitle:
        _textbox(slide, Inches(2.65), Inches(3.5), Inches(9.5), Inches(0.9), subtitle, 19, color=GREY)
    rule = slide.shapes.add_shape(1, Inches(2.65), Inches(4.35), Inches(9.4), Inches(0.03))
    rule.fill.solid()
    rule.fill.fore_color.rgb = ACCENT
    rule.line.fill.background()
    _footer(slide, number, total)


def content_slide(presentation: Presentation, number: int, total: int, title: str,
                  bullets: list[str], size: int = 22) -> None:
    slide = _blank(presentation)
    _textbox(slide, Inches(0.7), Inches(0.45), Inches(12.0), Inches(0.8), title, 27, bold=True, color=NAVY)
    line = slide.shapes.add_shape(1, Inches(0.7), Inches(1.25), Inches(11.9), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT
    line.line.fill.background()
    box = slide.shapes.add_textbox(Inches(0.75), Inches(1.55), Inches(11.8), Inches(5.2))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for index, item in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(16)
        paragraph.level = 0
        run = paragraph.add_run()
        run.text = f"•  {item}"
        run.font.size = Pt(size)
        run.font.color.rgb = NAVY
        run.font.name = BODY_FONT
    _footer(slide, number, total)


def image_slide(presentation: Presentation, number: int, total: int, title: str,
                image_path: str | Path, bullets: list[str] | None = None,
                image_width: float = 7.4) -> None:
    slide = _blank(presentation)
    _textbox(slide, Inches(0.7), Inches(0.45), Inches(12.0), Inches(0.8), title, 27, bold=True, color=NAVY)
    line = slide.shapes.add_shape(1, Inches(0.7), Inches(1.25), Inches(11.9), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT
    line.line.fill.background()
    from PIL import Image

    with Image.open(image_path) as handle:
        aspect = handle.height / handle.width
    height = min(5.1, image_width * aspect)
    width = height / aspect if height < image_width * aspect else image_width
    top = Inches(1.55) + Inches((5.1 - height) / 2)
    slide.shapes.add_picture(str(image_path), Inches(0.7), top, width=Inches(width), height=Inches(height))
    if bullets:
        box = slide.shapes.add_textbox(Inches(8.4), Inches(1.55), Inches(4.3), Inches(5.1))
        frame = box.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        for index, item in enumerate(bullets):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.space_after = Pt(12)
            run = paragraph.add_run()
            run.text = f"•  {item}"
            run.font.size = Pt(16)
            run.font.color.rgb = NAVY
            run.font.name = BODY_FONT
    _footer(slide, number, total)


def render_math(latex: str, path: str | Path, fontsize: int = 22, color: str = "#14213D") -> Path:
    """Render a LaTeX math expression to a transparent PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(0.01, 0.01))
    figure.text(0, 0, f"${latex}$", fontsize=fontsize, color=color)
    figure.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)
    return path


def table_slide(
    presentation: Presentation,
    number: int,
    total: int,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: int = 12,
    note: str = "",
) -> None:
    """Add a slide with a native PowerPoint table."""
    slide = _blank(presentation)
    _textbox(slide, Inches(0.7), Inches(0.45), Inches(12.0), Inches(0.8), title, 26, bold=True, color=NAVY)
    line = slide.shapes.add_shape(1, Inches(0.7), Inches(1.25), Inches(11.9), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT
    line.line.fill.background()
    left, top, width = Inches(0.9), Inches(1.55), Inches(11.5)
    height = Inches(0.42 * (len(rows) + 1))
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), left, top, width, height)
    table = shape.table
    if col_widths:
        total_width = sum(col_widths)
        for index, fraction in enumerate(col_widths):
            table.columns[index].width = int(width * fraction / total_width)
    for column, header in enumerate(headers):
        cell = table.cell(0, column)
        cell.text = header
        for paragraph in cell.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(font_size)
                run.font.bold = True
                run.font.color.rgb = WHITE
                run.font.name = BODY_FONT
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
    for row_index, row in enumerate(rows, start=1):
        for column, value in enumerate(row):
            cell = table.cell(row_index, column)
            cell.text = value
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
                    run.font.color.rgb = NAVY
                    run.font.name = BODY_FONT
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if row_index % 2 else LIGHT
    if note:
        _textbox(slide, Inches(0.9), Inches(6.5), Inches(11.5), Inches(0.4), note, 10, color=GREY, italic=True)
    _footer(slide, number, total)


def renumber_footers(presentation: Presentation) -> None:
    """Rewrite the page counter on every slide after the deck is assembled."""
    total = len(presentation.slides)
    for index, slide in enumerate(presentation.slides, start=1):
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            if shape.left is None or shape.left < Inches(11):
                continue
            text = shape.text_frame.text
            if "/" not in text:
                continue
            if shape.text_frame.paragraphs and shape.text_frame.paragraphs[0].runs:
                shape.text_frame.paragraphs[0].runs[0].text = f"{index} / {total}"
