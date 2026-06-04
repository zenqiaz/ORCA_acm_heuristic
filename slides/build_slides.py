"""Build a PowerPoint deck from the weekly-progress Markdown.

Self-contained Marp-flavored-Markdown -> .pptx converter (no Node/Marp needed).
Handles the constructs used in weekly_progress_2026-06-03.md:

  - YAML frontmatter (skipped)
  - `---` slide breaks
  - `#` / `##` / `###` headings (level-1-only slide => section divider)
  - `- ` bullets with 2-space-indent sub-bullets
  - `> ` blockquote callouts
  - fenced ```code``` blocks
  - `| ... |` tables
  - `![w:NNN](path)` images (Marp width directive honored)
  - inline **bold**, *italic*, `code`
  - `<!-- ... -->` comments  => speaker notes

Layout is approximate (heights estimated); the result is a fully editable
native deck meant to be fine-tuned in PowerPoint.

Usage:
    python build_slides.py [input.md] [output.pptx]
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

MARGIN_L = Inches(0.7)
CONTENT_W = Inches(11.9)
CONTENT_TOP = Inches(1.45)
CONTENT_BOTTOM = Inches(7.1)

INK = RGBColor(0x20, 0x24, 0x2B)        # body text
TITLE_INK = RGBColor(0x1F, 0x3A, 0x5F)  # headings (deep blue)
ACCENT = RGBColor(0x2E, 0x6F, 0xB0)     # accents / rules
MUTED = RGBColor(0x5A, 0x63, 0x70)      # captions / italics
CODE_BG = RGBColor(0xF2, 0xF3, 0xF5)
CODE_INK = RGBColor(0x1B, 0x4A, 0x2E)
QUOTE_BG = RGBColor(0xEC, 0xF2, 0xF9)

BODY_FONT = "Calibri"
MONO_FONT = "Consolas"

INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`|\*.+?\*)")
IMG_RE = re.compile(r"!\[(?P<alt>.*?)\]\((?P<path>.*?)\)")


# ---------------------------------------------------------------------------
# Markdown parsing
# ---------------------------------------------------------------------------

@dataclass
class Block:
    kind: str          # heading | bullets | para | quote | code | table | image | note
    data: object       # shape depends on kind
    level: int = 0


def split_frontmatter_and_slides(text: str) -> list[list[str]]:
    """Drop a leading YAML frontmatter block, then split on `---` slide breaks."""
    lines = text.splitlines()
    i = 0
    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            i += 1
        i += 1  # consume closing ---

    slides: list[list[str]] = [[]]
    for line in lines[i:]:
        if line.strip() == "---":
            slides.append([])
        else:
            slides[-1].append(line)
    return [s for s in slides if any(ln.strip() for ln in s)]


def parse_blocks(slide_lines: list[str]) -> list[Block]:
    """Group a slide's raw lines into typed blocks."""
    blocks: list[Block] = []
    i, n = 0, len(slide_lines)

    while i < n:
        raw = slide_lines[i]
        stripped = raw.strip()

        if not stripped:
            i += 1
            continue

        # HTML comment -> speaker note
        if stripped.startswith("<!--"):
            buf = []
            while i < n and "-->" not in slide_lines[i]:
                buf.append(slide_lines[i])
                i += 1
            if i < n:
                buf.append(slide_lines[i])
                i += 1
            note = " ".join(buf).replace("<!--", "").replace("-->", "").strip()
            blocks.append(Block("note", note))
            continue

        # Fenced code
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < n and not slide_lines[i].strip().startswith("```"):
                buf.append(slide_lines[i])
                i += 1
            i += 1  # closing fence
            blocks.append(Block("code", buf))
            continue

        # Heading
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            blocks.append(Block("heading", stripped[level:].strip(), level))
            i += 1
            continue

        # Image
        m = IMG_RE.match(stripped)
        if m:
            blocks.append(Block("image", (m.group("alt"), m.group("path"))))
            i += 1
            continue

        # Table
        if stripped.startswith("|"):
            buf = []
            while i < n and slide_lines[i].strip().startswith("|"):
                buf.append(slide_lines[i].strip())
                i += 1
            blocks.append(Block("table", _parse_table(buf)))
            continue

        # Blockquote (consecutive > lines)
        if stripped.startswith(">"):
            buf = []
            while i < n and slide_lines[i].strip().startswith(">"):
                buf.append(slide_lines[i].strip()[1:].strip())
                i += 1
            blocks.append(Block("quote", " ".join(buf)))
            continue

        # Bullet list (consecutive `- ` lines, indent => sub-level)
        if stripped.startswith("- "):
            items: list[tuple[int, str]] = []
            while i < n and slide_lines[i].strip().startswith("- "):
                indent = len(slide_lines[i]) - len(slide_lines[i].lstrip(" "))
                level = indent // 2
                items.append((level, slide_lines[i].strip()[2:]))
                i += 1
            blocks.append(Block("bullets", items))
            continue

        # Plain paragraph (gather until blank / structural line)
        buf = [stripped]
        i += 1
        while i < n:
            nxt = slide_lines[i].strip()
            if (not nxt or nxt.startswith(("#", "-", ">", "|", "`", "<!--"))
                    or IMG_RE.match(nxt)):
                break
            buf.append(nxt)
            i += 1
        blocks.append(Block("para", " ".join(buf)))

    return blocks


def _parse_table(rows: list[str]) -> list[list[str]]:
    cells = []
    for r in rows:
        parts = [c.strip() for c in r.strip().strip("|").split("|")]
        cells.append(parts)
    # drop the |---|---| separator row
    if len(cells) >= 2 and all(set(c) <= set("-: ") for c in cells[1]):
        cells = [cells[0]] + cells[2:]
    return cells


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def add_runs(paragraph, text: str, size: Pt, color=INK, bold=False):
    """Render inline **bold** / *italic* / `code` into one paragraph."""
    for part in INLINE.split(text):
        if not part:
            continue
        run = paragraph.add_run()
        if part.startswith("**") and part.endswith("**"):
            run.text, run.font.bold = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            run.text = part[1:-1]
            run.font.name = MONO_FONT
            run.font.color.rgb = CODE_INK
        elif part.startswith("*") and part.endswith("*"):
            run.text, run.font.italic = part[1:-1], True
            run.font.color.rgb = MUTED
        else:
            run.text = part
        if not run.font.bold:
            run.font.bold = bold
        run.font.size = size
        run.font.name = run.font.name or BODY_FONT
        if run.font.color and run.font.color.type is None:
            run.font.color.rgb = color


def est_lines(text: str, chars_per_line: int) -> int:
    return max(1, math.ceil(len(text) / chars_per_line))


def add_title(slide, text: str):
    box = slide.shapes.add_textbox(MARGIN_L, Inches(0.45), CONTENT_W, Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    add_runs(p, text, Pt(30), color=TITLE_INK, bold=True)
    # accent rule under the title
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, MARGIN_L, Inches(1.28), Inches(2.4), Pt(3))
    rule.fill.solid()
    rule.fill.fore_color.rgb = ACCENT
    rule.line.fill.background()
    rule.shadow.inherit = False


# ---------------------------------------------------------------------------
# Slide builders
# ---------------------------------------------------------------------------

def build_divider(slide, blocks: list[Block], subtitle_blocks: list[Block]):
    """Title slide / section divider: centered level-1 heading + any paragraphs."""
    heading = next(b.data for b in blocks if b.kind == "heading")
    box = slide.shapes.add_textbox(Inches(1.0), Inches(2.6), Inches(11.3), Inches(1.4))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, heading, Pt(40), color=TITLE_INK, bold=True)

    y = 4.0
    for b in subtitle_blocks:
        if b.kind != "para":
            continue
        sub = slide.shapes.add_textbox(Inches(1.0), Inches(y), Inches(11.3), Inches(0.7))
        stf = sub.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.alignment = PP_ALIGN.CENTER
        add_runs(sp, b.data, Pt(20), color=MUTED)
        y += 0.7

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(5.47), Inches(3.95), Inches(2.4), Pt(3))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    bar.shadow.inherit = False


def render_bullets(slide, items, top: float) -> float:
    height = 0.46 * sum(est_lines(t, 95 - lvl * 8) for lvl, t in items) + 0.1
    box = slide.shapes.add_textbox(MARGIN_L, Inches(top), CONTENT_W, Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for idx, (lvl, text) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.level = lvl
        p.space_after = Pt(4)
        bullet = "•  " if lvl == 0 else "–  "
        lead = p.add_run()
        lead.text = "    " * lvl + bullet
        lead.font.size = Pt(20 - lvl * 2)
        lead.font.color.rgb = ACCENT if lvl == 0 else MUTED
        lead.font.name = BODY_FONT
        add_runs(p, text, Pt(20 - lvl * 2), color=INK)
    return top + height + 0.12


def render_para(slide, text: str, top: float) -> float:
    height = 0.34 * est_lines(text, 105) + 0.12
    box = slide.shapes.add_textbox(MARGIN_L, Inches(top), CONTENT_W, Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    add_runs(tf.paragraphs[0], text, Pt(19), color=INK)
    return top + height + 0.1


def render_quote(slide, text: str, top: float) -> float:
    lines = est_lines(text, 96)
    height = 0.34 * lines + 0.35
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, MARGIN_L, Inches(top), CONTENT_W, Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = QUOTE_BG
    box.line.color.rgb = ACCENT
    box.line.width = Pt(1)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.25)
    tf.margin_right = Inches(0.25)
    p = tf.paragraphs[0]
    add_runs(p, text, Pt(19), color=TITLE_INK)
    for r in p.runs:
        r.font.italic = True
    return top + height + 0.15


def render_code(slide, lines: list[str], top: float) -> float:
    height = 0.3 * len(lines) + 0.3
    box = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, MARGIN_L, Inches(top), CONTENT_W, Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = CODE_BG
    box.line.color.rgb = RGBColor(0xD5, 0xD8, 0xDC)
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = False
    tf.margin_left = Inches(0.2)
    tf.margin_top = Inches(0.1)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        run = p.add_run()
        run.text = line if line else " "
        run.font.name = MONO_FONT
        run.font.size = Pt(14)
        run.font.color.rgb = CODE_INK
    return top + height + 0.15


def render_table(slide, rows: list[list[str]], top: float) -> float:
    n_rows, n_cols = len(rows), max(len(r) for r in rows)
    height = 0.45 * n_rows
    gfx = slide.shapes.add_table(
        n_rows, n_cols, MARGIN_L, Inches(top), CONTENT_W, Inches(height))
    table = gfx.table
    for r, row in enumerate(rows):
        for c in range(n_cols):
            cell = table.cell(r, c)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            tf = cell.text_frame
            tf.word_wrap = True
            add_runs(tf.paragraphs[0], row[c] if c < len(row) else "",
                     Pt(15), color=INK, bold=(r == 0))
            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = TITLE_INK
                for run in tf.paragraphs[0].runs:
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    return top + height + 0.2


def render_image(slide, alt: str, path: str, base_dir: Path, top: float) -> float:
    img_path = (base_dir / path).resolve()
    if not img_path.exists():
        return render_para(slide, f"[missing image: {path}]", top)

    width = None
    m = re.search(r"w:(\d+)", alt)
    if m:
        width = Emu(int(int(m.group(1)) / 96 * 914400))  # px @96dpi -> EMU

    left = MARGIN_L  # placeholder; recompute after we know width
    if width is not None:
        pic = slide.shapes.add_picture(str(img_path), left, Inches(top), width=width)
    else:
        pic = slide.shapes.add_picture(str(img_path), left, Inches(top),
                                       width=Inches(5.5))
    # center horizontally
    pic.left = int((SLIDE_W - pic.width) / 2)
    return top + pic.height / 914400 + 0.2


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def is_divider(blocks: list[Block]) -> bool:
    headings = [b for b in blocks if b.kind == "heading"]
    return (len(headings) == 1 and headings[0].level == 1
            and not any(b.kind in ("bullets", "table", "code", "image") for b in blocks))


def build_slide(prs: Presentation, slide_lines: list[str], base_dir: Path):
    blocks = parse_blocks(slide_lines)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    notes = [b.data for b in blocks if b.kind == "note"]
    blocks = [b for b in blocks if b.kind != "note"]

    if is_divider(blocks):
        subs = [b for b in blocks if b.kind == "para"]
        build_divider(slide, blocks, subs)
    else:
        title = next((b.data for b in blocks if b.kind == "heading"), "")
        if title:
            add_title(slide, title)
        y = CONTENT_TOP / 914400  # inches as float
        for b in blocks:
            if b.kind == "heading":
                continue
            if y > CONTENT_BOTTOM / 914400:
                break  # overflow guard; tune in PPT
            if b.kind == "bullets":
                y = render_bullets(slide, b.data, y)
            elif b.kind == "para":
                y = render_para(slide, b.data, y)
            elif b.kind == "quote":
                y = render_quote(slide, b.data, y)
            elif b.kind == "code":
                y = render_code(slide, b.data, y)
            elif b.kind == "table":
                y = render_table(slide, b.data, y)
            elif b.kind == "image":
                y = render_image(slide, b.data[0], b.data[1], base_dir, y)

    if notes:
        slide.notes_slide.notes_text_frame.text = "\n".join(notes)


def main():
    here = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "weekly_progress_2026-06-03.md"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pptx")

    text = src.read_text(encoding="utf-8")
    slides = split_frontmatter_and_slides(text)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    for slide_lines in slides:
        build_slide(prs, slide_lines, src.parent)

    prs.save(str(out))
    print(f"Wrote {out}  ({len(slides)} slides)")


if __name__ == "__main__":
    main()
