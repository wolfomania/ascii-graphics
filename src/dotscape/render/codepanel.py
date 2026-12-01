"""The editor-style panel that shows the scene's own source, following execution."""

from __future__ import annotations

import io
import keyword
import tokenize
from dataclasses import dataclass

import pygame

Span = tuple[str, tuple[int, int, int]]


@dataclass(frozen=True)
class Theme:
    background: tuple[int, int, int] = (6, 13, 9)
    header: tuple[int, int, int] = (12, 26, 18)
    current: tuple[int, int, int] = (13, 27, 21)
    gutter: tuple[int, int, int] = (60, 67, 63)
    text: tuple[int, int, int] = (123, 131, 129)
    keyword: tuple[int, int, int] = (130, 114, 98)
    name_def: tuple[int, int, int] = (134, 137, 120)
    number: tuple[int, int, int] = (123, 131, 129)
    string: tuple[int, int, int] = (128, 136, 112)
    comment: tuple[int, int, int] = (77, 88, 83)
    title: tuple[int, int, int] = (212, 227, 219)
    running: tuple[int, int, int] = (223, 234, 228)


@dataclass(frozen=True)
class Metrics:
    """Panel layout in pixels."""

    header: int = 32  # height of the title bar
    top: int = 4  # gap between the title bar and the first row
    line: int = 20  # row height
    margin: int = 16  # title text inset from the left and right edges
    gutter: int = 12  # x of the line numbers
    code: int = 52  # x where the code starts
    focus: int = 6  # the running line sits on this row (0 = top)
    code_size: int = 13
    title_size: int = 12


MONO_FONTS = "dejavusansmono,menlo,consolas,notosansmono,liberationmono,couriernew,monospace"


def load_font(size: int) -> pygame.font.Font:
    path = pygame.font.match_font(MONO_FONTS)
    return pygame.font.Font(path, size) if path else pygame.font.Font(None, size + 4)


def _token_colour(tok: tokenize.TokenInfo, previous: str, theme: Theme):
    if tok.type == tokenize.COMMENT:
        return theme.comment
    if tok.type == tokenize.STRING:
        return theme.string
    if tok.type == tokenize.NUMBER:
        return theme.number
    if tok.type == tokenize.NAME and keyword.iskeyword(tok.string):
        return theme.keyword
    if tok.type == tokenize.NAME and previous in ("def", "class"):
        return theme.name_def
    return None


def highlight(lines: list[str], theme: Theme) -> list[list[Span]]:
    """Split each source line into coloured spans using Python's own tokenizer."""
    marks: dict[int, list[tuple[int, int, tuple[int, int, int]]]] = {}
    previous = ""
    source = "\n".join(lines) + "\n"
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            colour = _token_colour(tok, previous, theme)
            if colour:  # a docstring may cover several rows: mark each one
                for row in range(tok.start[0], min(tok.end[0], len(lines)) + 1):
                    start = tok.start[1] if row == tok.start[0] else 0
                    end = tok.end[1] if row == tok.end[0] else len(lines[row - 1])
                    marks.setdefault(row, []).append((start, end, colour))
            if tok.type == tokenize.NAME:
                previous = tok.string
    except (tokenize.TokenError, IndentationError):
        pass  # whatever did not tokenize stays plain text

    result: list[list[Span]] = []
    for row, line in enumerate(lines, start=1):
        spans: list[Span] = []
        col = 0
        for start, end, colour in sorted(marks.get(row, [])):
            if start < col:
                continue
            if start > col:
                spans.append((line[col:start], theme.text))
            spans.append((line[start:end], colour))
            col = end
        if col < len(line):
            spans.append((line[col:], theme.text))
        result.append(spans)
    return result


class CodePanel:
    """Renders a scrolling, highlighted view of a source file onto a surface."""

    def __init__(
        self,
        filename: str,
        lines: list[str],
        size: tuple[int, int],
        theme: Theme | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self.filename = filename
        self.lines = [ln.replace("\t", "    ") for ln in lines]
        self.width, self.height = size
        self.theme = theme or Theme()
        self.m = metrics or Metrics()
        self.font = load_font(self.m.code_size)
        self.small = load_font(self.m.title_size)
        self.line_h = self.m.line
        self.body = self.m.header + self.m.top
        self.visible = max(1, (self.height - self.body) // self.line_h)
        self._rows = [self._render_row(spans) for spans in highlight(self.lines, self.theme)]
        self.scroll = 0.0

    def _render_row(self, spans: list[Span]) -> pygame.Surface:
        surf = pygame.Surface((max(1, self.width - self.m.code), self.line_h), pygame.SRCALPHA)
        x = 0
        y = (self.line_h - self.font.get_height()) // 2
        for text, colour in spans:
            if text:
                glyphs = self.font.render(text, True, colour)
                surf.blit(glyphs, (x, y))
                x += glyphs.get_width()
        return surf

    def target(self, line: int) -> float:
        """Scroll position that puts ``line`` on the focus row of the panel."""
        return max(0.0, min(line - 1 - self.m.focus, len(self.lines) - self.visible))

    def _header(self, surf: pygame.Surface, fps: float, blink: bool) -> None:
        th, m = self.theme, self.m
        pygame.draw.rect(surf, th.header, (0, 0, self.width, m.header))
        y = (m.header - self.small.get_height()) // 2
        surf.blit(self.small.render(self.filename, True, th.title), (m.margin, y))
        status = ("● " if blink else "") + f"running · {fps:.0f} fps"
        glyphs = self.small.render(status, True, th.running)
        surf.blit(glyphs, (self.width - m.margin - glyphs.get_width(), y))

    def draw(self, current: int | None, fps: float, blink: bool = True) -> pygame.Surface:
        th, m = self.theme, self.m
        surf = pygame.Surface((self.width, self.height))
        surf.fill(th.background)
        digits = max(3, len(str(len(self.lines))))
        first = int(self.scroll)
        offset = (self.scroll - first) * self.line_h
        number_y = (self.line_h - self.font.get_height()) // 2
        for k in range(self.visible + 2):
            idx = first + k
            if idx >= len(self.lines):
                break
            y = self.body + k * self.line_h - offset
            if y >= self.height:
                break
            if current == idx + 1:
                pygame.draw.rect(surf, th.current, (0, y, self.width, self.line_h))
            num = self.font.render(f"{idx + 1:>{digits}d}", True, th.gutter)
            surf.blit(num, (m.gutter, y + number_y))
            surf.blit(self._rows[idx], (m.code, y))
        # the title bar goes on last so scrolled rows never cover it
        self._header(surf, fps, blink)
        return surf
