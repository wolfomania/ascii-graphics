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
    background: tuple[int, int, int] = (12, 16, 14)
    header: tuple[int, int, int] = (20, 26, 23)
    current: tuple[int, int, int] = (30, 46, 38)
    gutter: tuple[int, int, int] = (70, 84, 78)
    text: tuple[int, int, int] = (196, 206, 200)
    keyword: tuple[int, int, int] = (198, 146, 234)
    name_def: tuple[int, int, int] = (130, 190, 255)
    number: tuple[int, int, int] = (247, 166, 90)
    string: tuple[int, int, int] = (166, 218, 140)
    comment: tuple[int, int, int] = (104, 122, 112)
    running: tuple[int, int, int] = (120, 230, 150)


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
        self, filename: str, lines: list[str], size: tuple[int, int], theme: Theme | None = None
    ) -> None:
        self.filename = filename
        self.lines = [ln.replace("\t", "    ") for ln in lines]
        self.width, self.height = size
        self.theme = theme or Theme()
        self.font = load_font(13)
        self.small = load_font(12)
        self.line_h = self.font.get_linesize() + 3
        self.header_h = self.line_h + 8
        self.visible = (self.height - self.header_h) // self.line_h
        self._rows = [self._render_row(spans) for spans in highlight(self.lines, self.theme)]
        self.scroll = 0.0

    def _render_row(self, spans: list[Span]) -> pygame.Surface:
        surf = pygame.Surface((self.width, self.line_h), pygame.SRCALPHA)
        x = 0
        for text, colour in spans:
            if text:
                glyphs = self.font.render(text, True, colour)
                surf.blit(glyphs, (x, 1))
                x += glyphs.get_width()
        return surf

    def target(self, line: int) -> float:
        """Scroll position that puts ``line`` a third of the way down the panel."""
        return max(0.0, min(line - self.visible / 3, len(self.lines) - self.visible))

    def draw(self, current: int | None, fps: float) -> pygame.Surface:
        th = self.theme
        surf = pygame.Surface((self.width, self.height))
        surf.fill(th.background)
        pygame.draw.rect(surf, th.header, (0, 0, self.width, self.header_h))
        surf.blit(self.small.render(self.filename, True, th.text), (10, 6))
        status = self.small.render(f"● running · {fps:.0f} fps", True, th.running)
        surf.blit(status, (self.width - status.get_width() - 10, 6))

        gutter_w = self.small.size("0000")[0] + 18
        first = int(self.scroll)
        offset = (self.scroll - first) * self.line_h
        for k in range(self.visible + 2):
            idx = first + k
            if idx >= len(self.lines):
                break
            y = self.header_h + k * self.line_h - offset
            if y >= self.height:
                break
            if current == idx + 1:
                pygame.draw.rect(surf, th.current, (0, y, self.width, self.line_h))
            num = self.small.render(f"{idx + 1:4d}", True, th.gutter)
            surf.blit(num, (6, y + 2))
            surf.blit(self._rows[idx], (gutter_w, y))
        # redraw the header last so scrolled rows never cover it
        pygame.draw.rect(surf, th.header, (0, 0, self.width, self.header_h))
        surf.blit(self.small.render(self.filename, True, th.text), (10, 6))
        surf.blit(status, (self.width - status.get_width() - 10, 6))
        return surf
