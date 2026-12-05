"""Render Markdown answers as Telegram HTML and split them into messages.

Telegram's HTML mode supports only b, i, u, s, a, code, pre and blockquote
(https://core.telegram.org/bots/api#html-style). Headings become bold lines, lists get bullets or
numbers, and tables are sent row by row.

Messages are split between blocks so a split never lands inside a tag. A single block longer than
the limit is sent as escaped plain text, split at line breaks.
"""

from __future__ import annotations

import html
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

_PARSER = MarkdownIt("commonmark").enable(["table", "strikethrough"])
_SCHEMES = ("http://", "https://", "mailto:", "tg://")
_INLINE_TAGS = {"strong": "b", "em": "i", "s": "s"}


def telegram_html(markdown: str) -> str:
    """Render the whole answer as Telegram HTML."""
    return "\n\n".join(rendered for rendered, _ in _blocks(markdown))


def telegram_messages(markdown: str, limit: int) -> list[str]:
    """Render the answer as Telegram HTML messages of at most ``limit`` characters."""
    messages: list[str] = []
    current = ""
    for rendered, source in _blocks(markdown):
        pieces = [rendered] if len(rendered) <= limit else [_escape(part) for part in _plain_parts(source, limit)]
        for piece in pieces:
            joined = f"{current}\n\n{piece}" if current else piece
            if len(joined) <= limit:
                current = joined
                continue
            if current:
                messages.append(current)
            current = piece
    if current:
        messages.append(current)
    return messages


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Rendered top-level blocks paired with their source text."""
    lines = markdown.splitlines()
    tokens = _PARSER.parse(markdown)
    blocks: list[tuple[str, str]] = []
    start = 0
    depth = 0
    for index, token in enumerate(tokens):
        depth += token.nesting
        if depth == 0:
            group = tokens[start:index + 1]
            first = group[0].map
            source = "\n".join(lines[first[0]:first[1]]) if first else ""
            rendered = _Renderer().render(group).strip()
            if rendered:
                blocks.append((rendered, source))
            start = index + 1
    return blocks


class _Renderer:
    def __init__(self) -> None:
        self.out: list[str] = []
        self.lists: list[dict[str, Any]] = []

    def render(self, tokens: list[Token]) -> str:
        for token in tokens:
            self._block(token)
        return "".join(self.out)

    def _trim(self) -> None:
        while self.out and self.out[-1].endswith("\n"):
            self.out[-1] = self.out[-1].rstrip("\n")
            if not self.out[-1]:
                self.out.pop()

    def _block(self, token: Token) -> None:
        kind = token.type
        if kind == "inline":
            self.out.append(_inline(token.children or []))
        elif kind == "heading_open":
            self.out.append("<b>")
        elif kind == "heading_close":
            self.out.append("</b>\n\n")
        elif kind == "paragraph_close":
            self.out.append("\n" if token.hidden else "\n\n")
        elif kind in {"bullet_list_open", "ordered_list_open"}:
            self.lists.append({"ordered": kind == "ordered_list_open", "next": int(token.attrGet("start") or 1)})
        elif kind in {"bullet_list_close", "ordered_list_close"}:
            self.lists.pop()
            self._trim()
            self.out.append("\n\n")
        elif kind == "list_item_open":
            current = self.lists[-1]
            marker = f"{current['next']}." if current["ordered"] else "•"
            current["next"] += 1
            if self.out and not self.out[-1].endswith("\n"):
                self.out.append("\n")
            self.out.append("  " * (len(self.lists) - 1) + marker + " ")
        elif kind == "list_item_close":
            self._trim()
            self.out.append("\n")
        elif kind == "blockquote_open":
            self.out.append("<blockquote>")
        elif kind == "blockquote_close":
            self._trim()
            self.out.append("</blockquote>\n\n")
        elif kind in {"fence", "code_block"}:
            language = next(iter((token.info or "").split()), "") if kind == "fence" else ""
            code = html.escape(token.content.rstrip("\n"), quote=False)
            opening = f'<code class="language-{html.escape(language)}">' if language else "<code>"
            self.out.append(f"<pre>{opening}{code}</code></pre>\n\n")
        elif kind == "hr":
            self.out.append("———\n\n")
        elif kind == "html_block":
            self.out.append(_escape(token.content.rstrip("\n")) + "\n\n")
        elif kind in {"th_close", "td_close"}:
            self.out.append(" | ")
        elif kind == "tr_close":
            if self.out and self.out[-1] == " | ":
                self.out.pop()
            self.out.append("\n")
        elif kind == "table_close":
            self.out.append("\n")


def _inline(children: list[Token]) -> str:
    out: list[str] = []
    links: list[bool] = []
    for token in children:
        kind = token.type
        if kind == "text":
            out.append(_escape(token.content))
        elif kind == "code_inline":
            out.append(f"<code>{_escape(token.content)}</code>")
        elif kind in {"softbreak", "hardbreak"}:
            out.append("\n")
        elif kind.endswith("_open") and kind[:-5] in _INLINE_TAGS:
            out.append(f"<{_INLINE_TAGS[kind[:-5]]}>")
        elif kind.endswith("_close") and kind[:-6] in _INLINE_TAGS:
            out.append(f"</{_INLINE_TAGS[kind[:-6]]}>")
        elif kind == "link_open":
            href = str(token.attrGet("href") or "")
            shown = href.lower().startswith(_SCHEMES)
            links.append(shown)
            if shown:
                out.append(f'<a href="{html.escape(href, quote=True)}">')
        elif kind == "link_close":
            if links.pop():
                out.append("</a>")
        elif kind == "image":
            source = str(token.attrGet("src") or "")
            out.append(_escape(token.content or source))
        else:  # html_inline etc. are shown as text
            out.append(_escape(token.content))
    return "".join(out)


def _escape(text: str) -> str:
    return html.escape(text, quote=False)


def _plain_parts(text: str, limit: int) -> list[str]:
    """Split ``text`` so each part fits ``limit`` after escaping, preferring line breaks."""
    parts: list[str] = []
    while text:
        if len(_escape(text)) <= limit:
            parts.append(text)
            break
        end = min(len(text), limit)
        while end > 1 and (over := len(_escape(text[:end])) - limit) > 0:
            end -= max(1, over // 5)  # "&" escapes to five characters
        cut = text.rfind("\n", 0, end)
        if cut <= 0:
            cut = end
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return parts
