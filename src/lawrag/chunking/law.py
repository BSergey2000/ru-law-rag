"""Нарезка закона по структуре: чанк = статья или её часть.

На входе Document от загрузчика законов: один абзац — одна строка, заголовки
помечены ``# ``. В метаданных чанка — закон, глава, параграф, номер и название статьи.
"""

import re
from dataclasses import dataclass, field

from lawrag.loaders.pravo_html import HEADING_PREFIX
from lawrag.models import Chunk, Document

_NUM = r"(\d+(?:[.\-]\d+)*)"  # 9, 213.1, 61.6-1
_ARTICLE = re.compile(rf"^Статья\s+{_NUM}\.?\s*(.*)$")
_CHAPTER = re.compile(r"^Глава\s+([IVXLCDM\d]+(?:\.\d+)*)\.?\s*(.*)$", re.IGNORECASE)
_PARAGRAPH = re.compile(rf"^§\s*{_NUM}\.?\s*(.*)$")


@dataclass
class _Article:
    number: str
    title: str
    chapter: str
    chapter_title: str
    paragraph: str
    paragraph_title: str
    body: list[str] = field(default_factory=list)


def _parse_articles(text: str) -> list[_Article]:
    articles: list[_Article] = []
    chapter = chapter_title = paragraph = paragraph_title = ""
    current: _Article | None = None
    for line in text.splitlines():
        if line.startswith(HEADING_PREFIX):
            heading = line[len(HEADING_PREFIX) :]
            if m := _CHAPTER.match(heading):
                chapter, chapter_title = m.group(1), m.group(2).strip()
                paragraph = paragraph_title = ""
                current = None
                continue
            if m := _PARAGRAPH.match(heading):
                paragraph, paragraph_title = m.group(1), m.group(2).strip()
                current = None
                continue
            if m := _ARTICLE.match(heading):
                current = _Article(
                    m.group(1),
                    m.group(2).strip(),
                    chapter,
                    chapter_title,
                    paragraph,
                    paragraph_title,
                )
                articles.append(current)
                continue
            line = heading  # нераспознанный заголовок — обычный текст
        if current is not None:
            current.body.append(line)
    return articles


_LIST_ITEM = re.compile(r"^(?:\d+(?:\.\d+)*\)|[а-яё]\))\s")  # «1) …», «3.1) …», «а) …»


def _size(paragraphs: list[str]) -> int:
    return sum(len(p) + 1 for p in paragraphs)


def _blocks(paragraphs: list[str], max_chars: int) -> list[list[str]]:
    """Неделимые блоки: абзац вместе со своим перечнем («…обязан уведомить: 1) …; 2) …»).

    Если блок сам длиннее лимита, перечень делится, а вводная фраза повторяется
    в начале каждого продолжения — пункт перечня без неё теряет смысл.
    """
    units: list[list[str]] = []
    for p in paragraphs:
        if units and _LIST_ITEM.match(p):
            units[-1].append(p)
        else:
            units.append([p])
    blocks: list[list[str]] = []
    for unit in units:
        if _size(unit) <= max_chars:
            blocks.append(unit)
            continue
        intro = [unit[0]] if unit[0].rstrip().endswith(":") else []
        buf: list[str] = []
        for p in unit:
            if len(buf) > len(intro) and _size(buf) + len(p) + 1 > max_chars:
                blocks.append(buf)
                buf = list(intro)
            buf.append(p)
        blocks.append(buf)
    return blocks


def _pack(paragraphs: list[str], max_chars: int) -> list[str]:
    """Собирает блоки в части не длиннее max_chars. Абзац не разрывается."""
    parts: list[str] = []
    buf: list[str] = []
    for block in _blocks(paragraphs, max_chars):
        if buf and _size(buf) + _size(block) > max_chars:
            parts.append("\n".join(buf))
            buf = []
        buf.extend(block)
    if buf:
        parts.append("\n".join(buf))
    return parts


def chunk_document(doc: Document, max_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for art in _parse_articles(doc.text):
        body = [p for p in art.body if p.strip()]
        if not body or all("утратил" in p and len(p) < 40 for p in body):
            continue  # статья без действующего текста
        parts = _pack(body, max_chars)
        header = f"{doc.doc_id} «{doc.title}»\nСтатья {art.number}. {art.title}".rstrip()
        for i, part in enumerate(parts, start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:{art.number}:{i}",
                    doc_id=doc.doc_id,
                    section_id=art.number,
                    citation=f"{doc.doc_id}, ст. {art.number}",
                    text=f"{header}\n{part}",
                    metadata={
                        "law": doc.doc_id,
                        "law_title": doc.title,
                        "chapter": art.chapter,
                        "chapter_title": art.chapter_title,
                        "paragraph": art.paragraph,
                        "paragraph_title": art.paragraph_title,
                        "article": art.number,
                        "article_title": art.title,
                        "part": i,
                        "parts_total": len(parts),
                    },
                )
            )
    return chunks
