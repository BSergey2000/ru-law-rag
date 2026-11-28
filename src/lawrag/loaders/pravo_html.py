"""Загрузчик законов, сохранённых с pravo.gov.ru (HTML, windows-1251).

Выдаёт Document с очищенным текстом: один абзац — одна строка, заголовки
(глава, параграф, статья) помечены префиксом ``# ``. Пометки о редакциях
(«В редакции Федерального закона от …») убираются, надстрочные номера
превращаются в десятичные: «Статья 213¹» → «Статья 213.1».
"""

import re
from html.parser import HTMLParser
from pathlib import Path

from lawrag.models import Document

HEADING_PREFIX = "# "
REPEALED = "(утратил силу)"

_NOTE_SPANS = {"mark", "markx"}  # пометки о редакциях
_SUPERSCRIPT_SPAN = "W9"
_SKIP_PARAGRAPHS = {"C", "T", "I"}  # шапка документа, подписи, служебные примечания
# Примечание о редакции, занимающее весь абзац и не обёрнутое в span.mark
_NOTE_LINE = re.compile(r"^(?:Абзац\.\s*)?\([^()]*[Фф]едеральн[^()]*\)$")


class _LawHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.lines: list[str] = []
        self._in_title = False
        self._in_content = False
        self._done = False
        self._p_class: str | None = None
        self._in_p = False
        self._buf: list[str] = []
        self._spans: list[str] = []  # стек классов открытых <span>
        self._note_buf: list[str] = []
        self._seen_heading = False

    # --- разметка ---
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "title":
            self._in_title = not self.title  # берём только первый <title>
        elif tag == "div" and a.get("id") == "text_content":
            self._in_content = True
        elif tag == "p" and self._in_content and not self._done:
            self._in_p, self._p_class, self._buf, self._spans = True, a.get("class"), [], []
        elif tag == "span" and self._in_p:
            cls = a.get("class") or ""
            if cls in _NOTE_SPANS and not self._in_note():
                self._note_buf = []
            self._spans.append(cls)
        elif tag == "br" and self._in_p:
            self._buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "span" and self._in_p and self._spans:
            cls = self._spans.pop()
            closed_note = cls in _NOTE_SPANS and not self._in_note()
            # из пометки сохраняем только факт утраты силы
            if closed_note and "тратил" in "".join(self._note_buf):
                self._buf.append(f" {REPEALED}")
        elif tag == "p" and self._in_p:
            self._in_p = False
            self._finish_paragraph()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._in_p:
            if self._in_note():
                self._note_buf.append(data)
            elif self._spans and self._spans[-1] == _SUPERSCRIPT_SPAN:
                self._buf.append("." + data.strip())
            else:
                self._buf.append(data)

    def _in_note(self) -> bool:
        return any(c in _NOTE_SPANS for c in self._spans)

    # --- абзацы ---
    def _finish_paragraph(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf).replace("\xa0", " ")).strip()
        if not text:
            return
        if self._p_class == "I" and self._seen_heading and text.startswith("Президент Росс"):
            self._done = True  # подпись: текст закона закончился
            return
        if self._p_class in _SKIP_PARAGRAPHS:
            return
        if _NOTE_LINE.match(text):
            if "тратил" not in text:
                return
            text = REPEALED
        if self._p_class == "H" and not text.startswith("("):
            self._seen_heading = True
            text = HEADING_PREFIX + text
        self.lines.append(text)


def doc_id_from_filename(path: Path) -> str:
    """127-fz.html → «127-ФЗ»."""
    return path.stem.upper().replace("FZ", "ФЗ")


def load_document(path: Path) -> Document:
    parser = _LawHTMLParser()
    parser.feed(path.read_bytes().decode("cp1251"))
    parser.close()
    return Document(
        doc_id=doc_id_from_filename(path),
        title=parser.title.strip(),
        text="\n".join(parser.lines),
        source_path=str(path),
        metadata={"source": "pravo.gov.ru"},
    )


def load_directory(raw_dir: Path) -> list[Document]:
    return [load_document(p) for p in sorted(raw_dir.glob("*.html"))]
