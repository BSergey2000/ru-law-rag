from pathlib import Path

import pytest

from lawrag.chunking.law import chunk_document
from lawrag.loaders.pravo_html import load_document
from lawrag.models import Document

LAW_TEXT = """\
ФЕДЕРАЛЬНЫЙ ЗАКОН
# Глава 1. Общие положения
# Статья 1. Сфера действия
1. Первая часть статьи.
2. Вторая часть статьи.
# Статья 2. Утратившая
(утратил силу)
# Глава 2. Особенности
# § 1. Общие правила
# Статья 2.1. Длинная статья
1. Срок составляет 30 дней.
2. Сумма не менее 500 000 рублей.
3. Иные условия."""


def _doc(text: str = LAW_TEXT) -> Document:
    return Document(doc_id="1-ФЗ", title="О примере", text=text, source_path="x")


def test_article_becomes_one_chunk_with_metadata():
    first = chunk_document(_doc(), max_chars=2000)[0]
    assert first.chunk_id == "1-ФЗ:1:1"
    assert (first.doc_id, first.section_id, first.citation) == ("1-ФЗ", "1", "1-ФЗ, ст. 1")
    assert first.metadata["chapter"] == "1"
    assert first.metadata["chapter_title"] == "Общие положения"
    assert first.metadata["article_title"] == "Сфера действия"
    assert "Первая часть" in first.text and "Вторая часть" in first.text
    assert "ФЕДЕРАЛЬНЫЙ ЗАКОН" not in first.text  # преамбула в чанки не попадает


def test_repealed_article_is_skipped():
    assert {c.section_id for c in chunk_document(_doc(), max_chars=2000)} == {"1", "2.1"}


def test_long_article_is_split_by_paragraphs():
    parts = [c for c in chunk_document(_doc(), max_chars=40) if c.section_id == "2.1"]
    assert [c.chunk_id for c in parts] == ["1-ФЗ:2.1:1", "1-ФЗ:2.1:2", "1-ФЗ:2.1:3"]
    assert all(c.metadata["parts_total"] == 3 for c in parts)
    assert all("Статья 2.1. Длинная статья" in c.text for c in parts)  # заголовок в каждой части
    assert parts[0].metadata["chapter"] == "2" and parts[0].metadata["paragraph"] == "1"
    assert "30 дней" in parts[0].text and "500 000 рублей" in parts[1].text


def test_chunk_ids_are_unique():
    ids = [c.chunk_id for c in chunk_document(_doc(), max_chars=40)]
    assert len(ids) == len(set(ids))


HTML = """<html><head><title>О примере</title></head><body><div id="text_content">
<p class="T">ФЕДЕРАЛЬНЫЙ ЗАКОН</p>
<p class="H">Глава I<span class="W9">1</span>. Общие положения</p>
<p class="H">Статья 4<span class="W9">1</span>.&nbsp;Особенности</p>
<p>1.&nbsp;Текст части.<span class="mark">&nbsp;(В редакции Федерального закона
<span class="cmd"></span><a href="#">от&nbsp;25.07.2011&nbsp;№&nbsp;261-ФЗ</a>)</span></p>
<p>2. <span class="mark">(Пункт утратил силу - Федеральный закон
<a href="#">от 1.1.2020</a>)</span></p>
<p class="P">(Дополнение статьей - Федеральный закон от 01.04.2020 № 98-ФЗ)</p>
<p class="I">Президент Российской Федерации В.Путин</p>
<p>Москва, Кремль</p>
</div></body></html>"""


def test_loader_cleans_notes_and_superscripts(tmp_path: Path):
    path = tmp_path / "4-fz.html"
    path.write_bytes(HTML.encode("cp1251"))
    doc = load_document(path)
    assert (doc.doc_id, doc.title) == ("4-ФЗ", "О примере")
    assert doc.text.splitlines() == [
        "# Глава I.1. Общие положения",
        "# Статья 4.1. Особенности",
        "1. Текст части.",
        "2. (утратил силу)",
    ]
    (chunk,) = chunk_document(doc, max_chars=2000)
    assert chunk.section_id == "4.1" and chunk.metadata["chapter"] == "I.1"


def test_list_stays_with_its_intro():
    text = (
        "# Статья 21. Обязанности\n"
        "1. Первая часть, достаточно длинная, чтобы занять место.\n"
        "3.1. Оператор обязан уведомить уполномоченный орган:\n"
        "1) в течение двадцати четырех часов о произошедшем инциденте;\n"
        "2) в течение семидесяти двух часов о результатах расследования."
    )
    chunks = chunk_document(_doc(text), max_chars=200)
    with_intro = next(c for c in chunks if "обязан уведомить" in c.text)
    assert "двадцати четырех часов" in with_intro.text
    assert "семидесяти двух часов" in with_intro.text


def test_oversized_list_repeats_intro_in_each_part():
    text = "# Статья 3. Понятия\nИспользуются понятия:\n" + "\n".join(
        f"{i}) понятие номер {i} и его довольно длинное определение;" for i in range(1, 9)
    )
    chunks = chunk_document(_doc(text), max_chars=200)
    assert len(chunks) > 1
    assert all("Используются понятия:" in c.text for c in chunks)
    assert sum(c.text.count(") понятие номер") for c in chunks) == 8  # ничего не потеряно


def test_article_number_with_dash():
    doc = _doc("# Статья 61.6. Первая\nТекст.\n# Статья 61.6-1. Вторая\nТекст.")
    assert [c.section_id for c in chunk_document(doc, 2000)] == ["61.6", "61.6-1"]


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.mark.skipif(not any(RAW.glob("*.html")), reason="нет файлов в data/raw")
def test_real_corpus_chunk_ids_are_unique():
    for path in RAW.glob("*.html"):
        ids = [c.chunk_id for c in chunk_document(load_document(path), max_chars=2000)]
        assert len(ids) == len(set(ids)), path.name


@pytest.mark.skipif(not (RAW / "152-fz.html").exists(), reason="нет data/raw/152-fz.html")
def test_real_law_152():
    chunks = chunk_document(load_document(RAW / "152-fz.html"), max_chars=2000)
    articles = {c.section_id for c in chunks}
    assert {"1", "9", "18.1", "24"} <= articles
    art9 = next(c for c in chunks if c.section_id == "9")
    assert art9.metadata["article_title"].startswith("Согласие субъекта персональных данных")
    assert not any("В редакции" in c.text for c in chunks)
