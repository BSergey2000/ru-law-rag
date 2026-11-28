"""Ответ по найденным чанкам со ссылками на источники и дословными цитатами.

Модель возвращает JSON: текст ответа с метками [n] и цитаты. Каждая цитата
проверяется на дословное вхождение в текст чанка из базы — так видно, что
ответ опирается на извлечённые данные, а не на память модели.
"""

import json
import re
from dataclasses import dataclass, field

from lawrag.generation.llm import LLM, LLMReply
from lawrag.models import RetrievedChunk

SYSTEM_PROMPT = """\
Ты — ассистент, отвечающий на вопросы строго по предоставленным источникам.

Правила:
1. Используй только текст источников. Не добавляй сведений из собственной памяти.
2. Каждое утверждение подтверждай меткой источника в квадратных скобках: [1], [2].
3. Если в источниках нет ответа, так и скажи и не выдумывай; список цитат оставь пустым.
4. Прежде чем делать вывод, прочитай все источники целиком и проверь, нет ли в них
   исключений, оговорок («если иное не предусмотрено», «за исключением случаев») и других
   оснований для того же действия. Общее правило и исключение часто стоят в разных частях
   одной статьи или в разных статьях. Не пиши «нельзя», «недоступно», «обязан» или «не
   обязан», если хотя бы один источник допускает иное: приведи и правило, и исключение.
   Если правило содержит оговорку «если иное не предусмотрено», а другой источник даёт
   отдельное основание для того же действия без этого условия, прямо назови его возможным
   исключением. Когда источники не позволяют решить, какое из положений применяется,
   так и скажи, а не выбирай одно из них.
5. Различай право и обязанность, а также условия разных процедур: порог, с которого что-то
   обязательно, не означает, что ниже этого порога оно запрещено.
6. Отвечай по-русски, кратко и по существу; сроки, суммы и номера приводи точно.

Верни только JSON без пояснений:
{"answer": "текст ответа с метками [n]",
 "citations": [{"source": n, "quote": "дословная цитата из источника n, 1-2 предложения"}]}
Цитата должна совпадать с текстом источника символ в символ."""

NO_SOURCES_ANSWER = "В проиндексированных документах не нашлось фрагментов по этому вопросу."


@dataclass(frozen=True)
class Citation:
    source: int  # номер источника в ответе: [n]
    chunk_id: str
    citation: str  # «152-ФЗ, ст. 9»
    quote: str
    verified: bool  # цитата дословно найдена в тексте чанка


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        """Ответ с блоком источников — в таком виде он показывается пользователю."""
        if not self.citations:
            return self.text
        lines = [self.text, "", "Источники:"]
        for c in self.citations:
            mark = "" if c.verified else " (фрагмент источника; цитата модели не дословная)"
            lines.append(f"[{c.source}] {c.citation}{mark}: «{c.quote}»")
        return "\n".join(lines)


def build_context(results: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{r.rank}] {r.chunk.citation}\n{r.chunk.text}" for r in results)


def build_messages(question: str, results: list[RetrievedChunk]) -> list[dict[str, str]]:
    user = f"Источники:\n\n{build_context(results)}\n\nВопрос: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("«", '"').replace("»", '"')).strip().lower()


def _parse(raw: str) -> tuple[str, list[dict]]:
    """Достаёт JSON из ответа модели; если его нет — весь текст считается ответом."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and isinstance(data.get("answer"), str):
                cites = data.get("citations")
                return data["answer"], cites if isinstance(cites, list) else []
        except json.JSONDecodeError:
            pass
    # JSON обрезан или испорчен: спасаем хотя бы поле answer
    partial = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if partial:
        try:
            return json.loads(f'"{partial.group(1)}"'), []
        except json.JSONDecodeError:
            pass
    return raw.strip(), []


def parse_answer(reply: LLMReply, results: list[RetrievedChunk]) -> Answer:
    text, raw_citations = _parse(reply.text)
    by_rank = {r.rank: r for r in results}
    quotes: dict[int, tuple[str, bool]] = {}
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        try:
            n = int(item.get("source"))
        except (TypeError, ValueError):
            continue
        quote = str(item.get("quote") or "").strip()
        if n in by_rank and quote and n not in quotes:
            quotes[n] = (quote, _norm(quote) in _norm(by_rank[n].chunk.text))
    # источники, на которые ответ ссылается метками [n]
    cited = [int(n) for n in dict.fromkeys(re.findall(r"\[(\d+)\]", text)) if int(n) in by_rank]
    citations = []
    for n in dict.fromkeys([*cited, *quotes]):
        chunk = by_rank[n].chunk
        quote, verified = quotes.get(n, ("", False))
        if not verified:  # подставляем начало текста чанка (после строк с названием и статьёй)
            quote = " ".join(chunk.text.split("\n")[2:])[:300].strip() or chunk.text[:300]
        citations.append(Citation(n, chunk.chunk_id, chunk.citation, quote, verified))
    return Answer(text, citations, reply.model, reply.usage)


def generate_answer(llm: LLM, question: str, results: list[RetrievedChunk]) -> Answer:
    if not results:
        return Answer(NO_SOURCES_ANSWER)
    return parse_answer(llm.chat(build_messages(question, results), name="answer"), results)
