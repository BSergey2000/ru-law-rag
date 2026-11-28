"""Команды: lawrag index | chat | serve | eval."""

from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True, help="RAG-ассистент по документам.")


@app.command()
def index() -> None:
    """Загрузить документы из data/raw, нарезать и записать в базу."""
    from lawrag import corpus
    from lawrag.config import load_config, load_settings
    from lawrag.index.pipeline import build_index

    cfg = load_config()
    documents = corpus.load_documents(cfg.data.raw_dir)
    if not documents:
        typer.echo(f"В {cfg.data.raw_dir} нет документов.", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Документов: {len(documents)}. Модель эмбеддингов: {cfg.embeddings.model}")
    reports = build_index(documents, corpus.chunk, cfg, load_settings(), show_progress=True)
    for r in reports:
        typer.echo(f"{r.doc_id:8} разделов: {r.sections:4}  чанков: {r.chunks:5}  {r.title}")
    typer.echo(f"Итого чанков: {sum(r.chunks for r in reports)}")


@app.command()
def search(
    query: str,
    mode: str = typer.Option(None, help="vector | fulltext | hybrid (по умолчанию — из конфига)"),
    rerank: bool = typer.Option(None, "--rerank/--no-rerank", help="включить реранкер"),
    k: int = typer.Option(None, help="сколько чанков вернуть"),
) -> None:
    """Найти чанки по запросу (без LLM) и показать лог выдачи."""
    from lawrag.config import load_config, load_settings
    from lawrag.retrieval.retriever import PgRetriever

    cfg = load_config()
    if mode:
        cfg.retrieval.mode = mode  # type: ignore[assignment]
    if rerank is not None:
        cfg.reranker.enabled = rerank
    retriever = PgRetriever(cfg, load_settings())
    results = retriever.search(query, k)
    typer.echo(f"Запрос: {query}\nПоиск: {retriever.name}, k={k or cfg.retrieval.k}")
    typer.echo(f"{'#':>2}  {'chunk_id':18} {'источник':18} {'оценка':>8}  детали")
    for r in results:
        details = " ".join(f"{key}={value}" for key, value in r.details.items())
        typer.echo(
            f"{r.rank:>2}  {r.chunk.chunk_id:18} {r.chunk.citation:18} {r.score:>8.4f}  {details}"
        )
    typer.echo(f"Лог: {cfg.retrieval.log_path}")


@app.command()
def chat(
    thread: str = typer.Option(None, help="id диалога; тот же id продолжает прежний разговор"),
    question: list[str] = typer.Option(
        None, "--question", "-q", help="задать вопрос(ы) и выйти, без интерактивного режима"
    ),
    show_chunks: bool = typer.Option(False, "--chunks", help="печатать лог найденных чанков"),
) -> None:
    """Чат в консоли с памятью диалога."""
    import uuid

    from lawrag.config import load_config, load_settings
    from lawrag.graph import build_assistant

    assistant = build_assistant(load_config(), load_settings())
    thread = thread or uuid.uuid4().hex[:8]
    typer.echo(f"Диалог: {thread}. Модель: {assistant.llm.model}. Выход — пустая строка.")

    def answer(text: str) -> None:
        result = assistant.ask(text, thread)
        if result.standalone_question != text:
            typer.echo(f"(понял вопрос как: {result.standalone_question})")
        if show_chunks:
            for c in result.chunks:
                typer.echo(f"  #{c['rank']} {c['chunk_id']:18} {c['source']:18} {c['score']:.4f}")
        typer.echo(f"\n{result.text}\n")
        if result.trace_url:
            typer.echo(f"Трейс: {result.trace_url}\n")

    if question:
        for text in question:
            typer.echo(f"> {text}")
            answer(text)
        return
    while text := typer.prompt(">", default="", show_default=False).strip():
        answer(text)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Запустить FastAPI (документация: /docs)."""
    import uvicorn

    uvicorn.run("lawrag.api:app", host=host, port=port)


@app.command("eval")
def evaluate(
    dataset: Path = typer.Option(None, help="JSONL с вопросами (по умолчанию — из конфига)"),
    configs: str = typer.Option(
        "vector,fulltext,hybrid,hybrid+rerank,hybrid+rerank+decompose",
        help="конфигурации поиска через запятую",
    ),
    langfuse: bool = typer.Option(True, help="записать датасет и запуски в Langfuse"),
    answers: bool = typer.Option(
        False, "--answers", help="дополнительно: доля ответов LLM с верной статьёй (вызовы LLM)"
    ),
    output: Path = typer.Option(Path("reports/eval.md"), help="куда сохранить отчёт"),
) -> None:
    """Прогнать оценку поиска по датасету вопросов и сравнить конфигурации."""
    import json
    from datetime import datetime

    from lawrag import tracing
    from lawrag.config import load_config, load_settings
    from lawrag.evaluation import langfuse_report
    from lawrag.evaluation.dataset import load_dataset
    from lawrag.evaluation.pg_configs import build_retrievers
    from lawrag.evaluation.runner import by_type_table, comparison_table, misses
    from lawrag.evaluation.runner import evaluate as run_evaluation

    cfg, settings = load_config(), load_settings()
    path = dataset or cfg.evaluation.dataset_path
    questions = load_dataset(path)
    k_values = cfg.evaluation.k_values
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    typer.echo(f"Датасет: {path}, вопросов: {len(questions)}, k = {k_values}")

    results = []
    for retriever in build_retrievers(cfg, settings, [c.strip() for c in configs.split(",")]):
        results.append(run_evaluation(retriever, questions, k_values))
        typer.echo(f"  {retriever.name}: готово")

    report = [
        f"# Оценка поиска — {stamp}",
        f"Датасет: `{path}`, вопросов: {len(questions)}. Модель эмбеддингов: "
        f"`{cfg.embeddings.model}`, реранкер: `{cfg.reranker.model}`, "
        f"размер чанка: {cfg.chunking.max_chars}.",
        "Метрики считаются по разделам (статьям) среди первых k чанков выдачи.",
        "## Сравнение конфигураций",
        comparison_table(results, k_values),
        "## По типам вопросов",
        by_type_table(results, k_values),
    ]
    k = max(k_values)
    for r in results:
        missed = misses(r, k)
        report.append(f"## Промахи {r.name} (hit@{k} = 0): {len(missed)}")
        for m in missed:
            expected = ", ".join(f"{d} ст. {s}" for d, s in m.question.expected)
            got = ", ".join(dict.fromkeys(c["source"] for c in m.chunks))
            report.append(
                f"- {m.question.id} «{m.question.question}» — эталон: {expected}; найдено: {got}"
            )

    extra: dict[str, dict[str, float]] = {}
    if answers:
        from lawrag.evaluation.answers import answer_accuracy
        from lawrag.generation.llm import LLM
        from lawrag.retrieval.retriever import PgRetriever

        llm = LLM(settings, cfg.generation)
        production = PgRetriever(cfg, settings, log=False)
        if cfg.retrieval.decompose.enabled:
            from lawrag.retrieval.decompose import DecomposingRetriever

            production = DecomposingRetriever(production, llm, cfg.retrieval.decompose)
        accuracy, checks = answer_accuracy(production, llm, questions, cfg.retrieval.k)
        extra[production.name] = {"answer_cites_expected": accuracy}
        report.append("## Ответы LLM (необязательная метрика)")
        report.append(
            f"Доля ответов, где указана верная статья: **{accuracy:.3f}** "
            f"({sum(c.correct for c in checks)} из {len(checks)}). Поиск: {production.name}, "
            f"k={cfg.retrieval.k}, модель: `{llm.model}`."
        )
        for c in checks:
            if not c.correct:
                cited = ", ".join(f"{d} ст. {s}" for d, s in c.cited) or "нет ссылок"
                report.append(f"- {c.question.id} «{c.question.question}» — сослался на: {cited}")

    if langfuse and tracing.init_tracing(settings):
        client = tracing.client()
        http = langfuse_report.rest_client(settings)
        name = cfg.evaluation.dataset_name
        langfuse_report.sync_dataset(client, name, questions)
        report.append("## Langfuse")
        report.append(f"Датасет `{name}`; запуски:")
        for r in results:
            url = langfuse_report.log_run(
                client, http, name, r, f"{r.name} {stamp}", extra.get(r.name)
            )
            report.append(f"- {r.name}: {url}")
    elif langfuse:
        typer.echo("Ключи Langfuse не заданы — запись в Langfuse пропущена.", err=True)

    text = "\n\n".join(report) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    details = [
        {
            "config": r.name,
            "mean": r.mean,
            "by_type": r.by_type,
            "questions": [
                {"id": q.question.id, "scores": q.scores, "chunks": q.chunks} for q in r.questions
            ],
        }
        for r in results
    ]
    output.with_suffix(".json").write_text(
        json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    typer.echo("\n" + text)
    typer.echo(f"Отчёт: {output}, подробности: {output.with_suffix('.json')}")
