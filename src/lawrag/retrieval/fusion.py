"""Слияние выдач: Reciprocal Rank Fusion."""

from collections.abc import Mapping, Sequence

from lawrag.models import RetrievedChunk


def rrf(
    rankings: Mapping[str, Sequence[RetrievedChunk]], rrf_k: int = 60, name: str = "hybrid"
) -> list[RetrievedChunk]:
    """score(чанк) = Σ 1 / (rrf_k + позиция в каждой выдаче, где он есть)."""
    scores: dict[str, float] = {}
    chunks = {}
    details: dict[str, dict] = {}
    for source, results in rankings.items():
        for r in results:
            cid = r.chunk.chunk_id
            chunks[cid] = r.chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + r.rank)
            details.setdefault(cid, {}).update(
                {f"{source}_rank": r.rank, f"{source}_score": round(r.score, 4)}
            )
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [
        RetrievedChunk(chunks[cid], scores[cid], rank, name, details[cid])
        for rank, cid in enumerate(ordered, start=1)
    ]
