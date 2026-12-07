"""Essential functionality: the result contract and shared evidence filtering.

Optional optimisations: none. Asking for five new hits with two seen IDs
requires at most seven ranked hits because each standalone ranking is unique.
"""

from typing import NotRequired, Protocol, TypedDict


class Passage(TypedDict):
    id: int
    title: str
    text: str
    score: NotRequired[float]


class Retriever(Protocol):
    def search(self, question: str, top_k: int = 10) -> list[Passage]:
        """Return ordered passage records up to the public result limit."""
        ...


def search_new(retriever, query, limit, seen):
    """Return up to limit passages after excluding previously observed IDs."""
    excluded = set(seen)
    if limit < 1:
        return []
    result = []
    for hit in retriever.search(query, top_k=limit + len(excluded)):
        if hit["id"] in excluded:
            continue
        result.append(hit)
        excluded.add(hit["id"])
        if len(result) == limit:
            break
    return result


def retrieval_query(question, evidence, strategy):
    """Build the current query from the question and already retrieved text."""
    if strategy == "title":
        for passage in evidence:
            title = passage["title"]
            if title.casefold() not in question.casefold():
                return f"{question} {title}"
    elif strategy != "question":
        raise ValueError(f"Unknown query strategy: {strategy}")
    return question
