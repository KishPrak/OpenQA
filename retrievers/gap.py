"""Missing-information-guided query generation (a simplified MIGRES).

Before a search hop, the LLM reads the question and the passages found so
far, says whether they are already sufficient, states what information is
still missing, and writes a search query for it. It can also suggest which
retrieval action suits that missing information.

What is kept from MIGRES (Wang et al., 2024, arXiv:2404.14043):
  - "is the information sufficient, and if not, what is missing"
  - "write single-hop queries for the missing information"
  - past queries passed to the prompt so queries are not repeated
  - falling back to the original query when the output is unusable

What is dropped to save API calls: fact extraction, NLI checking, reranking,
LLM-written knowledge and the final answer step. The two kept steps are
merged into one call per hop. Nothing here is trained.
"""

import hashlib
import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# Main prompt for the "gap" mode. One call returns the sufficiency judgement,
# the missing information, candidate queries and an action suggestion.
GAP_PROMPT = """You help a search system answer a multi-hop question.
Use ONLY the question and the passages below. Do not use outside knowledge.

Question: {question}

Passages found so far:
{passages}

Queries already searched:
{past_queries}

Tasks:
1. Decide whether the passages already contain everything needed to answer the question.
2. If not, state the single most important piece of information that is still missing.
3. Write up to {max_queries} short, single-hop search queries for that missing information.
   Copy any names exactly as they appear in the question or passages. Do not invent names.
   Do not repeat a query that was already searched.
4. Suggest how to search for the first query:
   "bm25" if it is about a specific named entity whose exact name you copied from the text,
   "dense" if it is a description or paraphrase without an exact name.{link_option}

Reply with JSON only, in this format:
{{"sufficient": true or false,
  "missing_information": "...",
  "queries": ["...", "..."],
  "backend": {backend_choices}}}"""

# Extra option shown only when hyperlink retrieval is switched on and the
# passages found so far have outgoing links.
LINK_OPTION = """
   "link" if the missing information is about an entity that a passage already found mentions,
   so following that passage's hyperlink should reach it."""

# Control prompt for the "rewrite" mode. Same model and passages, but the LLM
# is NOT asked what is missing. Comparing "gap" with "rewrite" shows whether
# stating the missing information helps, rather than just using an LLM.
REWRITE_PROMPT = """You help a search system answer a multi-hop question.
Use ONLY the question and the passages below. Do not use outside knowledge.

Question: {question}

Passages found so far:
{passages}

Queries already searched:
{past_queries}

Write up to {max_queries} short search queries that would retrieve more useful passages for this question.
Copy any names exactly as they appear in the question or passages. Do not invent names.
Do not repeat a query that was already searched.

Reply with JSON only, in this format:
{{"queries": ["...", "..."]}}"""


# ---------------------------------------------------------------------------
# Building the prompt
# ---------------------------------------------------------------------------

def passage_text(passage):
    """Plain text of a corpus passage (the corpus stores a list of sentences)."""
    return " ".join(passage.get("sentences") or [])


def format_passages(passages, max_chars=300):
    """Turn retrieved passages into a short numbered list for the prompt.

    Each passage is cut to its title plus the first max_chars characters of
    text. This keeps the prompt cheap while keeping the opening sentences,
    which usually carry the key facts in HotpotQA's Wikipedia paragraphs.
    """
    if not passages:
        return "(none)"
    lines = []
    for number, passage in enumerate(passages, start=1):
        text = passage_text(passage)
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
        lines.append(f"[{number}] {passage['title']}: {text}")
    return "\n".join(lines)


def format_past_queries(past_queries):
    """List earlier queries one per line, so the LLM can avoid repeating them."""
    if not past_queries:
        return "(none)"
    return "\n".join(f"- {query}" for query in past_queries)


def build_prompt(mode, question, passages, past_queries, max_queries=2, max_chars=300, offer_link=False):
    """Fill in the prompt for the chosen mode ("gap" or "rewrite")."""
    common = {
        "question": question,
        "passages": format_passages(passages, max_chars),
        "past_queries": format_past_queries(past_queries),
        "max_queries": max_queries,
    }
    if mode == "rewrite":
        return REWRITE_PROMPT.format(**common)
    choices = '"bm25", "dense" or "link"' if offer_link else '"bm25" or "dense"'
    return GAP_PROMPT.format(**common, link_option=LINK_OPTION if offer_link else "", backend_choices=choices)


# ---------------------------------------------------------------------------
# Calling the LLM, with a disk cache and a call budget
# ---------------------------------------------------------------------------

class BudgetExceeded(RuntimeError):
    """Raised when the run has used its allowed number of real API calls."""


class CachedLLM:
    """Wrap any text-in, text-out LLM function with a cache and a budget.

    - The cache is a JSON-lines file keyed by a hash of (model, prompt), so
      repeating a prompt, in this run or a later one, costs nothing.
    - max_calls limits real API calls (None means no limit).
    - api_calls and cache_hits are counted so they can be reported.
    """

    def __init__(self, generate, model_name, cache_path=None, max_calls=None):
        self.generate = generate
        self.model_name = model_name
        self.cache_path = Path(cache_path) if cache_path else None
        self.max_calls = max_calls
        self.api_calls = 0
        self.cache_hits = 0
        self.cache = {}
        if self.cache_path and self.cache_path.exists():
            with self.cache_path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        record = json.loads(line)
                        self.cache[record["key"]] = record["response"]

    def _key(self, prompt):
        return hashlib.sha256(f"{self.model_name}\n{prompt}".encode("utf-8")).hexdigest()

    def __call__(self, prompt):
        key = self._key(prompt)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        if self.max_calls is not None and self.api_calls >= self.max_calls:
            raise BudgetExceeded(f"LLM call budget of {self.max_calls} used up")
        response = self.generate(prompt)
        self.api_calls += 1
        self.cache[key] = response
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")
        return response


def openai_generate(model="gpt-4o-mini", base_url=None, api_key=None, json_mode=True, reasoning_effort=None):
    """Return a generate(prompt) function for any OpenAI-compatible chat API.

    base_url lets the same code use other providers with an OpenAI-style API,
    for example Gemini at https://generativelanguage.googleapis.com/v1beta/openai/.
    temperature=0 makes replies as repeatable as the provider allows.
    json_mode asks the API for valid JSON; turn it off if the provider does
    not support response_format.
    reasoning_effort (e.g. "minimal" or "low") limits "thinking" on reasoning
    models such as Gemini 3, whose thinking tokens are billed as output.
    """
    import time
    from openai import OpenAI, RateLimitError

    client = OpenAI(base_url=base_url, api_key=api_key)

    def generate(prompt):
        options = {"response_format": {"type": "json_object"}} if json_mode else {}
        if reasoning_effort:
            options["reasoning_effort"] = reasoning_effort
        for attempt in range(6):
            try:
                reply = client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[{"role": "user", "content": prompt}],
                    **options,
                )
                time.sleep(2)
                return reply.choices[0].message.content or ""
            except RateLimitError:
                if attempt == 5:
                    raise
                wait = min(60, 10 * (attempt + 1))
                print(f"Rate limited (429), sleeping {wait}s...", flush=True)
                time.sleep(wait)

    return generate


# ---------------------------------------------------------------------------
# Reading the LLM's reply
# ---------------------------------------------------------------------------

def parse_json(text):
    """Extract the first JSON object from the reply, or return None.

    Handles replies wrapped in code fences or surrounded by extra text.
    """
    if not text:
        return None
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def read_plan(text, max_queries=2):
    """Turn the raw LLM reply into a clean plan dictionary.

    Missing or malformed fields get safe defaults. parsed=False tells the
    caller to fall back to the original behaviour.
    """
    data = parse_json(text)
    if data is None:
        return {"parsed": False, "sufficient": False, "missing_information": "",
                "queries": [], "backend": None}
    queries = data.get("queries") or []
    if isinstance(queries, str):
        queries = [queries]
    queries = [str(query).strip() for query in queries if str(query).strip()][:max_queries]
    backend = str(data.get("backend") or "").strip().lower()
    sufficient = data.get("sufficient")
    if isinstance(sufficient, str):
        sufficient = sufficient.strip().lower() == "true"
    return {
        "parsed": True,
        "sufficient": bool(sufficient),
        "missing_information": str(data.get("missing_information") or "").strip(),
        "queries": queries,
        "backend": backend if backend in ("bm25", "dense", "link") else None,
    }


# ---------------------------------------------------------------------------
# Guarding against hallucinated queries
# ---------------------------------------------------------------------------

# Capitalised words that start questions or are common function words. The
# grounding check ignores them because they are not names.
IGNORED_CAPITALS = {
    "who", "what", "which", "when", "where", "why", "how", "whose", "whom",
    "is", "are", "was", "were", "did", "does", "do", "the", "a", "an", "in",
    "of", "on", "for", "and", "or", "to", "by", "at", "from", "with", "name",
    "list", "find",
}


def words(text):
    """Lowercase word tokens (letters and digits), used for matching."""
    return set(re.findall(r"[^\W_]+", text.lower()))


def ungrounded_terms(query, question, passages):
    """Return names or numbers in the query that appear nowhere in the context.

    A "name" is any capitalised word that is not a question or function word.
    The context is the question plus the titles and text of the passages
    already retrieved. An empty result means the query is grounded.
    This is a free (no API) check against the LLM inventing an entity.
    """
    context = words(question)
    for passage in passages:
        context |= words(passage["title"]) | words(passage_text(passage))
    flagged = []
    for token in re.findall(r"[^\W_]+", query):
        is_name = token[0].isupper() and token.lower() not in IGNORED_CAPITALS
        is_number = token.isdigit()
        if (is_name or is_number) and token.lower() not in context:
            flagged.append(token)
    return flagged


# ---------------------------------------------------------------------------
# Remembering past queries
# ---------------------------------------------------------------------------

class QueryMemory:
    """Queries already used for one question, with near-duplicate detection.

    MIGRES only rejects exact repeats. Here two queries count as the same if
    their word sets overlap by at least `threshold` (Jaccard similarity), so
    changes in case or punctuation are caught too. One memory per question.
    """

    def __init__(self, threshold=0.8):
        self.threshold = threshold
        self.queries = []

    @staticmethod
    def jaccard(first, second):
        a, b = words(first), words(second)
        return len(a & b) / max(1, len(a | b))

    def seen(self, query):
        return any(self.jaccard(query, past) >= self.threshold for past in self.queries)

    def add(self, query):
        if not self.seen(query):
            self.queries.append(query)

    def all(self):
        return list(self.queries)


# ---------------------------------------------------------------------------
# Choosing the query for one hop
# ---------------------------------------------------------------------------

def choose_query(plan, memory, question, passages):
    """Pick the first candidate query that is new and grounded.

    Returns (query, status). query is None when no candidate is usable, and
    status says why, so the caller can fall back and log the reason.
    """
    if not plan["parsed"]:
        return None, "parse_failed"
    if plan.get("sufficient"):
        return None, "llm_says_sufficient"
    if not plan["queries"]:
        return None, "no_queries"
    reasons = []
    for query in plan["queries"]:
        if memory.seen(query):
            reasons.append("repeat")
            continue
        if ungrounded_terms(query, question, passages):
            reasons.append("ungrounded")
            continue
        return query, "ok"
    return None, "all_" + "_or_".join(sorted(set(reasons)))


def oracle_query(corpus, gold_ids, observed_ids):
    """Upper-bound query that uses the gold labels (evaluation only).

    Returns the title of a gold passage not found yet, which is what a
    perfect "missing information" step would search for. None when every
    gold passage has already been found.
    """
    missing = sorted(set(gold_ids) - set(observed_ids))
    if not missing:
        return None
    return corpus.get(missing[0])["title"]
