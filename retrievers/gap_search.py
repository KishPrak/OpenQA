"""Adaptive retrieval with missing-information-guided queries (no retraining).

GapAdaptiveRetriever runs the same hop loop as AdaptiveRetriever in
policy.py and reuses its trained stopping and retrieval models unchanged.
Two switches, chosen before a run, control what changes:

  query_mode  (what we search for)
    "question"    original behaviour: build_query (question + titles found so far)
    "rewrite"     LLM rewrites the query WITHOUT being asked what is missing
    "gap"         LLM states the missing information and writes a query for it
    "oracle_gap"  title of a gold passage not found yet (upper bound, uses labels)

  select_mode (which retrieval action)
    "policy"      the trained retrieval model chooses bm25, dense or link (original)
    "gap"         the LLM's suggestion chooses (falls back to the policy)

Key design point: the trained models always receive exactly the input they
were trained on (build_query), so their decisions and the stop probability
are computed the same way in every mode. Only the query sent to the search
(and, for select_mode="gap", the action) changes. Hop 0 never calls the LLM,
so every mode starts from the same first set of passages.
"""

from retrievers.gap import BudgetExceeded, QueryMemory, build_prompt, choose_query, oracle_query, read_plan
from retrievers.oracle import build_query, retrieve_new_ids
from retrievers.policy import AdaptiveRetriever, predict_action, state_features


QUERY_MODES = ("question", "rewrite", "gap", "oracle_gap")
SELECT_MODES = ("policy", "gap")


def check_modes(query_mode, select_mode, llm):
    """Reject switch combinations that cannot run, before any work starts."""
    if query_mode not in QUERY_MODES:
        raise ValueError(f"Unknown query_mode {query_mode!r}; choose from {QUERY_MODES}")
    if select_mode not in SELECT_MODES:
        raise ValueError(f"Unknown select_mode {select_mode!r}; choose from {SELECT_MODES}")
    if select_mode == "gap" and query_mode in ("rewrite", "oracle_gap"):
        # The action suggestion comes from the gap prompt. Mixing it with the
        # rewrite or oracle queries would change two things at once.
        raise ValueError("select_mode='gap' works with query_mode 'question' or 'gap' only")
    if needs_llm(query_mode, select_mode) and llm is None:
        raise ValueError("This combination needs an LLM; pass llm=CachedLLM(...)")


def needs_llm(query_mode, select_mode):
    return query_mode in ("rewrite", "gap") or select_mode == "gap"


class GapAdaptiveRetriever(AdaptiveRetriever):
    """AdaptiveRetriever with switchable query generation and action choice."""

    def __init__(self, corpus, bm25, dense, stopping_model, retrieval_model, links=None,
                 llm=None, query_mode="question", select_mode="policy", max_queries=2, max_chars=300):
        super().__init__(corpus, bm25, dense, stopping_model, retrieval_model, links)
        check_modes(query_mode, select_mode, llm)
        self.llm = llm
        self.query_mode = query_mode
        self.select_mode = select_mode
        self.max_queries = max_queries
        self.max_chars = max_chars

    @property
    def name(self):
        """Label used in result files, for example gap:gap:policy."""
        return f"gap:{self.query_mode}:{self.select_mode}"

    def llm_plan(self, question, passages, memory, offer_link):
        """Make the one LLM call for this hop and read the reply.

        Returns (plan, error). error is "budget" when the call budget has run
        out; the hop then falls back to the original behaviour.
        """
        prompt_mode = "rewrite" if self.query_mode == "rewrite" else "gap"
        prompt = build_prompt(prompt_mode, question, passages, memory.all(),
                              self.max_queries, self.max_chars, offer_link)
        try:
            raw = self.llm(prompt)
        except BudgetExceeded:
            return None, "budget"
        return read_plan(raw, self.max_queries), None

    def search(self, question, top_k=5, max_hops=3, threshold=None, method=None,
               query_builder=build_query, gold_ids=None):
        """Same inputs and output format as AdaptiveRetriever.search.

        gold_ids is only needed for query_mode="oracle_gap". method is accepted
        for compatibility but ignored: the switches decide the action instead.
        Each trace step also records the policy's own query and action, the
        LLM plan, and why any fallback happened.
        """
        if self.query_mode == "oracle_gap" and gold_ids is None:
            raise ValueError("query_mode='oracle_gap' needs gold_ids")

        observed_ids = set()
        retrieved_ids = []
        trace = []
        noHops = 0
        memory = QueryMemory()
        stop_reason = None

        for hop in range(max_hops + 1):
            observed_passages = [self.corpus.get(id) for id in sorted(observed_ids)]
            link_ids = self.links.candidate_ids(observed_ids) if self.links else set()

            # 1. The trained models see exactly what they were trained on.
            policy_query = query_builder(question, observed_passages)
            features = state_features(question, policy_query, sorted(observed_ids), self.dense)
            policy_action, answer_prob = predict_action(
                features, self.stopping_model, self.retrieval_model, threshold, bool(link_ids)
            )
            answer_prob = float(answer_prob)

            # 2. Defaults: behave exactly like the original retriever.
            action, search_query = policy_action, policy_query
            plan, query_status, action_status = None, "original", "policy"

            # 3. Apply the switches only on hops that will actually search,
            #    and never on hop 0 (nothing has been retrieved yet).
            will_search = policy_action != "answer" and hop < max_hops
            if will_search and hop > 0:
                if needs_llm(self.query_mode, self.select_mode):
                    plan, error = self.llm_plan(question, observed_passages, memory, bool(link_ids))
                    if error:
                        query_status = action_status = error

                if self.query_mode in ("rewrite", "gap") and plan is not None:
                    chosen, query_status = choose_query(plan, memory, question, observed_passages)
                    if chosen is not None:
                        search_query = chosen
                elif self.query_mode == "oracle_gap":
                    chosen = oracle_query(self.corpus, gold_ids, observed_ids)
                    if chosen is not None:
                        search_query, query_status = chosen, "ok"
                    else:
                        query_status = "all_gold_found"

                if self.select_mode == "gap" and plan is not None:
                    suggestion = plan["backend"]
                    if suggestion is None:
                        action_status = "no_valid_suggestion"
                    elif suggestion == "link" and not link_ids:
                        action_status = "no_link_targets"
                    else:
                        action, action_status = suggestion, "llm"

            step = {
                "hop": hop,
                "query": search_query,
                "policy_query": policy_query,
                "observed_ids": sorted(observed_ids),
                "answer_prob": answer_prob,
                "action": action,
                "policy_action": policy_action,
                "query_status": query_status,
                "action_status": action_status,
                "plan": plan,
                "returned_ids": [],
                "searched": False,
            }
            trace.append(step)

            if action == "answer":
                stop_reason = "answer"
                break
            if hop == max_hops:
                stop_reason = "max_hops"
                break

            # 4. Search with the chosen action and query, skipping seen passages.
            if action == "link":
                new_ids = self.links.rank_ids(search_query, link_ids, top_k)
            else:
                retriever = self.bm25 if action == "bm25" else self.dense
                new_ids = retrieve_new_ids(retriever, search_query, observed_ids, top_k)
            memory.add(search_query)
            noHops += 1
            step["searched"] = True
            step["returned_ids"] = new_ids
            if not new_ids:
                stop_reason = "no_new_passages"
                break
            observed_ids.update(new_ids)
            retrieved_ids.extend(new_ids)

        return {
            "passages": [self.corpus.get(id) for id in retrieved_ids],
            "trace": trace,
            "stop_reason": stop_reason,
            "noHops": noHops,
        }
