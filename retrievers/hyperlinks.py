from collections import defaultdict
from html import unescape
from pathlib import Path
import json
import re
from unicodedata import normalize
from urllib.parse import unquote

from huggingface_hub import hf_hub_download
import numpy as np
from tqdm import tqdm

LINKS_PATH = Path("data/hyperlinks.json")
WIKI_REPO = "LovinYou/enwiki-20171001-pages-meta-current-withlinks-abstracts"
WIKI_REVISION = "dd8699459339f9a9c9fd4e4d47d181fb70392ce6"
WIKI_FILE = "enwiki-20171001-pages-meta-current-withlinks-abstracts.tsv"
WIKI_DIR = Path("data/link_source")
TITLE_FIELD = re.compile(rb'"title"\s*:\s*("(?:[^"\\]|\\.)*")')
LINK = re.compile(r'<a\s+href="([^"]+)"')


def title_key(title):
    return " ".join(normalize("NFC", unescape(title)).replace("_", " ").split()).casefold()


def passage_text(sentences):
    return " ".join(normalize("NFC", unescape("".join(sentences))).split())


def link_titles(sentences):
    #the wiki archive stores URL-escaped titles in the original anchor tags
    return {
        title_key(unquote(unescape(href)).split("#", 1)[0])
        for href in LINK.findall("".join(sentences))
        if href and not href.startswith(("#", "//")) and "://" not in href
    }


def build_link_graph(corpus, wiki_path=None, path=LINKS_PATH):
    if wiki_path is None:
        wiki_path = hf_hub_download(
            WIKI_REPO, WIKI_FILE, repo_type="dataset", revision=WIKI_REVISION,
            local_dir=WIKI_DIR, token=False
        )

    local_titles = defaultdict(list)
    for id, title in corpus.db.execute("SELECT id, title FROM passages ORDER BY id"):
        local_titles[title_key(title)].append(id)

    matched = {}
    targets_by_id = {}
    with open(wiki_path, "rb") as f:
        for row in tqdm(f, desc="Reading Wikipedia abstracts", unit=" pages", mininterval=5):
            #only parse the full record when its title is in our corpus
            title = TITLE_FIELD.search(row, 0, 4096)
            if title is None:
                continue
            key = title_key(json.loads(title[1]))
            if key not in local_titles:
                continue

            page = json.loads(row)
            text = passage_text(page["text"])
            targets = link_titles(page["text_with_links"]) & local_titles.keys()
            for id in local_titles[key]:
                if passage_text(corpus.get(id)["sentences"]) == text:
                    matched.setdefault(key, id)
                    targets_by_id[id] = targets

    graph = {}
    for id, targets in targets_by_id.items():
        ids = {matched.get(title, local_titles[title][0]) for title in targets} - {id}
        if ids:
            graph[id] = sorted(ids)

    stats = {
        "corpus_passages": len(corpus),
        "matched_passages": len(targets_by_id),
        "passages_with_links": len(graph),
        "links": sum(len(ids) for ids in graph.values())
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"source": f"{WIKI_REPO}@{WIKI_REVISION}", "stats": stats, "graph": graph}, f)
    print(f"Hyperlink graph: {stats}", flush=True)


class HyperlinkRetriever:
    def __init__(self, dense, path=LINKS_PATH):
        self.dense = dense
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.graph = {int(id): set(ids) for id, ids in data["graph"].items()}
        self.stats = data["stats"]

    def candidate_ids(self, observed_ids):
        return set().union(*(self.graph.get(id, ()) for id in observed_ids)) - set(observed_ids)

    def rank_ids(self, query, candidates, top_k):
        if not candidates:
            return []
        ids = np.array(sorted(candidates), dtype=np.int64)
        vectors = self.dense.index.reconstruct_batch(ids)
        scores = vectors @ self.dense.query_vector(query)
        ranked = np.argsort(-scores, kind="stable")[:top_k]
        return ids[ranked].tolist()
