import tantivy
import re


def build_bm25_index(corpus, path):
    path.mkdir(parents=True) #this bc tantivy stores its index across multiple files

    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_integer_field("passage_id", stored=True)
    #this might be a limitation as I'm not recording pos, so difficult to see if 2 words appear consecutively
    schema_builder.add_text_field("context", tokenizer_name="default", index_option="freq")
    schema = schema_builder.build()

    index = tantivy.Index(schema, path=str(path))
    writer = index.writer(num_threads=4)

    for passage in corpus:
        document = tantivy.Document()
        document.add_integer("passage_id", passage["id"])
        context = passage["title"] + " " + " ".join(passage["sentences"])
        document.add_text("context", context)
        writer.add_document(document)

    writer.commit()
    writer.wait_merging_threads()
    index.reload()


def prepare_query(query):
    words = re.findall(r"[^\W_]+", query.lower()) #ts needs to match the default tokenizer i chose when making the index earlier
    words = list(dict.fromkeys(words)) #prevents repetition of words in the search
    tantivy_query = " OR ".join(words)
    return tantivy_query


class BM25Retriever:

    #stores a referenc to the corpus and the tantivy index
    def __init__(self, corpus, path):
        if not path.exists():
            build_bm25_index(corpus, path)
        self.corpus = corpus
        self.index = tantivy.Index.open(str(path))
        self.searcher = self.index.searcher()


    def search(self, question, top_k):
        results = []
        query = prepare_query(question)
        if not query:
            return []
        query = self.index.parse_query(query, ["context"])
        matches = self.searcher.search(query,limit=top_k)

        for score, address in matches.hits:
            document = self.searcher.doc(address)
            passage_id = document.get_first("passage_id")
            passage = self.corpus.get(passage_id)
            passage["score"] = score
            results.append(passage)

        return results
