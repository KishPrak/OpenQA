# HotpotQA in OpenQA

HotpotQA contains questions that often require combining information from several passages. OpenQA uses the **Distractor** configuration at dataset revision `1908d6afbbead072334abe2965f91bd2709910ab`. Each row has a question, labeled supporting sentences, and candidate paragraphs. The passages from all rows become one corpus, and both retrievers search that same corpus for every query. [Dataset and files](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) · [HotpotQA paper](https://aclanthology.org/D18-1259/)

| Quantity | Count |
|---|---:|
| Train questions | 90,447 |
| Train partition for supervision | 81,402 |
| Train holdout questions | 9,045 |
| Official Dev questions | 7,405 |
| Paragraph occurrences across Train and Dev | 973,367 |
| Distinct passages after deduplication | 509,300 |
| Distinct titles | 507,494 |

Corpus identity uses the title and ordered sentences, normalized to Unicode NFC with surrounding whitespace trimmed. Two distinct paragraphs under the same title keep different IDs. Indexes receive the title and paragraph text. The official Dev split contributes contexts to the corpus. Its questions and labels stay reserved for final evaluation.

## What a dataset row contains

This is an invented example. The actual Parquet fields `context` and `supporting_facts` group parallel lists by field name.

| Field | Meaning | Example |
|---|---|---|
| `id` | Question identifier | `example-01` |
| `question` | The question supplied to the retriever | “In which country is the city where Mira Vale was born?” |
| `context.title` | Titles of candidate paragraphs | `["Mira Vale", "Eastport"]` |
| `context.sentences` | One ordered sentence list per title | `[["Mira Vale was born in Eastport."], ["Eastport is a city in Norland."]]` |
| `supporting_facts.title` | Title containing each annotated supporting sentence | `["Mira Vale", "Eastport"]` |
| `supporting_facts.sent_id` | Zero-based sentence index in that paragraph | `[0, 0]` |
| `answer` | Gold answer used for later QA scoring | `"Norland"` |
| `type` | Question category | `"bridge"`, because the city connects the person to the country |
| `level` | Dataset difficulty label | `"medium"` |

## Follow one question through retrieval

Suppose the corpus assigns passage `123` to *Mira Vale* and `456` to *Eastport*. A ranking that starts `[123, 902]` contains one supporting passage and one distractor. Both become observed evidence if the run reads that whole list.

For a second-round oracle state, `observed` is `[123, 902]` and `missing` is `[456]`. If the BM25 ranking includes `456` while dense does not, the row in `examples.jsonl` has `hits` equal to `{"bm25": 1, "dense": 0}`, `status` equal to `"winner"`, and `label` equal to `"bm25"`. These fields explain the training decision.

An adaptive trace for a similar state might show `backend` equal to `"bm25"`, `probabilities` equal to `{"bm25": 0.72, "dense": 0.28}`, and `returned` containing `456`. The classifier makes this prediction from the question, current query, and retrieved passages. Gold IDs are available to the offline oracle only.
