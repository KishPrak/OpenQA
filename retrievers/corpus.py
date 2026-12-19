from huggingface_hub import snapshot_download
from pyarrow.parquet import ParquetFile
import os
from pathlib import Path
from dotenv import load_dotenv
import sqlite3
import json

#global vars and constants
load_dotenv()
HOTPOT_DATA_PATH = Path(os.getenv("HOTPOT_DATA_PATH", "data/hotpotqa/distractor"))
HOTPOT_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"


#we only want to download the distractor set
#data alr comes in 3 shards
def download_data():
    snapshot_download(
        repo_id="hotpotqa/hotpot_qa",
        repo_type="dataset",
        revision=HOTPOT_REVISION,
        allow_patterns="distractor/*.parquet",
        local_dir=HOTPOT_DATA_PATH.parent
    )

#we get the rows from the dataset that we want without loading everything
def parquet_to_rows(batch_size=512, columns_wanted=None):
     #lower this if your memory is getting cooked
    data_paths = sorted(HOTPOT_DATA_PATH.glob("train-*.parquet")) #just want the 2 train files for now
    for path in data_paths:
        shard = ParquetFile(path)
        for batch in shard.iter_batches(columns=columns_wanted, batch_size=batch_size):
            yield from batch.to_pylist()


#so we're not bringing everything over
#we just need the passages from the context column
#and the rest we can use during eva;l
def build_corpus(path):
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS passages(
                    id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    sentences TEXT NOT NULL,
                    UNIQUE(title, sentences))
                """) #dedups taken care of with sqlite

    for row in parquet_to_rows(columns_wanted=["context"]):
        context = row["context"]
        titles = context["title"]
        paragraphs = context["sentences"]
        for title, sentences in zip(titles, paragraphs):
            db.execute("INSERT OR IGNORE INTO passages (title, sentences) VALUES (?,?)",
                        (title, json.dumps(sentences)))

    db.commit()
    db.close()


class Corpus:
    def __init__(self, path):
        self.db = sqlite3.connect(path)

    #no of unique passages
    def __len__(self):
        noPassages = self.db.execute("SELECT COUNT (*) FROM passages") #this returns like a pointer on which i need to do fetch to get the size as a tuple
        return noPassages.fetchone()[0]

    #iterate over the db without using fetchall and crashing memory
    #best to iterate over cursors than ids, because ids aren't always sequential and might get deleted
    def __iter__(self):
        cursor = self.db.execute("SELECT id, title, sentences FROM passages ORDER BY id")
        for row in cursor:
            yield self.format_row(row)

    #private method
    def format_row(self, row):
        return {
            "id": row[0],
            "title": row[1],
            "sentences": json.loads(row[2])
        }

    def get(self, passage_id):
        row = self.db.execute("SELECT id, title, sentences FROM passages WHERE id = ?",(passage_id,)).fetchone() #have to have fetch one to actually get more than the pointer
        if row is None:
            return None

        return self.format_row(row)


    def id_for(self, title, sentences):
        id = self.db.execute("SELECT id FROM passages WHERE title = ? AND sentences = ?", (title, json.dumps(sentences),)).fetchone()[0]
        return id

    def close(self):
        self.db.close()
