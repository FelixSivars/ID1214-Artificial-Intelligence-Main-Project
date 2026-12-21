"""
Here we implement semantic search using LanceDB to retrieve relevant code snippets
from the codebase index created in code_index.py.

Implemented using these guides and resources
https://cocoindex.io/docs/examples/text-embedding-lancedb/
https://docs.lancedb.com/enterprise/v1-17-0/search/vector-search
"""
"""
When a user submits a query, we first convert it into a vector embedding
using the same embedding model used when indexing the codebase.

LanceDB then compares the query embedding with the stored code embeddings

The results include the original code chunk, filename, line numbers and score,
which is then used to build context for the LLM.
"""

import asyncio
import pathlib
import lancedb
from dataclasses import dataclass

from .code_index import TABLE_NAME, embedder, index_dir

@dataclass
class Hit:
    filename: str
    code: str
    start_line: int
    end_line: int
    score: float


def search(codebase: str, query: str, top_k: int = 12):
    """
    This function finds the top_k code snippets that are semantically most similar to the query
    using vector search by matching the embeddings made when indexing the codebase.

    It then open a connection to the LanceDb database at the codebase and opens its table.
    
    The function converts the given query into an embedding using the embedding model used in codebase_indexing
    Using the embedded quesry we then search the table by comparing the embedded query to the embedding column of
    every CodeEmbedding object stored in the db. We then store every hit inside of a list and return the results.       
    
    """
    directory = pathlib.Path(codebase).resolve()
    db = lancedb.connect(str(index_dir(directory) / "lancedb")) #Connects to the LanceDB database that belongs to this particular directories codebase
    table = db.open_table(TABLE_NAME)

    #Uses LanceDB function table.search as seen in https://docs.lancedb.com/enterprise/v1-17-0/search/vector-search, aftter benchmarking, cosine gave best results
    rows = (table.search(_query_vector(query), vector_column_name="embedding").distance_type("cosine").limit(top_k).to_list())

    hits = []

    for r in rows:
        hit = Hit(
            r["filename"],
            r["code"],
            r["start_line"],
            r["end_line"],
            1 - r["_distance"]
        )
        hits.append(hit)
    
    return hits


def _query_vector(query: str):
    """
    THis function simple embedds the query.
    Since search() is synchronous, we want to awit the embedding so it doesn't give table search a coroutine
    """
    return asyncio.run(embedder().embed(query))