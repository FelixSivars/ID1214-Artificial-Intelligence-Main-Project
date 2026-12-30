
"""
Here we implement codebase indexing using cocoindex
https://github.com/cocoindex-io/cocoindex

Implemented using these guides and resources
https://cocoindex.io/docs/examples/text-embedding-lancedb/
https://cocoindex.io/docs/examples/index-codebase/
https://cocoindex.io/docs/advanced_topics/multiple_environments/
https://deepwiki.com/cocoindex-io/cocoindex/3.3-context-and-resource-sharing
https://github.com/cocoindex-io/cocoindex/blob/f7078f01/python/cocoindex/_internal/context_keys.py#L124-L158
https://cocoindex.io/blogs/index-codebase-v1
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import pathlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, AsyncIterator

from ticketgen import config

if config.LMS:
    LM_STUDIO_BASE_URL = os.environ.get("LM_STUDIO_BASE_URL", "http://" + config.LMS_SERVER_API_HOST + "/v1")
    os.environ.setdefault("OPENAI_API_BASE", LM_STUDIO_BASE_URL)
    os.environ.setdefault("OPENAI_API_KEY", "lm-studio")

# Stäng av CocoIndex användningsstatistik (måste sättas före importen).
os.environ.setdefault("COCOINDEX_DISABLE_USAGE_TRACKING", "1")

import cocoindex as coco
from cocoindex.connectors import lancedb, localfs
from cocoindex.ops.sentence_transformers import SentenceTransformerEmbedder
from cocoindex.ops.text import RecursiveSplitter, detect_code_language
from cocoindex.resources.file import PatternFilePathMatcher
from numpy.typing import NDArray
from cocoindex.ops.litellm import LiteLLMEmbedder

"""
Cocoindex processes files and generates vector embeddings for code snippets
These vector embeddings are then stored inside LanceDB including info about the original code

When we eventually want to do semantic searches for code snippets,
our query will also be embedded and LanceDB will match with similar embeddings
stored in its DB, which will be our embedded code snippets 
"""

INDEX_ROOT = pathlib.Path(os.environ.get("TICKETGEN_INDEX_DIR", config.PROJECT_ROOT / ".cache" / "index"))
TABLE_NAME = "code_embeddings"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

LANCEDB_DB_PATH = "./lancedb_data"
LANCE_DB = coco.ContextKey[lancedb.LanceAsyncConnection]("ticketgen_lance")

#Select the embedding backend and model if LMS is enabled
if config.LMS:
    EMBEDDER = coco.ContextKey[LiteLLMEmbedder]("ticketgen_embedder", detect_change=True)
    EMBED_MODEL = os.environ.get("TICKETGEN_EMBED_MODEL", f"openai/{config.LMS_EMBED}")
else:
    EMBEDDER = coco.ContextKey[SentenceTransformerEmbedder]("ticketgen_embedder", detect_change=True)
    EMBED_MODEL = os.environ.get("TICKETGEN_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

#This will make sure we split files into code chunks, so we do not embedd to much
#We initialize it globally as when i initialized it inside the _index_file() function, i did so for every instance, which took processing power 
_splitter = RecursiveSplitter() 

#Embedd and add these file types in the DB
INCLUDE = [
    "**/*.py", "**/*.js", "**/*.jsx", "**/*.ts", "**/*.tsx",
    "**/*.java", "**/*.kt", "**/*.c", "**/*.h", "**/*.cpp",
    "**/*.hpp", "**/*.cs", "**/*.go", "**/*.rs", "**/*.rb",
    "**/*.php", "**/*.swift", "**/*.scala", "**/*.sql",
    "**/*.html", "**/*.css", "**/*.vue", "**/*.svelte",
    "**/*.md",
]

#Ignore these file types (packages/libraries or files not relevant for implementing functionality)
#Added this, as the indexer often got stuck in the auth folder of different libraries instead of the auth folder in the codebase
EXCLUDE = [
    "**/.*",
    "**/node_modules/**",
    "**/venv/**",
    "**/.venv/**",
    "**/env/**",
    "**/site-packages/**",
    "**/__pycache__/**",
    "**/target/**",
    "**/build/**",
    "**/dist/**",
    "**/*.min.js",
]

# We store these embedded vectors of code snippets in this class alongside the code and info about it 
@dataclass
class CodeEmbedding:
    id: str
    filename: str
    code: str
    start_line: int
    end_line: int
    embedding: Annotated[NDArray, EMBEDDER]


def index_dir(codebase: pathlib.Path):
    """
    For every codebase we want to create its own respective index directory
    This is so we do not have indexes of different codebases in the same DB
    We can instead focus on the codebase which we want to query on

    argument: a file path, eg C:/Code_Project/FamilyRecipe/
    returns: The folder name of the given path with the index root path prefixed, in this example,
             it would return ./ticketgen/index/FamilyRecipe/
    """
    folder_name = codebase.name
    return INDEX_ROOT / folder_name

@lru_cache(maxsize=1)
def embedder():
    """Returns the embedder model which you can transform strings to embeddings"""
    if config.LMS:
        return LiteLLMEmbedder(EMBED_MODEL)
    else:
        return SentenceTransformerEmbedder(EMBED_MODEL)

def create_context(directory: pathlib.Path) -> coco.ContextProvider:
    """
    Similar to CocoIndex lifespan found in https://cocoindex.io/docs/examples/index-codebase/,
    but this implementation is codebase-specific, so it has to pass the context to establish the enviorment.
    Implemented with ContextProvider in  https://github.com/cocoindex-io/cocoindex/blob/f7078f01/python/cocoindex/_internal/context_keys.py

    We use ContextProvider instead of EnvironmentBuilder to store
    and provide the resources required by the indexing funtion to work for each codebase.
    This allows every codebase to have its own LanceDB connection.
    """
    conn = lancedb.connect_async(directory / "lancedb")

    context = coco.ContextProvider()
    context.provide(LANCE_DB, asyncio.run(conn))
    context.provide(EMBEDDER, embedder())

    return context

@coco.fn(memo=True) 
async def _index_file(file, table, root: pathlib.Path) -> None:
    """
    Here we handle the indexing of an induvidual source code file.
    
    The function reads a file, splits its contents into smaller cunks, generate embeddings
    for each chunk, and then stores them in their LanceDB 
    """

    #Read the file, and skip file if python cannot decode it
    try:
        text = await file.read_text()
    except UnicodeDecodeError:
        return

    #Converts the absolute file path into relative one
    path = pathlib.Path(file.file_path.resolve()).relative_to(root).as_posix()

    #Split the contents of a file into chunks
    chunks = _splitter.split(
        text, chunk_size=1000, min_chunk_size=300, chunk_overlap=200,
        language=detect_code_language(filename=path),
    )

    #Retreive the embedding model initialized in coco_lifespan
    model = coco.use_context(EMBEDDER) 

    #Create and store every code chunk embedding in the table using CodeEmbedding schema
    for i, chunk in enumerate(chunks):
        table.declare_row(row=CodeEmbedding(
            id=f"{path}#{i}",
            filename=path,
            code=chunk.text,
            start_line=chunk.start.line,
            end_line=chunk.end.line,
            embedding=await model.embed(f"{path}\n{chunk.text}"), #Embedd the code chunk and store it
        ))


@coco.fn 
async def _index_codebase(codebase: pathlib.Path) -> None:
    """
    With this function begins the indexing pipeline of a codebase.
    It begins by creating a table used as the destination to stor all indexed code embeddings
    Each record will be identified with a unique "id"
    
    We then walk through the codebase's directories and find its different files
    Some file types are excluded based on the EXCLUDE contraint
    
    We will then processes each induvidual file returned by walk_dir() with the _index_file() function
    and mount each embedded code section to the table
    """
    table = await lancedb.mount_table_target(
        LANCE_DB,
        table_name=TABLE_NAME,
        table_schema=await lancedb.TableSchema.from_class(CodeEmbedding, primary_key=["id"]),
    )

    files = localfs.walk_dir(
        codebase,
        recursive=True,
        path_matcher=PatternFilePathMatcher(included_patterns=INCLUDE, excluded_patterns=EXCLUDE), #Here we decide which files to include/exclude
    )

    await coco.mount_each(_index_file, files.items(), table, codebase)


def _app(codebase: pathlib.Path) -> coco.App:
    directory = index_dir(codebase) #Decides where index dir should be located
    directory.mkdir(parents=True, exist_ok=True) #Create index dir if it does not exist

    context = create_context(directory)
    
    env = coco.Environment(
        coco.Settings(db_path=directory / "cocoindex.db"), #Provide q database path
        name=f"ticketgen_{directory.name}", #name the enviorment
        context_provider=context,
    )

    config = coco.AppConfig(name="ticketgen_code", environment=env)

    app = coco.App(
        config,
        _index_codebase,
        codebase,
    )

    return app


def index_codebase(codebase: str):
    """Index the codebase using cocoindex. Also checks if codebase is available"""
    root = pathlib.Path(codebase).resolve()

    print(f"\nIndexing codebase: {root}")

    if not root.is_dir():
        raise NotADirectoryError(f"Codebase does not exist: {root}")

    _app(root).update_blocking()