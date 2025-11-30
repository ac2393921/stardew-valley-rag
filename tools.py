# tools.py
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

load_dotenv()

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "stardew_wiki"

openai_client = OpenAI()
qdrant_client = QdrantClient(url=QDRANT_URL)


def embed_query(text: str) -> List[float]:
    resp = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=[text],
    )
    return resp.data[0].embedding


def search_stardew(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Stardew Wiki (Qdrant) から質問に関連するチャンクを k 件返すツール。
    """
    vec = embed_query(query)

    result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        limit=k,
        with_payload=True,
    )

    hits: List[Dict[str, Any]] = []
    for p in result.points:
        payload = p.payload or {}
        hits.append(
            {
                "score": p.score,
                "source_file": payload.get("source_file"),
                "chunk_text": payload.get("chunk_text", ""),
            }
        )
    return hits
