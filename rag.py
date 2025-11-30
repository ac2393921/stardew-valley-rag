# rag.py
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
    質問文から Qdrant を検索して、上位 k 件のチャンクとメタ情報を返す。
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


def answer_with_rag(question: str, k: int = 5) -> str:
    """
    Stardew Wiki の内容を使って質問に回答する。
    """
    hits = search_stardew(question, k=k)

    # コンテキストをまとめる
    context_blocks = []
    for i, h in enumerate(hits, start=1):
        context_blocks.append(
            f"[DOC {i}] (score={h['score']:.3f}, source={h['source_file']})\n"
            f"{h['chunk_text']}\n"
        )
    context = "\n\n".join(context_blocks)

    system_prompt = """\
あなたはゲーム「Stardew Valley（スターデューバレー）」の攻略Wikiアシスタントです。
必ず、与えられたコンテキストの範囲で答えてください。
わからない場合は、無理に推測せず「その情報は手元のデータにはありません」と答えてください。
"""

    user_prompt = f"""\
# 質問
{question}

# 参考コンテキスト
{context}

# 指示
- 上のコンテキストから答えを探してください。
- 日本語で、プレイヤーが理解しやすいように説明してください。
- 必要であれば、どの DOC を参照したか（例: DOC 1, DOC 2）も文中で軽く触れてください。
"""

    resp = openai_client.chat.completions.create(
        model="gpt-4.1-mini",  # 好きなモデルに変えてOK
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    return resp.choices[0].message.content
