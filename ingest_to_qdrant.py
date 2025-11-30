#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from tqdm import tqdm  # ★ 追加

from chunking import chunk_text  # tokenベースのchunk_textを想定

load_dotenv()

# ===== 設定 =====
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "stardew_wiki"
TXT_DIR = Path("data_txt")

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536  # text-embedding-3-small のベクトル次元

BATCH_SIZE = 32  # embedding API に投げるバッチサイズ


# OpenAI クライアント（環境変数 OPENAI_API_KEY 必須）
openai_client = OpenAI()


def create_or_replace_collection(client: QdrantClient, dim: int = EMBEDDING_DIM) -> None:
    """
    既存のコレクションがあれば削除し、新しく作成する。
    """
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"[INFO] Collection '{COLLECTION_NAME}' already exists. Deleting...")
        client.delete_collection(collection_name=COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=qm.VectorParams(
            size=dim,
            distance=qm.Distance.COSINE,
        ),
    )
    print(f"[OK] Collection '{COLLECTION_NAME}' created fresh.")


def create_collection_if_not_exists(client: QdrantClient, dim: int = EMBEDDING_DIM) -> None:
    """
    Qdrantにコレクションがなければ作成（既にあれば何もしない）。
    ※ 今は使っていないが、念のため残しておく。
    """
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"[INFO] Collection '{COLLECTION_NAME}' already exists.")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=qm.VectorParams(
            size=dim,
            distance=qm.Distance.COSINE,
        ),
    )
    print(f"[OK] Collection '{COLLECTION_NAME}' created.")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    テキストのリストを embedding ベクトルのリストに変換。
    """
    if not texts:
        return []

    resp = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [d.embedding for d in resp.data]


def ingest_txt_files() -> None:
    """
    data_txt/*.txt を読み込み:
      - チャンク化
      - embedding 生成
      - Qdrant に upsert
    まで行う。
    """
    client = QdrantClient(url=QDRANT_URL)
    create_or_replace_collection(client)

    txt_files = sorted(TXT_DIR.glob("*.txt"))
    if not txt_files:
        print(f"[WARN] No txt files in {TXT_DIR}")
        return

    print(f"[INFO] Found {len(txt_files)} txt files.")

    point_id = 0
    batch_texts: List[str] = []
    batch_payloads: List[Dict[str, Any]] = []
    batch_ids: List[int] = []

    # ★ ファイル全体の進捗バー
    for file_idx, txt_path in enumerate(
        tqdm(txt_files, desc="Processing files", unit="file"), start=1
    ):
        raw = txt_path.read_text(encoding="utf-8")

        # tokenベースのチャンク化を想定
        chunks = chunk_text(raw, max_tokens=2000, overlap_tokens=200)

        # ★ 各ファイル内のチャンク進捗バー（画面をうるさくしないよう leave=False）
        for chunk_idx, chunk in enumerate(
            tqdm(
                chunks,
                desc=f"Chunks of {txt_path.name}",
                unit="chunk",
                leave=False,
            )
        ):
            point_id += 1
            batch_ids.append(point_id)
            batch_texts.append(chunk)
            batch_payloads.append(
                {
                    "source_file": txt_path.name,
                    "page_index": file_idx,
                    "chunk_index": chunk_idx,
                    "chunk_text": chunk,  # ← 検索時にそのまま使えるように入れておく
                }
            )

            # バッチが溜まったらまとめて embedding → upsert
            if len(batch_texts) >= BATCH_SIZE:
                embeddings = embed_texts(batch_texts)

                client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=qm.Batch(
                        ids=batch_ids,
                        vectors=embeddings,
                        payloads=batch_payloads,
                    ),
                )
                # print だとバーが崩れるので tqdm.write を使う
                tqdm.write(f"[OK] Upserted {len(batch_texts)} points (up to file {file_idx}).")

                batch_texts.clear()
                batch_payloads.clear()
                batch_ids.clear()

        tqdm.write(f"[INFO] Processed {txt_path.name} (chunks={len(chunks)})")

    # 端数バッチを flush
    if batch_texts:
        embeddings = embed_texts(batch_texts)
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=qm.Batch(
                ids=batch_ids,
                vectors=embeddings,
                payloads=batch_payloads,
            ),
        )
        tqdm.write(f"[OK] Upserted last {len(batch_texts)} points.")

    print("[DONE] Ingestion finished.")


if __name__ == "__main__":
    ingest_txt_files()
