from qdrant_client import QdrantClient
from qdrant_client.http import models as qm  # 使わなくてもOKだが残してもよし
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "stardew_wiki"

openai_client = OpenAI()
qdrant = QdrantClient(url=QDRANT_URL)

query = "春におすすめの作物は？"

# ① 質問を embedding にする
emb = openai_client.embeddings.create(
    model="text-embedding-3-small",
    input=[query],
).data[0].embedding

# ② Qdrant にクエリ（query にベクトルをそのまま渡す）
result = qdrant.query_points(
    collection_name=COLLECTION_NAME,
    query=emb,
    limit=5,
    with_payload=True,
)

# ③ 結果を表示
for point in result.points:
    payload = point.payload or {}
    print("====")
    print("score:", point.score)
    print("source:", payload.get("source_file"))
    text = payload.get("chunk_text", "")
    print("text:", (text[:120] + "…") if len(text) > 120 else text)
