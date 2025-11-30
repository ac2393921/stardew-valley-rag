import tiktoken

# エンコーダは一度だけ作る（ここが一番効く）
ENCODER = tiktoken.get_encoding("cl100k_base")

def chunk_text(text: str, max_tokens: int = 2000, overlap_tokens: int = 200):
    """
    text を token ベースで分割する。
    - max_tokens 以下になるように必ず分割
    - チャンク間に overlap_tokens 分だけ重なりを持たせる
    """
    tokens = ENCODER.encode(text)
    total = len(tokens)

    # 全体が十分小さいならそのまま返す
    if total <= max_tokens:
        return [text]

    step = max_tokens - overlap_tokens
    if step <= 0:
        raise ValueError("max_tokens must be > overlap_tokens")

    chunks = []

    # 0, step, 2*step, ... という刻みで start を動かす
    for start in range(0, total, step):
        end = start + max_tokens
        if end > total:
            end = total
        chunk_tokens = tokens[start:end]
        chunk = ENCODER.decode(chunk_tokens)
        chunks.append(chunk)
        if end == total:
            break

    return chunks
