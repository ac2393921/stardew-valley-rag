# run_rag.py
from rag import answer_with_rag

if __name__ == "__main__":
    # q = "春の1年目にやっておくと良いことを教えて"
    # q = "春の1年目に買っておくといい種はなんでしょうか？"
    # q = "いちごの種が買えるのはいつですか？"
    # q = "いちごはいくらで買えますか？"
    # q = "いちごはいくらで売れますか？"
    q = "メロンが好きな住人は？"
    answer = answer_with_rag(q, k=8)
    print("Q:", q)
    print("A:", answer)
