# agent_dspy.py
import dspy
from typing import List

from dotenv import load_dotenv
from tools import search_stardew

load_dotenv()

# LLM 設定（お好みで）
lm = dspy.LM('openai/gpt-4o-mini')
dspy.configure(lm=lm)


class StardewRAGSignature(dspy.Signature):
    """Stardew Valley の質問に、コンテキストを使って答える。"""

    question: str = dspy.InputField(
        desc="プレイヤーからの質問（Stardew Valley 関連）"
    )
    context: str = dspy.InputField(
        desc="Stardew Wiki から取得した関連テキストの集合"
    )
    answer: str = dspy.OutputField(
        desc="質問に対する日本語の答え"
    )


class StardewRAGAgent(dspy.Module):
    """
    - search_stardew ツールで Qdrant 検索
    - その結果をコンテキストにして LLM に回答させる
    """

    def __init__(self, k: int = 6):
        super().__init__()
        self.k = k
        self.qa = dspy.Predict(StardewRAGSignature)

    def forward(self, question: str) -> dspy.Prediction:
        # 1. ツール呼び出し（Qdrant 検索）
        hits = search_stardew(question, k=self.k)

        # 2. コンテキストをまとめる
        context_blocks: List[str] = []
        for i, h in enumerate(hits, start=1):
            block = (
                f"[DOC {i}] (score={h['score']:.3f}, source={h['source_file']})\n"
                f"{h['chunk_text']}"
            )
            context_blocks.append(block)
        context = "\n\n".join(context_blocks)

        # 3. LLM に「コンテキスト＋質問」を渡して回答させる
        pred = self.qa(question=question, context=context)

        # 4. ついでに context も返しておくと、外からも参照できて便利
        return dspy.Prediction(
            answer=pred.answer,
            context=context,
        )
