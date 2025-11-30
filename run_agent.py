# run_agent.py
from agent_dspy import StardewRAGAgent

def main():
    agent = StardewRAGAgent(k=8)

    print("Stardew Valley RAG エージェント（終了: 空行で Enter）")
    while True:
        q = input("\nQ> ").strip()
        if not q:
            break

        pred = agent(question=q)
        print("\n--- Answer ---")
        print(pred.answer)

        # デバッグ用に context も見たいとき
        # print("\n--- Context ---")
        # print(pred.context)

    print("bye!")

if __name__ == "__main__":
    main()
