"""Evaluate saved Revy answers with the current Ragas collections metrics API.

Usage: python scripts/evaluate_rag.py --dataset eval/sample_ragas.json
Each JSON row needs question, answer, and contexts (a list of retrieved text snippets).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="JSON file containing evaluation rows")
    args = parser.parse_args()
    try:
        from langchain_groq import ChatGroq
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness

        from revy.config import settings
        from revy.knowledge_base import LocalFastEmbed
    except ImportError as exc:
        raise SystemExit("Install optional evaluation dependencies: pip install -r requirements-dev.txt") from exc

    if not settings.groq_api_key:
        raise SystemExit("Set GROQ_API_KEY in .env before running Ragas evaluation.")

    rows = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise SystemExit("The dataset must be a non-empty JSON array.")
    for index, row in enumerate(rows):
        missing = {"question", "answer", "contexts"} - set(row)
        if missing:
            raise SystemExit(f"Row {index} is missing keys: {sorted(missing)}")
        if not isinstance(row["contexts"], list):
            raise SystemExit(f"Row {index}: contexts must be a JSON array of text snippets.")

    evaluator_llm = LangchainLLMWrapper(
        ChatGroq(api_key=settings.groq_api_key, model=settings.chat_model, temperature=0)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(LocalFastEmbed())
    faithfulness = Faithfulness(llm=evaluator_llm)
    answer_relevancy = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)

    async def score_all() -> list[dict[str, float | str]]:
        results: list[dict[str, float | str]] = []
        for row in rows:
            faith = await faithfulness.ascore(
                user_input=row["question"],
                response=row["answer"],
                retrieved_contexts=row["contexts"],
            )
            relevance = await answer_relevancy.ascore(
                user_input=row["question"],
                response=row["answer"],
            )
            results.append(
                {
                    "question": row["question"],
                    "faithfulness": float(faith.value),
                    "answer_relevancy": float(relevance.value),
                }
            )
        return results

    scores = asyncio.run(score_all())
    for index, row in enumerate(scores, 1):
        print(
            f"{index}. faithfulness={row['faithfulness']:.3f} "
            f"answer_relevancy={row['answer_relevancy']:.3f}"
        )
    print(
        "Average: "
        f"faithfulness={sum(float(row['faithfulness']) for row in scores) / len(scores):.3f}, "
        f"answer_relevancy={sum(float(row['answer_relevancy']) for row in scores) / len(scores):.3f}"
    )


if __name__ == "__main__":
    main()
