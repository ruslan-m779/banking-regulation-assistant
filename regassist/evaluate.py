"""Measure the assistant on the test set.

python -m regassist.evaluate             compare the search methods (free, runs locally)
python -m regassist.evaluate --answers   also run the language model on every question
"""
import argparse
import json

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.documents import Document

from .answer import Result, build_chain, load_model
from .documents import ROOT, load_chunks
from .retrieval import METHODS, LocalEmbeddings, RegulationRetriever, SearchIndex

QUESTIONS = ROOT / "evaluation" / "questions.jsonl"
RESULTS = ROOT / "evaluation" / "results"


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]


def first_correct_rank(docs: list[Document], question: dict) -> int | None:
    """Position of the first chunk from a page that contains the answer."""
    for rank, doc in enumerate(docs, start=1):
        if doc.metadata["source"] == question["source"] and doc.metadata["page"] in question["pages"]:
            return rank
    return None


def retrieval_table(index: SearchIndex, questions: list[dict], k: int = 6) -> pd.DataFrame:
    rows = []
    for q in questions:
        if q["answerable"]:
            for method in METHODS:
                rank = first_correct_rank(index.search(q["question"], method, k), q)
                rows.append({"id": q["id"], "question": q["question"], "method": method, "rank": rank})
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    rank = pd.to_numeric(table["rank"])
    scores = pd.DataFrame(
        {"method": table["method"], "hit@1": rank == 1, "hit@3": rank <= 3, "hit@6": rank <= 6,
         "MRR": (1 / rank).fillna(0.0)}
    )
    return scores.groupby("method").mean().reindex(METHODS)


def answer_table(index: SearchIndex, questions: list[dict]) -> pd.DataFrame:
    chain = build_chain(RegulationRetriever(index=index), load_model())
    rows = []
    for q in questions:
        try:
            r = chain.invoke(q["question"])
        except OutputParserException:
            r = Result(answerable=False, answer="FAILED: no valid structure", citations=[], excerpts=[])
        rows.append(
            {"id": q["id"], "question": q["question"], "expected_answerable": q["answerable"],
             "answerable": r.answerable, "trusted": r.trusted, "citations": len(r.citations),
             "verified": sum(c.verified for c in r.citations), "expected": q["expected"], "answer": r.answer}
        )
        print(f"{q['id']}: {'answered' if r.answerable else 'declined'}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", action="store_true", help="also run the language model (slow)")
    args = parser.parse_args()

    questions = load_questions()
    index = SearchIndex(load_chunks(), LocalEmbeddings())
    RESULTS.mkdir(parents=True, exist_ok=True)

    table = retrieval_table(index, questions)
    table.to_csv(RESULTS / "retrieval.csv", index=False)
    print(summarise(table).round(2).to_string())

    if args.answers:
        answers = answer_table(index, questions)
        answers.to_csv(RESULTS / "answers.csv", index=False)
        correct = (answers["answerable"] == answers["expected_answerable"]).mean()
        print(f"\nAnswered or declined correctly: {correct:.0%}")
        print(f"Failed to return a valid structure: {answers['answer'].str.startswith('FAILED').sum()}")
        print(f"Answers with every quote verified: {answers['trusted'].sum()} of {answers['answerable'].sum()}")
        print(f"Quotes found word for word: {answers['verified'].sum()} of {answers['citations'].sum()}")
        print("Compare the 'answer' and 'expected' columns in answers.csv by hand.")


if __name__ == "__main__":
    main()
