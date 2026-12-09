"""Ask HealthRAG a question from the command line.

Run from the project root:
    python -m src.generation.ask "What does a positive Babinski sign with muscle atrophy suggest?"
"""
import argparse
import logging

from src.generation.generator import AnswerGenerator, answer_question
from src.retrieval.retriever import HybridRetriever


def main():
    parser = argparse.ArgumentParser(description="Ask HealthRAG a medical question")
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--k", type=int, default=5, help="passages to retrieve (default 5)")
    args = parser.parse_args()

    logging.disable(logging.INFO)  # keep the output readable
    retriever = HybridRetriever()
    generator = AnswerGenerator()

    result = answer_question(retriever, generator, args.question, k=args.k)

    print(f"\nQuestion: {result['question']}\n")
    if result["error"]:
        print(f"Answer: (not available) {result['error']}\n")
    else:
        print(f"Answer ({result['model']}):\n{result['answer']}\n")

    print("Sources:")
    for s in result["sources"]:
        mark = "*" if s["number"] in result["cited"] else " "
        print(f" {mark}[{s['number']}] {s['source']}")
    if result["cited"]:
        print("\n* = cited in the answer")


if __name__ == "__main__":
    main()
