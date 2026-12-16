"""Ask HealthRAG a question from the command line.

Run from the project root:
    python -m app.generation.ask "What does a positive Babinski sign with muscle atrophy suggest?"
"""
import argparse
import logging

from app.generation.generator import AnswerGenerator, answer_question
from app.retrieval.retriever import HybridRetriever


def main():
    parser = argparse.ArgumentParser(description="Ask HealthRAG a medical question")
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--k", type=int, default=5, choices=range(1, 11), metavar="1-10", help="passages to retrieve (default 5)")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("the question is empty")

    logging.disable(logging.INFO)  # keep the output readable
    retriever = HybridRetriever()
    generator = AnswerGenerator()

    result = answer_question(retriever, generator, args.question, k=args.k)

    print(f"\nQuestion: {result['question']}\n")
    if result["error"]:
        print(f"Answer: (not available) {result['error']}\n")
    else:
        print(f"Answer ({result['model']}):\n{result['answer']}\n")
        if result["check"] and result["check"]["unsupported"]:
            print("Please compare with the source, the cited passage may not support:")
            for sentence in result["check"]["unsupported"]:
                print(f" ! {sentence}")
            print()

    print("Sources:")
    for s in result["sources"]:
        mark = "*" if s["number"] in result["cited"] else " "
        print(f" {mark}[{s['number']}] {s['source']}")
    if result["cited"]:
        print("\n* = cited in the answer")


if __name__ == "__main__":
    main()
