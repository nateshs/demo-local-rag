"""
query.py
--------
Interactive CLI for your personal RAG system.
Connects your local LLM (Mistral 7B via MLX) to your ChromaDB data.

Usage:
    python query.py
    python query.py --model mlx-community/Llama-3.2-3B-Instruct-4bit
    python query.py --collection emails --top-k 3
"""

import argparse
from rag_engine import answer, stats, retrieve

def load_llm(model_id: str):
    """Load local LLM via MLX."""
    try:
        from mlx_lm import load, generate
    except ImportError:
        print("mlx-lm not installed. Run: pip install mlx-lm")
        return None, None

    print(f"Loading LLM: {model_id}")
    model, tokenizer = load(model_id)
    print("LLM ready.\n")
    return model, tokenizer


def make_llm_fn(model, tokenizer, max_tokens: int = 400):
    """Create a callable LLM function for the RAG pipeline."""
    from mlx_lm import generate

    def llm_fn(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return generate(
            model, tokenizer,
            prompt=formatted,
            max_tokens=max_tokens,
            verbose=False
        )
    return llm_fn


def interactive_loop(llm_fn, collections, top_k, min_similarity):
    """Main interactive query loop."""
    print("="*55)
    print("Personal AI — powered by local LLM + RAG")
    print("Your data never leaves this Mac.")
    print("="*55)
    stats()
    print("Type your question. Commands: /stats /quit /sources on|off\n")

    show_sources = True

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        # Commands
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Goodbye.")
            break
        elif user_input.lower() == "/stats":
            stats()
            continue
        elif user_input.lower() == "/sources on":
            show_sources = True
            print("Sources: ON\n")
            continue
        elif user_input.lower() == "/sources off":
            show_sources = False
            print("Sources: OFF\n")
            continue
        elif user_input.lower().startswith("/"):
            print("Commands: /stats  /quit  /sources on|off\n")
            continue

        # RAG query
        print("\nSearching your data...", flush=True)
        result = answer(
            question=user_input,
            llm_fn=llm_fn,
            collections=collections if collections else None,
            top_k=top_k,
            min_similarity=min_similarity
        )

        print(f"\nAssistant: {result['answer']}")

        if show_sources and result["sources"]:
            print("\nSources used:")
            for s in result["sources"]:
                print(f"  [{s['similarity']}] {s['source']} — {s['preview']}")

        print()


def main():
    parser = argparse.ArgumentParser(
        description="Query your personal RAG system"
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        help="HuggingFace model ID to use"
    )
    parser.add_argument(
        "--collection",
        nargs="*",
        help="Which collections to search (default: all)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5)"
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.25,
        help="Minimum relevance score 0-1 (default: 0.25)"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM — show raw retrieved context only"
    )
    args = parser.parse_args()

    if args.no_llm:
        llm_fn = None
    else:
        model, tokenizer = load_llm(args.model)
        if model is None:
            return
        llm_fn = make_llm_fn(model, tokenizer)

    interactive_loop(
        llm_fn=llm_fn,
        collections=args.collection,
        top_k=args.top_k,
        min_similarity=args.min_similarity
    )


if __name__ == "__main__":
    main()
