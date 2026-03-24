"""
inspect_db.py
-------------
Debug and inspect your ChromaDB database.
Use this when you want to see what's stored, check indexing,
or verify your data looks correct.

Usage:
    python inspect_db.py                    # overview of all collections
    python inspect_db.py --collection emails
    python inspect_db.py --sqlite           # raw SQLite inspection
    python inspect_db.py --similarity "lease renewal" "apartment contract"
"""

import argparse
import chromadb
import os
import subprocess

DB_PATH = "./chromadb_data"


def overview():
    """Show all collections and their sizes."""
    client = chromadb.PersistentClient(path=DB_PATH)
    cols = client.list_collections()

    if not cols:
        print("No collections found. Run chroma_crud.py or rag_engine.py first.")
        return

    print(f"\nChromaDB at: {os.path.abspath(DB_PATH)}")
    print(f"{'Collection':<25} {'Chunks':>10}")
    print("-" * 37)
    for col_info in cols:
        col = client.get_collection(col_info.name)
        print(f"{col_info.name:<25} {col.count():>10,}")
    print()


def inspect_collection(name: str, limit: int = 10):
    """Show sample documents from a collection."""
    client = chromadb.PersistentClient(path=DB_PATH)

    try:
        col = client.get_collection(name)
    except Exception:
        print(f"Collection '{name}' not found.")
        overview()
        return

    print(f"\nCollection: '{name}' ({col.count()} chunks)")
    print("="*60)

    results = col.get(
        limit=limit,
        include=["documents", "metadatas", "embeddings"]
    )

    for i, doc_id in enumerate(results["ids"]):
        doc = results["documents"][i]
        meta = results["metadatas"][i]
        vec = results["embeddings"][i]
        print(f"\n[{i+1}] ID: {doc_id}")
        print(f"     Text: {doc[:120]}{'...' if len(doc)>120 else ''}")
        print(f"     Metadata: {meta}")
        print(f"     Vector dims: {len(vec)}, "
              f"first 5: [{', '.join(f'{v:.4f}' for v in vec[:5])}]")


def inspect_sqlite():
    """Open the raw SQLite database for low-level inspection."""
    sqlite_path = os.path.join(DB_PATH, "chroma.sqlite3")

    if not os.path.exists(sqlite_path):
        print(f"SQLite file not found at: {sqlite_path}")
        print("Run chroma_crud.py first to create some data.")
        return

    print(f"\nSQLite file: {sqlite_path}")
    print(f"Size: {os.path.getsize(sqlite_path) / 1024:.1f} KB")

    try:
        import sqlite3
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()

        print("\n--- Tables ---")
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        for t in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {t}")
            count = cursor.fetchone()[0]
            print(f"  {t:<45} {count:>6} rows")

        print("\n--- Collections ---")
        cursor.execute("SELECT id, name FROM collections")
        for row in cursor.fetchall():
            print(f"  {row[1]} (id: {row[0]})")

        print("\n--- Sample documents (embedding_metadata) ---")
        cursor.execute(
            "SELECT id, key, string_value FROM embedding_metadata "
            "WHERE key = 'chroma:document' LIMIT 5"
        )
        for row in cursor.fetchall():
            print(f"  [{row[0]}] {str(row[2])[:80]}...")

        conn.close()

    except ImportError:
        print("sqlite3 not available. Try: sqlite3", sqlite_path)


def test_similarity(text_a: str, text_b: str):
    """
    Test cosine similarity between two texts.
    Useful for understanding why certain searches do or don't match.

    Score guide:
        > 0.7  Very similar (nearly the same meaning)
        0.4-0.7 Related topics
        0.2-0.4 Loosely related
        < 0.2  Unrelated
    """
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer("all-MiniLM-L6-v2")
    vecs = model.encode([text_a, text_b])
    score = float(np.dot(vecs[0], vecs[1]) / (
        np.linalg.norm(vecs[0]) * np.linalg.norm(vecs[1])
    ))

    print(f"\nSimilarity test:")
    print(f"  A: '{text_a}'")
    print(f"  B: '{text_b}'")
    print(f"  Score: {score:.4f}")

    if score > 0.7:
        label = "Very similar"
    elif score > 0.4:
        label = "Related"
    elif score > 0.2:
        label = "Loosely related"
    else:
        label = "Unrelated"
    print(f"  Interpretation: {label}")


def main():
    parser = argparse.ArgumentParser(description="Inspect ChromaDB")
    parser.add_argument("--collection", help="Inspect a specific collection")
    parser.add_argument("--limit", type=int, default=10,
                        help="Max documents to show")
    parser.add_argument("--sqlite", action="store_true",
                        help="Show raw SQLite inspection")
    parser.add_argument("--similarity", nargs=2, metavar=("TEXT_A", "TEXT_B"),
                        help="Test similarity between two texts")
    args = parser.parse_args()

    if args.similarity:
        test_similarity(args.similarity[0], args.similarity[1])
    elif args.sqlite:
        inspect_sqlite()
    elif args.collection:
        inspect_collection(args.collection, args.limit)
    else:
        overview()


if __name__ == "__main__":
    main()
