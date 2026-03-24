"""
rag_engine.py
-------------
Complete RAG (Retrieval Augmented Generation) pipeline.

Three phases:
    1. Index  — chunk documents, embed, store in ChromaDB
    2. Retrieve — embed query, find similar chunks
    3. Generate — feed retrieved context to local LLM

Run directly to see a demo:
    python rag_engine.py
"""

import json
import os
import chromadb
from sentence_transformers import SentenceTransformer
from typing import Optional, Callable


# ── Config ────────────────────────────────────────────────────────

DB_PATH = "./chromadb_data"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 300    # words per chunk
DEFAULT_OVERLAP = 50        # word overlap between chunks
DEFAULT_TOP_K = 5           # results to retrieve
DEFAULT_MIN_SIMILARITY = 0.25


# ── Shared resources (loaded once) ────────────────────────────────

print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)
db_client = chromadb.PersistentClient(path=DB_PATH)
print("Ready.")


# ══════════════════════════════════════════════════════════════════
# PHASE 1: INDEXING
# Convert raw documents into searchable vectors
# ══════════════════════════════════════════════════════════════════

def chunk_text(text: str,
               chunk_size: int = DEFAULT_CHUNK_SIZE,
               overlap: int = DEFAULT_OVERLAP) -> list[str]:
    """
    Split long text into overlapping chunks.

    Why overlap?
        Without overlap, a sentence split across a boundary
        loses context. Overlap ensures every idea appears
        fully in at least one chunk.

    Example (chunk_size=5, overlap=2):
        "the cat sat on the mat near the door"
        chunk 1: "the cat sat on the"
        chunk 2: "on the mat near the"   ← overlaps "on the"
        chunk 3: "near the door"
    """
    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap

    return chunks


def chunk_by_type(record: dict) -> list[str]:
    """
    Smart chunking based on document type.
    Different data types have different optimal chunk strategies.

    - emails: keep whole (usually short), split if long
    - transactions: always single record (very short)
    - calendar events: always single record
    - documents/PDFs: split by paragraph then by size
    """
    doc_type = record.get("type", "unknown")

    if doc_type == "email":
        subject = record.get("subject", "")
        sender = record.get("from", "")
        date = record.get("date", "")
        body = record.get("body", record.get("content", ""))
        text = f"Email from {sender} on {date}. Subject: {subject}. {body}"
        return chunk_text(text)

    elif doc_type == "transaction":
        # Transactions are tiny — always one chunk
        return [
            f"Transaction on {record.get('date', '')} | "
            f"{record.get('description', '')} | "
            f"Amount: {record.get('amount', '')} | "
            f"Category: {record.get('category', '')}"
        ]

    elif doc_type == "calendar_event":
        return [
            f"Event: {record.get('title', '')} | "
            f"Date: {record.get('start', '')} | "
            f"Location: {record.get('location', '')} | "
            f"{record.get('description', '')[:200]}"
        ]

    elif doc_type == "document":
        filename = record.get("filename", "unknown")
        content = record.get("content", "")
        text = f"Document '{filename}': {content}"
        return chunk_text(text, chunk_size=350)

    else:
        # Generic fallback
        return chunk_text(str(record)[:1000])


def index_records(records: list[dict],
                  collection_name: str,
                  batch_size: int = 50) -> int:
    """
    Phase 1: Index a list of records into ChromaDB.

    Steps:
        1. Chunk each record into pieces
        2. Embed all chunks (GPU-accelerated on your Mac)
        3. Store chunks + embeddings + metadata in ChromaDB

    Args:
        records:         list of dicts with 'id' and 'type' fields
        collection_name: which ChromaDB collection to store in
        batch_size:      how many chunks to embed at once

    Returns:
        total number of chunks indexed
    """
    collection = db_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    all_chunks, all_ids, all_metadata = [], [], []

    for record in records:
        chunks = chunk_by_type(record)
        for j, chunk in enumerate(chunks):
            chunk_id = f"{record['id']}_chunk_{j}"
            all_chunks.append(chunk)
            all_ids.append(chunk_id)
            all_metadata.append({
                "source": collection_name,
                "record_id": record["id"],
                "type": record.get("type", "unknown"),
                "date": str(record.get("date", "")),
            })

    # Embed in batches (prevents memory issues on large datasets)
    total_indexed = 0
    for i in range(0, len(all_chunks), batch_size):
        batch_chunks = all_chunks[i:i + batch_size]
        batch_ids = all_ids[i:i + batch_size]
        batch_meta = all_metadata[i:i + batch_size]

        embeddings = embedder.encode(
            batch_chunks,
            batch_size=32,
            show_progress_bar=False
        ).tolist()

        try:
            collection.upsert(          # upsert handles re-indexing
                documents=batch_chunks,
                embeddings=embeddings,
                metadatas=batch_meta,
                ids=batch_ids
            )
            total_indexed += len(batch_chunks)
        except Exception as e:
            print(f"  Batch error: {e}")

    print(f"[INDEX] Indexed {total_indexed} chunks into '{collection_name}'")
    return total_indexed


def index_jsonl(jsonl_path: str,
                collection_name: str,
                batch_size: int = 50) -> int:
    """
    Index a JSONL file (one JSON object per line).
    This is the main entry point for indexing your personal data.

    Expected format:
        {"id": "email_1", "type": "email", "subject": "...", "body": "..."}
        {"id": "txn_1", "type": "transaction", "amount": "...", ...}
    """
    if not os.path.exists(jsonl_path):
        print(f"[INDEX] File not found: {jsonl_path}")
        return 0

    records = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"  Skipping bad line: {e}")

    print(f"[INDEX] Loaded {len(records)} records from {jsonl_path}")
    return index_records(records, collection_name, batch_size)


# ══════════════════════════════════════════════════════════════════
# PHASE 2: RETRIEVAL
# Find the most relevant chunks for a given query
# ══════════════════════════════════════════════════════════════════

def retrieve(query: str,
             collections: Optional[list[str]] = None,
             top_k: int = DEFAULT_TOP_K,
             min_similarity: float = DEFAULT_MIN_SIMILARITY,
             filter_dict: Optional[dict] = None) -> list[dict]:
    """
    Phase 2: Retrieve the most relevant chunks for a query.

    How it works:
        1. Convert query to a vector using the same embedding model
        2. Compare query vector to all stored vectors (cosine similarity)
        3. Return the top_k most similar chunks above min_similarity

    Args:
        query:          natural language question
        collections:    which collections to search (None = all)
        top_k:          max results to return per collection
        min_similarity: minimum relevance score (0-1)
                        0.0 = everything, 0.5 = strong match only
        filter_dict:    metadata filter to narrow search scope
                        e.g. {"type": {"$eq": "email"}}

    Returns:
        list of {content, source, metadata, similarity} sorted by relevance
    """
    # Discover available collections if not specified
    if collections is None:
        all_cols = db_client.list_collections()
        collections = [c.name for c in all_cols]

    if not collections:
        print("[RETRIEVE] No collections found")
        return []

    query_vector = embedder.encode([query])[0].tolist()
    all_results = []

    for col_name in collections:
        try:
            col = db_client.get_collection(col_name)
            if col.count() == 0:
                continue

            kwargs = {
                "query_embeddings": [query_vector],
                "n_results": min(top_k, col.count()),
                "include": ["documents", "metadatas", "distances"]
            }
            if filter_dict:
                kwargs["where"] = filter_dict

            results = col.query(**kwargs)

            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                similarity = round(1 - dist / 2, 3)
                if similarity >= min_similarity:
                    all_results.append({
                        "content": doc,
                        "source": col_name,
                        "metadata": meta,
                        "similarity": similarity
                    })

        except Exception as e:
            print(f"  Error searching '{col_name}': {e}")

    # Sort by similarity across all collections
    all_results.sort(key=lambda x: x["similarity"], reverse=True)
    top_results = all_results[:top_k]

    print(f"[RETRIEVE] '{query[:50]}' → "
          f"{len(top_results)} results from {collections}")
    return top_results


def build_context(results: list[dict]) -> str:
    """
    Format retrieved chunks into a context string for the LLM.
    This is what gets injected into the prompt.
    """
    if not results:
        return "No relevant information found in your personal data."

    lines = []
    for r in results:
        source = r["source"].upper()
        sim = r["similarity"]
        content = r["content"]
        date = r["metadata"].get("date", "")
        date_str = f" | {date}" if date else ""
        lines.append(f"[{source}{date_str} | relevance: {sim}]\n{content}")

    return "\n\n---\n\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# PHASE 3: GENERATION
# Use retrieved context to generate a grounded answer
# ══════════════════════════════════════════════════════════════════

def build_prompt(question: str, context: str) -> str:
    """
    Build the full prompt that goes to the LLM.
    The context (retrieved chunks) is injected here.
    """
    return f"""You are a personal assistant with access to the user's private data.

Answer the question using ONLY the context provided below.
- If the answer is in the context, be specific: use exact dates, amounts, names.
- If the context does not contain the answer, say: "I couldn't find that in your data."
- Never invent or guess information not present in the context.
- Cite which source (EMAIL, FINANCE, CALENDAR, DOCUMENTS) your answer comes from.

CONTEXT FROM YOUR PERSONAL DATA:
{context}

QUESTION: {question}

ANSWER:"""


def answer(question: str,
           llm_fn: Optional[Callable] = None,
           collections: Optional[list[str]] = None,
           top_k: int = DEFAULT_TOP_K,
           min_similarity: float = DEFAULT_MIN_SIMILARITY) -> dict:
    """
    Full RAG pipeline: retrieve → build context → generate answer.

    Args:
        question:       your natural language question
        llm_fn:         function that takes a prompt string and returns text
                        if None, returns context only (useful for testing)
        collections:    which data sources to search
        top_k:          number of chunks to retrieve
        min_similarity: minimum relevance threshold

    Returns:
        {
            "answer":   the generated answer (or context if no llm_fn),
            "context":  the raw retrieved context,
            "sources":  list of sources used with similarity scores
        }
    """
    # Phase 2: Retrieve
    results = retrieve(
        query=question,
        collections=collections,
        top_k=top_k,
        min_similarity=min_similarity
    )
    context = build_context(results)

    # Phase 3: Generate
    if llm_fn:
        prompt = build_prompt(question, context)
        generated_answer = llm_fn(prompt)
    else:
        # No LLM provided — return raw context (useful for debugging)
        generated_answer = context

    return {
        "answer": generated_answer,
        "context": context,
        "sources": [
            {
                "source": r["source"],
                "similarity": r["similarity"],
                "preview": r["content"][:100] + "..."
            }
            for r in results
        ]
    }


# ── Collection stats ──────────────────────────────────────────────

def stats() -> None:
    """Print stats for all collections — useful for monitoring."""
    print("\nYour knowledge base:")
    cols = db_client.list_collections()
    if not cols:
        print("  No collections indexed yet.")
        return
    for col_info in cols:
        col = db_client.get_collection(col_info.name)
        print(f"  {col_info.name:20s}: {col.count():,} chunks")
    print()


# ── Demo ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import chromadb as _chromadb

    print("\n" + "="*55)
    print("RAG Engine Demo")
    print("="*55)

    # ── Clean start ───────────────────────────────────
    try:
        db_client.delete_collection("demo_data")
    except Exception:
        pass

    # ── Phase 1: Index sample data ────────────────────
    print("\n--- PHASE 1: INDEXING ---")
    sample_records = [
        {
            "id": "email_1", "type": "email",
            "from": "landlord@property.com",
            "subject": "Lease Renewal - Unit 4B",
            "date": "2026-03-02",
            "body": "Your lease renews May 1st at $2450/month. Up from $2300. Please confirm by April 1st or we will assume you are not renewing."
        },
        {
            "id": "email_2", "type": "email",
            "from": "boss@company.com",
            "subject": "Q1 Report Due",
            "date": "2026-03-10",
            "body": "Please submit your Q1 report by Friday end of day. The board meeting is Monday."
        },
        {
            "id": "txn_1", "type": "transaction",
            "date": "2026-03-10",
            "description": "Netflix subscription",
            "amount": "-15.99",
            "category": "Entertainment"
        },
        {
            "id": "txn_2", "type": "transaction",
            "date": "2026-03-12",
            "description": "Whole Foods Market",
            "amount": "-87.43",
            "category": "Groceries"
        },
        {
            "id": "txn_3", "type": "transaction",
            "date": "2026-03-01",
            "description": "Rent payment - Unit 4B",
            "amount": "-2300.00",
            "category": "Housing"
        },
        {
            "id": "cal_1", "type": "calendar_event",
            "title": "Dentist appointment",
            "start": "2026-03-20 14:00",
            "location": "Downtown Dental, 123 Main St",
            "description": "Annual checkup with Dr. Smith"
        },
    ]

    index_records(sample_records, "demo_data")
    stats()

    # ── Phase 2: Retrieve ─────────────────────────────
    print("\n--- PHASE 2: RETRIEVAL ---")
    queries = [
        "anything about my apartment or rent?",
        "when is my dentist appointment?",
        "how much did I spend on subscriptions?",
    ]
    for q in queries:
        print(f"\nQuery: '{q}'")
        results = retrieve(q, collections=["demo_data"], top_k=2)
        for r in results:
            print(f"  [{r['similarity']}] {r['content'][:80]}...")

    # ── Phase 3: Full pipeline (no LLM for demo) ──────
    print("\n--- PHASE 3: FULL PIPELINE (context only, no LLM) ---")
    result = answer(
        "What is my rent going up to and when do I need to decide?",
        llm_fn=None,  # set to your LLM function to get a real answer
        collections=["demo_data"]
    )
    print(f"\nQuestion: What is my rent going up to?")
    print(f"\nRetrieved context:\n{result['context']}")
    print(f"\nSources used: {[s['source'] for s in result['sources']]}")

    print("\n--- HOW TO CONNECT YOUR LOCAL LLM ---")
    print("""
from mlx_lm import load, generate
from rag_engine import answer

model, tokenizer = load("mlx-community/Mistral-7B-Instruct-v0.3-4bit")

def my_llm(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=formatted,
                   max_tokens=300, verbose=False)

result = answer("What is my rent going up to?", llm_fn=my_llm)
print(result["answer"])
    """)
