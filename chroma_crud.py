"""
chroma_crud.py
--------------
Complete CRUD operations for ChromaDB with local embeddings.
Every operation you can do in a traditional database, done here
with a vector database.

Run directly to see a full demo:
    python chroma_crud.py
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import Optional
import json


# ── Setup ─────────────────────────────────────────────────────────

DB_PATH = "./chromadb_data"
COLLECTION_NAME = "personal_data"

# Load once, reuse everywhere
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=DB_PATH)


def get_collection(name: str = COLLECTION_NAME):
    """Get or create a collection with cosine similarity."""
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"}
    )


def embed(texts: list[str]) -> list[list[float]]:
    """Convert text to vectors using the local embedding model."""
    return embedder.encode(texts).tolist()


# ── CREATE ────────────────────────────────────────────────────────

def insert(
    documents: list[str],
    ids: list[str],
    metadatas: Optional[list[dict]] = None,
    collection_name: str = COLLECTION_NAME
) -> int:
    """
    INSERT documents into the collection.
    Equivalent to: INSERT INTO table (id, document, metadata) VALUES (...)

    Args:
        documents:  list of text strings to store
        ids:        unique ID for each document (you define these)
        metadatas:  optional list of dicts for filtering later
        collection_name: which collection to insert into

    Returns:
        number of documents inserted
    """
    col = get_collection(collection_name)

    # Generate embeddings locally
    embeddings = embed(documents)

    # Default metadata if none provided
    if metadatas is None:
        metadatas = [{} for _ in documents]

    col.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    print(f"[INSERT] Added {len(documents)} documents to '{collection_name}'")
    return len(documents)


def upsert(
    documents: list[str],
    ids: list[str],
    metadatas: Optional[list[dict]] = None,
    collection_name: str = COLLECTION_NAME
) -> int:
    """
    UPSERT documents — insert if new, update if ID already exists.
    Equivalent to: INSERT ... ON CONFLICT (id) DO UPDATE SET ...

    Use this instead of insert() when you're not sure if
    the document already exists.
    """
    col = get_collection(collection_name)
    embeddings = embed(documents)

    if metadatas is None:
        metadatas = [{} for _ in documents]

    col.upsert(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    print(f"[UPSERT] Upserted {len(documents)} documents into '{collection_name}'")
    return len(documents)


# ── READ ──────────────────────────────────────────────────────────

def get_by_id(
    ids: list[str],
    collection_name: str = COLLECTION_NAME
) -> list[dict]:
    """
    SELECT by ID.
    Equivalent to: SELECT * FROM table WHERE id IN (...)

    Returns list of {id, document, metadata} dicts.
    """
    col = get_collection(collection_name)
    results = col.get(
        ids=ids,
        include=["documents", "metadatas", "embeddings"]
    )

    rows = []
    for i, doc_id in enumerate(results["ids"]):
        rows.append({
            "id": doc_id,
            "document": results["documents"][i],
            "metadata": results["metadatas"][i],
            "vector_preview": results["embeddings"][i][:3]  # first 3 dims
        })

    print(f"[GET] Retrieved {len(rows)} documents by ID")
    return rows


def get_all(
    limit: int = 100,
    offset: int = 0,
    collection_name: str = COLLECTION_NAME
) -> list[dict]:
    """
    SELECT all documents with pagination.
    Equivalent to: SELECT * FROM table LIMIT n OFFSET m

    Args:
        limit:  max number of rows to return
        offset: skip this many rows (for pagination)
    """
    col = get_collection(collection_name)
    results = col.get(
        limit=limit,
        offset=offset,
        include=["documents", "metadatas"]
    )

    rows = []
    for i, doc_id in enumerate(results["ids"]):
        rows.append({
            "id": doc_id,
            "document": results["documents"][i],
            "metadata": results["metadatas"][i],
        })

    print(f"[GET ALL] Retrieved {len(rows)} documents "
          f"(limit={limit}, offset={offset})")
    return rows


def get_by_metadata(
    filter_dict: dict,
    collection_name: str = COLLECTION_NAME
) -> list[dict]:
    """
    SELECT with WHERE clause on metadata.
    Equivalent to: SELECT * FROM table WHERE type = 'email' AND source = 'gmail'

    ChromaDB filter operators:
        $eq    → equals           {"type": {"$eq": "email"}}
        $ne    → not equals       {"type": {"$ne": "transaction"}}
        $in    → in list          {"type": {"$in": ["email", "calendar"]}}
        $gt    → greater than     {"amount": {"$gt": 100}}
        $lt    → less than        {"amount": {"$lt": 50}}
        $and   → AND condition    {"$and": [{"type": "email"}, {"source": "gmail"}]}
        $or    → OR condition     {"$or": [{"type": "email"}, {"type": "calendar"}]}

    Example:
        get_by_metadata({"type": {"$eq": "email"}})
        get_by_metadata({"$and": [{"type": "email"}, {"source": "gmail"}]})
    """
    col = get_collection(collection_name)
    results = col.get(
        where=filter_dict,
        include=["documents", "metadatas"]
    )

    rows = []
    for i, doc_id in enumerate(results["ids"]):
        rows.append({
            "id": doc_id,
            "document": results["documents"][i],
            "metadata": results["metadatas"][i],
        })

    print(f"[FILTER] Found {len(rows)} documents matching {filter_dict}")
    return rows


def count(collection_name: str = COLLECTION_NAME) -> int:
    """
    SELECT COUNT(*) FROM collection.
    """
    col = get_collection(collection_name)
    n = col.count()
    print(f"[COUNT] '{collection_name}' has {n} documents")
    return n


# ── SEARCH (the superpower of vector DBs) ─────────────────────────

def search(
    query: str,
    top_k: int = 5,
    min_similarity: float = 0.25,
    filter_dict: Optional[dict] = None,
    collection_name: str = COLLECTION_NAME
) -> list[dict]:
    """
    Semantic similarity search — the core RAG operation.
    No SQL equivalent exists. This finds documents by MEANING.

    Args:
        query:          natural language question or phrase
        top_k:          number of results to return
        min_similarity: threshold 0-1, filter out weak matches
                        0.0 = return everything
                        0.25 = loose match (recommended default)
                        0.5 = strong match only
                        0.8 = very close match only
        filter_dict:    optionally combine with metadata filter
                        e.g. only search emails: {"type": {"$eq": "email"}}

    Returns:
        list of {document, metadata, similarity} sorted by relevance
    """
    col = get_collection(collection_name)

    if col.count() == 0:
        print("[SEARCH] Collection is empty")
        return []

    query_vector = embed([query])[0]

    kwargs = {
        "query_embeddings": [query_vector],
        "n_results": min(top_k, col.count()),
        "include": ["documents", "metadatas", "distances"]
    }
    if filter_dict:
        kwargs["where"] = filter_dict

    results = col.query(**kwargs)

    matches = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        # ChromaDB cosine distance: 0 = identical, 2 = opposite
        # Convert to similarity: 1 = identical, 0 = opposite
        similarity = round(1 - dist / 2, 3)

        if similarity >= min_similarity:
            matches.append({
                "document": doc,
                "metadata": meta,
                "similarity": similarity
            })

    print(f"[SEARCH] '{query[:50]}...' → {len(matches)} results "
          f"above {min_similarity} threshold")
    return matches


# ── UPDATE ────────────────────────────────────────────────────────

def update(
    doc_id: str,
    new_document: str,
    new_metadata: Optional[dict] = None,
    collection_name: str = COLLECTION_NAME
) -> bool:
    """
    UPDATE a document by ID.
    Equivalent to: UPDATE table SET document = ?, metadata = ? WHERE id = ?

    ChromaDB has no native UPDATE — this is the correct pattern:
    delete the old record, insert the new one with the same ID.
    Using upsert handles this cleanly.
    """
    col = get_collection(collection_name)

    # Check it exists first
    existing = col.get(ids=[doc_id])
    if not existing["ids"]:
        print(f"[UPDATE] ID '{doc_id}' not found")
        return False

    new_embedding = embed([new_document])

    if new_metadata is None:
        # Preserve existing metadata
        new_metadata = existing["metadatas"][0] if existing["metadatas"] else {}

    col.upsert(
        documents=[new_document],
        embeddings=new_embedding,
        metadatas=[new_metadata],
        ids=[doc_id]
    )

    print(f"[UPDATE] Updated document '{doc_id}'")
    return True


# ── DELETE ────────────────────────────────────────────────────────

def delete_by_id(
    ids: list[str],
    collection_name: str = COLLECTION_NAME
) -> int:
    """
    DELETE by ID.
    Equivalent to: DELETE FROM table WHERE id IN (...)
    """
    col = get_collection(collection_name)
    col.delete(ids=ids)
    print(f"[DELETE] Deleted {len(ids)} documents: {ids}")
    return len(ids)


def delete_by_metadata(
    filter_dict: dict,
    collection_name: str = COLLECTION_NAME
) -> None:
    """
    DELETE by metadata filter.
    Equivalent to: DELETE FROM table WHERE type = 'email'

    Warning: deletes ALL documents matching the filter.
    """
    col = get_collection(collection_name)
    col.delete(where=filter_dict)
    print(f"[DELETE] Deleted documents matching {filter_dict}")


def drop_collection(collection_name: str = COLLECTION_NAME) -> None:
    """
    DROP TABLE equivalent.
    Deletes the entire collection and all its data.
    """
    try:
        client.delete_collection(collection_name)
        print(f"[DROP] Collection '{collection_name}' dropped")
    except Exception as e:
        print(f"[DROP] Failed: {e}")


# ── INSPECT (debugging) ───────────────────────────────────────────

def inspect(collection_name: str = COLLECTION_NAME) -> None:
    """
    Print a full summary of a collection — useful for debugging.
    """
    try:
        col = get_collection(collection_name)
        print(f"\n{'='*55}")
        print(f"Collection: '{collection_name}'")
        print(f"Total documents: {col.count()}")

        if col.count() > 0:
            sample = col.get(limit=3, include=["documents", "metadatas"])
            print(f"\nSample documents (first 3):")
            for i, doc_id in enumerate(sample["ids"]):
                print(f"\n  [{doc_id}]")
                print(f"  Text:     {sample['documents'][i][:80]}...")
                print(f"  Metadata: {sample['metadatas'][i]}")
        print(f"{'='*55}\n")

    except Exception as e:
        print(f"[INSPECT] Error: {e}")


def list_collections() -> list[str]:
    """
    SHOW TABLES equivalent.
    """
    cols = client.list_collections()
    names = [c.name for c in cols]
    print(f"[COLLECTIONS] {names}")
    return names


# ── DEMO ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("ChromaDB CRUD Demo")
    print("="*55)

    # Clean start
    drop_collection()

    # ── INSERT ────────────────────────────────────────
    print("\n--- INSERT ---")
    insert(
        documents=[
            "Email from landlord: Your lease renews May 1st at $2450/month. Please confirm by April 1st.",
            "Bank transaction: Netflix subscription $15.99 on March 10th",
            "Calendar: Dentist appointment March 20th at 2pm at Downtown Dental",
            "Email from boss: Please submit your Q1 report by Friday end of day",
            "Bank transaction: Whole Foods grocery $87.43 on March 12th",
            "Email from mom: Are you coming home for Easter? Let me know by next week",
        ],
        ids=["email_1", "txn_1", "cal_1", "email_2", "txn_2", "email_3"],
        metadatas=[
            {"type": "email", "source": "gmail"},
            {"type": "transaction", "source": "chase"},
            {"type": "calendar", "source": "google"},
            {"type": "email", "source": "gmail"},
            {"type": "transaction", "source": "chase"},
            {"type": "email", "source": "gmail"},
        ]
    )

    # ── COUNT ─────────────────────────────────────────
    print("\n--- COUNT ---")
    count()

    # ── GET BY ID ─────────────────────────────────────
    print("\n--- GET BY ID ---")
    rows = get_by_id(["email_1", "txn_1"])
    for row in rows:
        print(f"  {row['id']}: {row['document'][:60]}...")
        print(f"  vector preview: {row['vector_preview']}")

    # ── GET ALL ───────────────────────────────────────
    print("\n--- GET ALL ---")
    all_rows = get_all(limit=3)
    for row in all_rows:
        print(f"  {row['id']}: {row['document'][:60]}...")

    # ── FILTER BY METADATA ────────────────────────────
    print("\n--- FILTER (emails only) ---")
    emails = get_by_metadata({"type": {"$eq": "email"}})
    for e in emails:
        print(f"  {e['id']}: {e['document'][:60]}...")

    # ── SEMANTIC SEARCH ───────────────────────────────
    print("\n--- SEMANTIC SEARCH ---")
    results = search("anything about my apartment or rent?")
    for r in results:
        print(f"  [{r['similarity']}] {r['document'][:70]}...")

    print()
    results = search("how much did I spend?", top_k=3)
    for r in results:
        print(f"  [{r['similarity']}] {r['document'][:70]}...")

    # ── SEARCH WITH METADATA FILTER ───────────────────
    print("\n--- SEARCH (only transactions) ---")
    results = search(
        "money spent",
        filter_dict={"type": {"$eq": "transaction"}}
    )
    for r in results:
        print(f"  [{r['similarity']}] {r['document'][:70]}...")

    # ── UPDATE ────────────────────────────────────────
    print("\n--- UPDATE ---")
    update(
        "txn_1",
        "Bank transaction: Netflix subscription CANCELLED - refund $15.99 on March 11th",
        {"type": "transaction", "source": "chase", "status": "refunded"}
    )
    updated = get_by_id(["txn_1"])
    print(f"  After update: {updated[0]['document']}")

    # ── UPSERT ────────────────────────────────────────
    print("\n--- UPSERT (new doc) ---")
    upsert(
        documents=["Calendar: Team standup every Monday 9am on Zoom"],
        ids=["cal_2"],
        metadatas=[{"type": "calendar", "source": "google", "recurring": "true"}]
    )
    count()

    # ── DELETE BY ID ──────────────────────────────────
    print("\n--- DELETE BY ID ---")
    delete_by_id(["cal_2"])
    count()

    # ── DELETE BY METADATA ────────────────────────────
    print("\n--- DELETE BY METADATA (all transactions) ---")
    delete_by_metadata({"type": {"$eq": "transaction"}})
    count()

    # ── INSPECT ───────────────────────────────────────
    print("\n--- INSPECT ---")
    inspect()

    # ── LIST COLLECTIONS ──────────────────────────────
    print("\n--- LIST COLLECTIONS ---")
    list_collections()

    print("\nDemo complete. Data persisted at:", DB_PATH)
