# Local RAG System

A fully local Retrieval Augmented Generation (RAG) system built on your Mac.
No data leaves your machine. No API keys. No cloud.

**Stack:**
- **ChromaDB** — local vector database (stores your data as searchable vectors)
- **all-MiniLM-L6-v2** — local embedding model (converts text to vectors, 80MB)
- **Mistral 7B / Llama 3.2** — local LLM via Apple MLX (generates answers)

---

## What RAG Does

```
Your question  →  embed  →  similarity search  →  retrieve top chunks
                                                          ↓
Your answer    ←  LLM   ←  context prompt  ←  relevant data
```

Instead of training the LLM on your data (slow, expensive, can't update),
RAG retrieves relevant pieces of your data at query time and feeds them
to the LLM as context. The LLM never guesses — it reads your actual data.

---

## Project Structure

```
rag/
├── chroma_crud.py    # All ChromaDB CRUD operations with examples
├── rag_engine.py     # Full RAG pipeline (index → retrieve → generate)
├── query.py          # Interactive CLI to talk to your data
├── inspect_db.py     # Debug and inspect your ChromaDB collections
├── requirements.txt  # Python dependencies
├── .gitignore        # Excludes your data from git
└── README.md
```

---

## Setup

```bash
# 1. Activate your Python environment
source ~/llm-env/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify everything works
python chroma_crud.py
```

---

## Files and What They Do

### `chroma_crud.py` — Database Operations

Every operation you would do in a traditional database:

```python
from chroma_crud import insert, search, update, delete_by_id, get_all

# INSERT — add documents
insert(
    documents=["Your email text here", "Another document"],
    ids=["email_1", "email_2"],
    metadatas=[{"type": "email"}, {"type": "email"}]
)

# SEARCH — find by meaning (the core RAG operation)
results = search("anything about my rent?", top_k=5)
for r in results:
    print(r["similarity"], r["document"])

# SEARCH with metadata filter (only search emails)
results = search(
    "meeting tomorrow",
    filter_dict={"type": {"$eq": "calendar"}}
)

# GET by ID — exact lookup
rows = get_by_id(["email_1"])

# GET ALL — paginated
rows = get_all(limit=50, offset=0)

# FILTER by metadata
emails = get_by_metadata({"type": {"$eq": "email"}})

# UPDATE — rewrite a document
update("email_1", "Updated text here", {"type": "email", "status": "read"})

# UPSERT — insert or update
upsert(documents=["text"], ids=["id_1"])

# DELETE by ID
delete_by_id(["email_1"])

# DELETE by metadata filter
delete_by_metadata({"type": {"$eq": "email"}})

# DROP collection
drop_collection("my_collection")

# INSPECT — debug summary
inspect()

# COUNT
count()
```

**Metadata filter operators:**
```python
{"field": {"$eq": "value"}}     # equals
{"field": {"$ne": "value"}}     # not equals
{"field": {"$in": ["a", "b"]}}  # in list
{"field": {"$gt": 100}}         # greater than
{"field": {"$lt": 50}}          # less than
{"$and": [{...}, {...}]}        # AND
{"$or": [{...}, {...}]}         # OR
```

---

### `rag_engine.py` — Full RAG Pipeline

Index your data and query it:

```python
from rag_engine import index_records, index_jsonl, retrieve, answer, stats

# Index from a list of records
records = [
    {"id": "e1", "type": "email", "from": "...", "subject": "...", "body": "..."},
    {"id": "t1", "type": "transaction", "date": "...", "description": "...", "amount": "..."},
    {"id": "c1", "type": "calendar_event", "title": "...", "start": "...", "location": "..."},
]
index_records(records, collection_name="personal_data")

# Index from a JSONL file
index_jsonl("~/personal-ai/data/emails.jsonl", collection_name="emails")

# Retrieve relevant chunks
results = retrieve("my lease renewal", collections=["emails"], top_k=5)

# Full RAG pipeline with local LLM
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Mistral-7B-Instruct-v0.3-4bit")

def my_llm(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=formatted, max_tokens=300, verbose=False)

result = answer("What is my rent going up to?", llm_fn=my_llm)
print(result["answer"])
print(result["sources"])  # which chunks were used

# Check what's indexed
stats()
```

**Document types and expected fields:**
```python
# Email
{"id": "...", "type": "email", "from": "...", "subject": "...", "body": "...", "date": "..."}

# Transaction
{"id": "...", "type": "transaction", "date": "...", "description": "...", "amount": "...", "category": "..."}

# Calendar event
{"id": "...", "type": "calendar_event", "title": "...", "start": "...", "location": "...", "description": "..."}

# Document/PDF
{"id": "...", "type": "document", "filename": "...", "content": "..."}
```

---

### `query.py` — Interactive CLI

```bash
# Start interactive session with Mistral 7B
python query.py

# Use Llama 3.2 instead
python query.py --model mlx-community/Llama-3.2-3B-Instruct-4bit

# Search only emails, retrieve 3 chunks
python query.py --collection emails --top-k 3

# Higher similarity threshold (stricter matching)
python query.py --min-similarity 0.4

# Skip LLM — show raw retrieved context only (faster, good for debugging)
python query.py --no-llm
```

**In-session commands:**
```
/stats          — show collection sizes
/sources on     — show which data was used to answer
/sources off    — hide source attribution
/quit           — exit
```

---

### `inspect_db.py` — Debugging

```bash
# Overview of all collections
python inspect_db.py

# Inspect a specific collection
python inspect_db.py --collection emails
python inspect_db.py --collection personal_data --limit 20

# Raw SQLite inspection (see the actual database tables)
python inspect_db.py --sqlite

# Test similarity between two phrases
python inspect_db.py --similarity "lease renewal" "apartment contract"
python inspect_db.py --similarity "wire transfer" "bank payment"
```

---

## How ChromaDB Stores Your Data

```
chromadb_data/
├── chroma.sqlite3       # Text, IDs, metadata — human readable
└── <uuid>/
    └── data_level0.bin  # HNSW index — binary, vector search index
```

**SQLite** stores your document text and metadata — you can open it with any SQLite tool:
```bash
sqlite3 chromadb_data/chroma.sqlite3
> SELECT key, string_value FROM embedding_metadata LIMIT 5;
```

**Binary index** stores the vectors in HNSW format — optimized for fast nearest-neighbor search. Not human readable, but you never need to touch it directly.

---

## Understanding Similarity Scores

All search results include a similarity score between 0 and 1:

| Score | Meaning |
|-------|---------|
| > 0.7 | Very similar — nearly the same meaning |
| 0.4–0.7 | Related — same topic |
| 0.2–0.4 | Loosely related |
| < 0.2 | Unrelated |

The default minimum threshold is 0.25. Raise it to get stricter results, lower it to get broader results.

---

## Connecting Your Personal Data

To use this with your real personal data:

```bash
# 1. Export from Google Takeout
#    takeout.google.com → select Gmail → download .mbox

# 2. Export bank transactions
#    Your bank website → Download transactions → CSV

# 3. Export calendar
#    calendar.google.com → Settings → Import & Export → Export

# 4. Write an ingester to convert each format to JSONL
#    (see rag_engine.py for the expected field format)

# 5. Index it
python -c "
from rag_engine import index_jsonl
index_jsonl('~/personal-ai/data/emails.jsonl', 'emails')
index_jsonl('~/personal-ai/data/finance.jsonl', 'finance')
index_jsonl('~/personal-ai/data/calendar.jsonl', 'calendar')
"

# 6. Query it
python query.py
```

---

## Privacy

- All models run locally via Apple MLX
- ChromaDB data is stored at `./chromadb_data/` on your Mac
- `chromadb_data/` is in `.gitignore` — your data will never be committed to git
- No network requests after initial model downloads
- No telemetry, no accounts, no API keys required

---

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4/M5)
- Python 3.10+
- 8GB+ RAM (16GB+ recommended for 7B models)
- ~5GB disk space for models
