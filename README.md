# Smart Document Q&A Bot — Hybrid RAG with Reranking & Fallback

A Retrieval-Augmented Generation chatbot that answers questions from your own
documents (PDFs), and clearly falls back to general LLM knowledge — labeled as
such — when the documents don't cover the question.

**Author:** Issac
**Course/Program:** AI/ML Internship Capstone

---

## What makes this more than a basic RAG demo

A minimal RAG chatbot is: chunk text → embed → similarity search top-k → stuff
into a prompt. That's a fine starting point but has real weaknesses: embeddings
miss exact keyword/number matches, a fixed top-k always returns *something* even
when nothing relevant exists (causing hallucination), and there's no way to
verify which document backs an answer.

This project addresses each of those directly:

| Weakness in a basic RAG bot | How this project fixes it |
|---|---|
| Dense-only search misses exact terms, codes, acronyms | **Hybrid retrieval**: BM25 keyword search + dense embedding search, fused with Reciprocal Rank Fusion |
| Embedding similarity ≠ true relevance | **Cross-encoder reranking** re-scores the fused candidates by actually reading (query, chunk) together |
| Always answers "from the docs" even when they don't cover it | **Relevance-gated fallback**: below a score threshold, it answers from general knowledge and says so |
| No way to check if an answer is made up | **Inline citations** — every grounded answer shows source file + page |
| Single-shot Q&A, no follow-ups | **Conversational memory** with query rewriting (follow-ups are rewritten into standalone questions before retrieval) |
| No way to measure quality | **`evaluate.py`** — LLM-as-judge scoring of faithfulness and relevance across test questions |

---

## Architecture

```
data/                  # Source PDFs go here
.chroma_db/             # Dense vector store (generated)
bm25_index.pkl           # Sparse keyword index (generated)
rag_core.py               # Shared answer-generation + query-rewriting logic
retriever.py               # Hybrid retrieval: dense + BM25 → RRF fusion → cross-encoder rerank
ingest.py                   # Chunking + embedding + index building
app.py                        # Streamlit chat UI
evaluate.py                    # LLM-as-judge evaluation harness
```

**Retrieval pipeline per query:**
1. Rewrite the question into a standalone form using recent chat history
2. Dense search (Gemini embeddings via Chroma) → top 15 candidates
3. Sparse search (BM25) → top 15 candidates
4. Reciprocal Rank Fusion merges both lists into one ranked list
5. Cross-encoder (`ms-marco-MiniLM-L-6-v2`, runs locally) reranks the top 20
6. Top 5 reranked chunks go to Gemini, with a relevance threshold gate deciding
   grounded vs. fallback mode

---

## Setup

### 1. Environment

```bash
conda create -n rag-bot-plus python=3.11 -y
conda activate rag-bot-plus
pip install -r requirements.txt
```

### 2. API key

```bash
cp .env.example .env
# then edit .env and paste your Gemini API key
```

Get a free key at https://aistudio.google.com/apikey

### 3. Ingest your documents

Drop PDFs into `data/`, then:

```bash
python ingest.py
```

### 4. Run the app

```bash
streamlit run app.py
```

### 5. (Optional) Evaluate quality

Edit `TEST_QUESTIONS` in `evaluate.py` with real questions about your documents, then:

```bash
python evaluate.py
```

This prints faithfulness/relevance scores per question and an overall average,
and saves full results to `eval_results.json`.

---

## Deploying to Render

1. Push this repo to GitHub
2. On Render: New → Web Service → connect the repo
3. Build command: `pip install -r requirements.txt && python ingest.py`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Add `GEMINI_API_KEY` under Environment variables
6. Deploy

Note: `ingest.py` needs your PDFs already committed under `data/` (or pre-built
`.chroma_db/` + `bm25_index.pkl` committed) since Render's build step won't have
access to files you only have locally.

---

## Possible extensions (good "future work" section for your report)

- Swap the relevance threshold for a learned/calibrated confidence score
- Support DOCX/CSV ingestion alongside PDF
- Add a feedback thumbs-up/down loop to log weak retrievals for review
- Cache reranker scores for repeated queries
