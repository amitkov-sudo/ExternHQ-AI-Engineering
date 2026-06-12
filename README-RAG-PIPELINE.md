# Hybrid RAG Pipeline for Pharmaceutical Documents

A retrieval-augmented generation (RAG) pipeline that ingests a pharmaceutical SDF document (product certificate / specification PDF) and answers natural-language questions about it — e.g. *"What are the storage conditions specified in the certificate?"* — by combining keyword and semantic search, fusing and reranking the results, and grounding a Gemini answer in the retrieved text.

> **ExternHQ AI Engineering — Project 5** · `RAG_Pipeline.ipynb` (Google Colab)

---

## Overview

Large language models hallucinate when asked about documents they were never trained on. This pipeline fixes that for a single uploaded PDF: it splits the document into chunks, indexes them for both **exact-keyword** and **semantic** search, retrieves the most relevant passages for a question, reranks them with a cross-encoder, and only then asks the LLM to answer — using the retrieved chunks as grounded context. Every answer can be traced back to a source page.

The design specifically targets **safety-critical pharmaceutical content**, where answers must match exact technical terms (test methods, units, identifiers) *and* tolerate paraphrased questions.

---

## Pipeline Architecture

```
PDF (upload)
   │  PyMuPDF — one Document per page (+ page metadata)
   ▼
Chunking  — SentenceSplitter (512 tokens, 50 overlap)
   ▼
Indexing  — VectorStoreIndex (all-MiniLM-L6-v2 embeddings)
   │
   ├──► Vector retriever (semantic / meaning)
   └──► BM25 retriever (keyword / exact terms)
   │
   ▼
Fusion    — QueryFusionRetriever
            • query expansion (3 query variants per question)
            • Reciprocal Rank Fusion (rank-based, scale-safe)
   ▼
Rerank    — SentenceTransformerRerank (cross-encoder, top 4)
   ▼
Generate  — gemini-2.5-flash answers from the reranked chunks
   ▼
Answer + source pages
```

---

## Key Components & Rationale

| Stage | Choice | Why this choice |
|---|---|---|
| **PDF loader** | PyMuPDF (`fitz`) | Fast, reliable text extraction; emits one `Document` per page with `page_number` metadata so answers stay traceable. |
| **Embedding model** | `all-MiniLM-L6-v2` (384-dim) | Lightweight, fast, CPU-friendly, free — a strong baseline where build speed matters more than squeezing out final accuracy. |
| **Chunking** | Fixed-size `SentenceSplitter`, 512 tokens + 50 overlap | Predictable, deterministic, fast to build. 512 tokens fits a full spec item while staying under the embedding token limit; 50-token overlap keeps facts that straddle a boundary intact; sentence-aware so it never cuts mid-sentence. |
| **Retrieval** | Hybrid — BM25 + semantic vector | Pharmaceutical docs mix exact tokens (identifiers, units, test-method names → BM25) with paraphrasable concepts (storage conditions → vectors). Hybrid covers both and reduces missed exact matches. |
| **Fusion** | Reciprocal Rank Fusion + query expansion | RRF merges the two result lists by **rank**, avoiding the apples-to-oranges problem of comparing cosine and BM25 scores directly. Query expansion (3 variants) widens recall against vocabulary mismatch. |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 4 | A cross-encoder reads query + chunk together for sharper relevance, trimming a wide candidate pool down to the few best chunks before generation. |
| **LLM** | `gemini-2.5-flash` | Current and working (avoids the retired `gemini-2.0-flash` quota issue), fast, and cheap; the Flash tier keeps per-query latency/cost low while reading retrieved context well. |

---

## Requirements

```bash
pip install llama-index-llms-google-genai pymupdf
pip install llama-index-embeddings-huggingface
pip install nest_asyncio
pip install llama-index-retrievers-bm25
pip install sentence-transformers
```

You also need a **Google AI (Gemini) API key** with quota for `gemini-2.5-flash`. The first run downloads the embedding and reranker models from Hugging Face.

> Built for **Google Colab** (uses `google.colab.files` for upload and `nest_asyncio` for the notebook event loop). To run locally, replace the upload cell with a direct file path.

---

## Setup

1. Open `RAG_Pipeline.ipynb` in Google Colab.
2. Run the install and import cells.
3. Provide your Gemini key when prompted:
   ```python
   GOOGLE_API_KEY = input("Enter Google API Key: ")
   os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
   ```

---

## Usage

```python
# 1. Upload a PDF (saved to sample_docs/)
pdf_path = upload_pdf()

# 2. Build the pipeline (load → chunk → index → hybrid retrieve → rerank → LLM)
rag = build_rag_pipeline(pdf_path)

# 3. Ask questions
response = rag.query("What are the storage conditions specified in the certificate?")
print(response)                       # the grounded answer

for src in response.source_nodes:     # the chunks used, with page + rerank score
    print(f"{src.score:.3f}  p.{src.metadata.get('page_number')}  {src.get_text()[:100]}")
```

The notebook's final cell runs a small batch of questions and collects the results into a pandas DataFrame:

| Category | Question | Answer | Source Page | Top Score |
|---|---|---|---|---|
| Test Methods | What test methods were used for quality control? | … | … | … |
| Storage Conditions | What are the storage conditions specified in the certificate? | … | … | … |

---

## Configuration

`build_rag_pipeline()` exposes the main tuning knobs:

| Parameter | Default | Effect |
|---|---|---|
| `embed_model_name` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for semantic search. |
| `reranker_model` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used for reranking. |
| `chunk_size` | `512` | Tokens per chunk. |
| `chunk_overlap` | `50` | Tokens repeated between adjacent chunks. |
| `candidate_k` | `10` | Pool each retriever fetches **before** fusion (recall). |
| `final_k` | `4` | Chunks surviving rerank, sent to the LLM (precision / context size). |
| `num_queries` | `3` | Query-expansion variants per question (`1` disables). |

Retrieve wide (`candidate_k`), rerank narrow (`final_k`).

---

## Design Notes

- **In-memory index, by design.** The pipeline uses LlamaIndex's default in-memory store, so chunk nodes live in the docstore — which is what the BM25 retriever reads. (Swapping in an external vector store like Chroma would require populating the docstore separately for BM25 to work.)
- **One global.** `process_and_index_pdf` reads a module-level `splitter`, which `build_rag_pipeline` sets before calling it. A cleaner refactor would pass the splitter in as an argument.

---

## Limitations & Production Considerations

This is a **baseline / prototype**, tuned for clarity and low cost. For a production pharmaceutical system you would likely:

- Swap `all-MiniLM-L6-v2` for a **biomedical embedding model** and a stronger reranker (e.g. `BAAI/bge-reranker-base`).
- Add **metadata filtering** to scope queries to a specific product, section, or document.
- Add **source citations on every answer**, low-confidence abstention, and **human review** — retrieval quality alone does not guarantee correctness on safety-critical content.
- Persist the index (e.g. a persistent vector store) instead of rebuilding in memory each session.

---

## Tech Stack

LlamaIndex · PyMuPDF · Hugging Face Sentence-Transformers · BM25 · Google Gemini (`gemini-2.5-flash`) · pandas · Google Colab
