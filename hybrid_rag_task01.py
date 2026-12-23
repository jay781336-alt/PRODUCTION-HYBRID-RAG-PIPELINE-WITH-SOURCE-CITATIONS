import os
import re
import time
import numpy as np
import pandas as pd
import faiss
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from google.colab import files, userdata

# ---------------------------------------------------------------------------
# 1. API KEY SETUP (Colab Secrets > env > optional runtime input)
# ---------------------------------------------------------------------------
def get_groq_key():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        key = (userdata.get("GROQ_API_KEY") or "").strip()
        if key:
            os.environ["GROQ_API_KEY"] = key
            return key
    except Exception:
        pass
    return ""

try:
    from groq import Groq
except ImportError:
    os.system("pip -q install groq")
    from groq import Groq

# ---------------------------------------------------------------------------
# 2. PDF UPLOAD, EXTRACTION & OVERLAPPING CHUNKING
# ---------------------------------------------------------------------------
uploaded = files.upload()
pdf_path = next(iter(uploaded.keys()))
print("Loaded PDF:", pdf_path)

def extract_and_chunk_pdf(path, chunk_size=700, overlap=120):
    reader = PdfReader(path)
    chunks = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", raw_text).strip()
        if not text:
            continue
        start = 0
        chunk_id = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if len(chunk_text) > 40:
                chunks.append({
                    "chunk_id": f"p{page_idx}_c{chunk_id}",
                    "page": page_idx,
                    "source": path,
                    "text": chunk_text,
                })
                chunk_id += 1
            if end == len(text):
                break
            start = max(0, end - overlap)
    return chunks

chunks = extract_and_chunk_pdf(pdf_path)
print(f"Total pages: {len(PdfReader(pdf_path).pages)} | Total chunks: {len(chunks)}")

# ---------------------------------------------------------------------------
# 3. HYBRID RETRIEVER (BM25 + FAISS DENSE + RRF) & CROSS-ENCODER RERANKER
# ---------------------------------------------------------------------------
tokenized_corpus = [c["text"].lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)

embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
texts = [c["text"] for c in chunks]
doc_emb = np.asarray(
    embed_model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
    dtype="float32",
)
index = faiss.IndexFlatIP(doc_emb.shape[1])
index.add(doc_emb)

reranker = CrossEncoder("BAAI/bge-reranker-base")

def retrieve_bm25(query, top_k=10):
    scores = bm25.get_scores(query.lower().split())
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in top_idx]

def retrieve_dense(query, top_k=10):
    q_emb = np.asarray(embed_model.encode([query], normalize_embeddings=True), dtype="float32")
    scores, idxs = index.search(q_emb, top_k)
    return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]

def retrieve_rrf(query, top_k=12, c=60):
    bm25_hits = retrieve_bm25(query, top_k=top_k)
    dense_hits = retrieve_dense(query, top_k=top_k)
    rrf_scores = {}
    for rank, (idx, _) in enumerate(bm25_hits, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (c + rank)
    for rank, (idx, _) in enumerate(dense_hits, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (c + rank)
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [idx for idx, _ in ranked]

def hybrid_rerank(query, candidate_k=12, top_n=4):
    cand_idxs = retrieve_rrf(query, top_k=candidate_k)
    pairs = [(query, chunks[i]["text"]) for i in cand_idxs]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(cand_idxs, scores), key=lambda x: x[1], reverse=True)[:top_n]
    return [(i, float(s), chunks[i]) for i, s in reranked]

# ---------------------------------------------------------------------------
# 4. RETRIEVAL COMPARISON BENCHMARK (BM25 vs DENSE vs HYBRID+RERANKER)
# ---------------------------------------------------------------------------
test_queries = [
    "What is artificial intelligence and its main goals?",
    "Difference between supervised and unsupervised learning",
    "Explain search algorithms like BFS and DFS",
    "What is knowledge representation in AI?",
    "How does heuristic search work?",
]

rows = []
for q in test_queries:
    t0 = time.perf_counter()
    bm25_top = [i for i, _ in retrieve_bm25(q, top_k=4)]
    t_bm25 = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    dense_top = [i for i, _ in retrieve_dense(q, top_k=4)]
    t_dense = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    hyb_top = [i for i, _, _ in hybrid_rerank(q, candidate_k=12, top_n=4)]
    t_hyb = (time.perf_counter() - t0) * 1000

    rows.append({
        "query": q[:42] + "...",
        "bm25_pages": [chunks[i]["page"] for i in bm25_top],
        "dense_pages": [chunks[i]["page"] for i in dense_top],
        "hybrid_pages": [chunks[i]["page"] for i in hyb_top],
        "bm25_ms": round(t_bm25, 1),
        "dense_ms": round(t_dense, 1),
        "hybrid_ms": round(t_hyb, 1),
        "bm25_ov@4": len(set(bm25_top) & set(hyb_top)) / 4.0,
        "dense_ov@4": len(set(dense_top) & set(hyb_top)) / 4.0,
    })

df = pd.DataFrame(rows)
print(df[["query", "bm25_pages", "dense_pages", "hybrid_pages", "hybrid_ms"]].to_string(index=False))
print("\nAverage Latency (ms):\n", df[["bm25_ms", "dense_ms", "hybrid_ms"]].mean().round(1))
print("\nAverage Overlap with Hybrid+Reranker Top-4:\n", df[["bm25_ov@4", "dense_ov@4"]].mean().round(2))

# ---------------------------------------------------------------------------
# 5. ANSWER SYNTHESIS WITH SOURCE CITATIONS (GROQ AUTO-FALLBACK)
# ---------------------------------------------------------------------------
def ask_rag(query, top_n=3, groq_api_key=None):
    results = hybrid_rerank(query, candidate_k=12, top_n=top_n)
    context = "\n\n---\n\n".join(
        [f"[Page {ch['page']} | {ch['chunk_id']}] {ch['text']}" for _, _, ch in results]
    )
    prompt = (
        "Answer the question ONLY using the provided context. "
        "Add inline [Page X] citations after every factual claim. "
        "If not present in context, say 'Not found in the provided PDF.'\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )

    api_key = (groq_api_key or get_groq_key()).strip()
    if api_key:
        client = Groq(api_key=api_key)
        active_models = [m.id for m in client.models.list().data]
        preferred = [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "qwen/qwen3-32b",
            "gemma2-9b-it",
        ]
        models_to_try = [m for m in preferred if m in active_models] + active_models

        for model_name in models_to_try:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                print(f"=== ANSWER (model: {model_name}) ===")
                print(resp.choices[0].message.content)
                break
            except Exception:
                continue
    else:
        print("=== EXTRACTIVE MODE (No GROQ_API_KEY set) ===")

    print("\n=== CITED SOURCES ===")
    for _, score, ch in results:
        print(f"- Page {ch['page']} ({ch['chunk_id']}, score={score:.2f}): {ch['text'][:180]}...")

if __name__ == "__main__":
    ask_rag("What is artificial intelligence and its main goals?")
