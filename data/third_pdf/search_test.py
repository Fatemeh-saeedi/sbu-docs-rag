import sys
from pymilvus import MilvusClient
from FlagEmbedding import BGEM3FlagModel, FlagReranker

# ========= تنظیمات =========
MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "sbu_regulations"
VECTOR_FIELD = "vector"

INITIAL_CANDIDATES_K = 12   # تعداد کاندیداهای اولیه از میل‌وس
FINAL_TOP_K = 5             # تعداد نهایی پس از Rerank

OUTPUT_FIELDS = ["text", "document_name", "page_number", "doc_type", "chunk_id", "document_id"]

# افزایش دقت جستجوی گراف HNSW
SEARCH_PARAMS = {
    "metric_type": "COSINE",
    "params": {"ef": 128}   # افزایش ef برای عمق و دقت بالاتر جستجو
}

# ========= اجرای برنامه =========
def main():
    print("=" * 80)
    print("Milvus Semantic Search + Cross-Encoder Reranker")
    print("Type your question and press Enter. Type 'exit' to quit.")
    print("=" * 80)

    # 1) لود مدل امبدینگ
    print("\n[1/4] Loading embedding model: BAAI/bge-m3 ...")
    embed_model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

    # 2) لود مدل Reranker (بسیار کلیدی برای بالا بردن دقت)
    print("[2/4] Loading Reranker model: BAAI/bge-reranker-v2-m3 ...")
    try:
        reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
    except Exception as e:
        print(f"[WARN] Failed to load bge-reranker-v2-m3, falling back to bge-reranker-large: {e}")
        reranker = FlagReranker("BAAI/bge-reranker-large", use_fp16=True)

    # 3) اتصال به میل‌وس
    print("[3/4] Connecting to Milvus ...")
    client = MilvusClient(uri=MILVUS_URI)

    try:
        if not client.has_collection(COLLECTION_NAME):
            print(f"\n[ERROR] Collection not found: {COLLECTION_NAME}")
            sys.exit(1)
    except Exception as e:
        print(f"\n[WARN] Could not verify collection existence: {e}")

    print("[4/4] Pipeline Ready.\n")

    while True:
        query_text = input("سوال شما> ").strip()
        if not query_text:
            continue
        if query_text.lower() in {"exit", "quit", "q"}:
            print("خروج از برنامه.")
            break

        # A) ساخت وکتور امبدینگ برای پرسش
        try:
            enc = embed_model.encode([query_text], return_dense=True)
            qvec = enc["dense_vecs"][0].tolist()
        except Exception as e:
            print(f"[ERROR] Embedding failed: {e}")
            continue

        # B) جستجوی اولیه در میل‌وس (دریافت کاندیداها)
        try:
            results = client.search(
                collection_name=COLLECTION_NAME,
                data=[qvec],
                anns_field=VECTOR_FIELD,
                limit=INITIAL_CANDIDATES_K,
                output_fields=OUTPUT_FIELDS,
                search_params=SEARCH_PARAMS,
            )
        except Exception as e:
            print(f"[ERROR] Milvus search failed: {e}")
            continue

        hits = results[0] if results else []
        if not hits:
            print("[INFO] نتیجه‌ای یافت نشد.")
            continue

        # C) مرحله Reranking با مدل Cross-Encoder
        # جفت‌سازی سوال با متن هر چانک
        pairs = []
        candidates_data = []

        for hit in hits:
            entity = hit.get("entity", {}) or {}
            chunk_text = entity.get("text", "")
            pairs.append([query_text, chunk_text])
            candidates_data.append({
                "dense_score": hit.get("distance", 0.0),
                "entity": entity
            })

        # محاسبه نمره ری‌رنکینگ
        rerank_scores = reranker.compute_score(pairs)
        if isinstance(rerank_scores, float):
            rerank_scores = [rerank_scores]

        # ترکیب و مرتب‌سازی بر اساس نمره Reranker
        for i, score in enumerate(rerank_scores):
            candidates_data[i]["rerank_score"] = score

        # سورت نزولی بر مبنای امتیاز Reranker
        reranked_results = sorted(candidates_data, key=lambda x: x["rerank_score"], reverse=True)
        final_top = reranked_results[:FINAL_TOP_K]

        # D) نمایش خروجی نهایی
        print("\n" + "=" * 80)
        print(f"QUERY: {query_text}")
        print(f"TOP-{FINAL_TOP_K} RESULTS (After Reranking):")
        print("=" * 80)

        for i, item in enumerate(final_top, start=1):
            entity = item["entity"]
            dense_s = item["dense_score"]
            rerank_s = item["rerank_score"]

            doc = entity.get("document_name")
            page = entity.get("page_number")
            chunk_id = entity.get("chunk_id")
            doc_type = entity.get("doc_type")
            text = entity.get("text", "")

            print(f"\n[{i}] Rerank Score: {rerank_s:.4f} | (Original Milvus Score: {dense_s:.4f})")
            print(f"    document_name: {doc}")
            print(f"    page_number  : {page}")
            print(f"    doc_type     : {doc_type}")
            print(f"    chunk_id     : {chunk_id}")
            print(f"    text:\n{text}\n")

        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()