import json
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel

# -------------------------------------------------------------
# 1. تنظیمات مسیرها و مدل
# -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "final_milvus_chunks_with_vectors.jsonl"
MODEL_NAME = "BAAI/bge-m3"

# اطلاعات مرجع سه سند برای یکدست‌سازی متادیتا
CONFIGS = [
    {
        "file_name": "chunks.jsonl",
        "doc_id": "university_regulation_1402_1403",
        "doc_name": "آیین‌نامه یکپارچه مقررات آموزشی دوره کارشناسی",
        "doc_type": "regulation",
        "default_source": "output_clean2.txt",
    },
    {
        "file_name": "milvus_chunks.jsonl",
        "doc_id": "annual_merit_efficiency_excellence",
        "doc_name": "دستورالعمل اعطای پایه استحقاقی سالیانه و تشویقی کارآمدی و ممتازی",
        "doc_type": "instruction",
        "default_source": "annual_merit_efficiency_excellence_instruction.pdf",
    },
    {
        "file_name": "milvus_ready_chunks.jsonl",
        "doc_id": "research_special_grant_5035",
        "doc_name": "دستورالعمل اجرایی نحوه تخصیص و هزینه‌کرد اعتبار ویژه پژوهشی",
        "doc_type": "instruction",
        "default_source": "5035.pdf",
    },
]


# -------------------------------------------------------------
# 2. توابع کمکی استخراج مقادیر متادیتا
# -------------------------------------------------------------
def resolve_page_number(item: dict) -> int:
    """استخراج شماره صفحه از فیلدهای متنوع هر فایل"""
    if "page_number" in item and item["page_number"] is not None:
        return int(item["page_number"])
    if "page_start" in item and item["page_start"] is not None:
        return int(item["page_start"])
    if "start_page" in item and item["start_page"] is not None:
        return int(item["start_page"])
    if "page" in item and item["page"] is not None:
        return int(item["page"])
    return 1


def resolve_table_title(item: dict):
    """استخراج عنوان جدول در صورت وجود"""
    if item.get("table_title"):
        return str(item["table_title"]).strip()
    if item.get("content_type") == "table" and item.get("article_title"):
        return str(item["article_title"]).strip()
    return None


# -------------------------------------------------------------
# 3. بارگذاری، پاک‌سازی و یکدست‌سازی متادیتا
# -------------------------------------------------------------
def load_and_standardize_records():
    all_records = []
    global_int_id = 1

    for cfg in CONFIGS:
        file_path = BASE_DIR / cfg["file_name"]
        if not file_path.exists():
            print(f"[Warning] File not found: {file_path}")
            continue

        print(f"Reading: {cfg['file_name']} ...")
        with open(file_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                raw = json.loads(line)
                text = raw.get("text", "").strip()
                if not text:
                    continue

                page_num = resolve_page_number(raw)
                tbl_title = resolve_table_title(raw)
                doc_type_val = raw.get("doc_type") or cfg["doc_type"]

                # قالب یکتای chunk_id
                chunk_id_str = f"{cfg['doc_id']}_p{page_num}_{line_idx:04d}"

                record = {
                    # کلیدهای درخواستی:
                    "id": global_int_id,  # عددی Int64 برای شناسه رکورد Milvus
                    "doc_type": doc_type_val,
                    "page_number": page_num,
                    "table_title": tbl_title,
                    "chunk_id": chunk_id_str,
                    "document_id": cfg["doc_id"],
                    "document_name": cfg["doc_name"],
                    "text": text,
                    # بردار بعداً در همین رکورد پر می‌شود:
                    "vector": None,
                }

                all_records.append(record)
                global_int_id += 1

    print(f"Total standardized records: {len(all_records)}")
    return all_records


# -------------------------------------------------------------
# 4. تولید بردارها (BGE-M3) و ذخیره خروجی
# -------------------------------------------------------------
def generate_embeddings_and_save(records):
    if not records:
        print("No records found to process.")
        return

    print(f"\nLoading model: {MODEL_NAME} ...")
    model = BGEM3FlagModel(MODEL_NAME, use_fp16=True)

    texts = [r["text"] for r in records]
    print(f"Generating dense embeddings for {len(texts)} chunks...")

    # خروجی dense_vecs ابعاد 1024 دارد
    model_output = model.encode(texts, batch_size=12, max_length=8192)
    vectors = model_output["dense_vecs"]

    # ثبت بردارها در رکوردها و ذخیره در فایل JSONL
    print(f"Writing outputs to: {OUTPUT_FILE} ...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        for record, vec in zip(records, vectors):
            record["vector"] = vec.tolist()
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n[Done] All chunks are embedded and saved successfully!")


if __name__ == "__main__":
    standardized_data = load_and_standardize_records()
    generate_embeddings_and_save(standardized_data)