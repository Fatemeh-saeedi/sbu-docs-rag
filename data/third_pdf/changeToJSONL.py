import json
from pathlib import Path

# مسیر فایل ورودی (jsonl) و خروجی (json)
input_path = Path(r"C:\milvus_project\codes\third_pdf\final_milvus_chunks_with_vectors.jsonl")
output_path = Path(r"C:\milvus_project\codes\third_pdf\final_milvus_chunks_with_vectors.json")

data_list = []
with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            data_list.append(json.loads(line))

# ذخیره به صورت یک آرایه استاندارد JSON
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)

print(f"فایل با موفقیت تبدیل شد و در این مسیر ذخیره گردید:\n{output_path}")
