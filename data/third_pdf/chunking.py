import re
import json
from pathlib import Path
from collections import Counter


# ============================================================
# مسیرها
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "output_clean2.txt"

OUTPUT_JSON = BASE_DIR / "chunks.json"
OUTPUT_JSONL = BASE_DIR / "chunks.jsonl"
OUTPUT_MILVUS = BASE_DIR / "milvus_records.jsonl"
OUTPUT_TXT = BASE_DIR / "chunks.txt"


# ============================================================
# تنظیمات
# ============================================================

MAX_CHUNK_SIZE = 2200
OVERLAP_SIZE = 250

DOCUMENT_ID = "university_regulation_1402_1403"


# ============================================================
# اصلاحات بسیار امن OCR
# ============================================================

SAFE_FIXES = {
    "بانمقطع": "با مقطع",
    "ومابعد": "و مابعد",
    "ثبتنام": "ثبت‌نام",
    "دانشگاهها": "دانشگاه‌ها",
    "شیوه نامه": "شیوه‌نامه",
    "آیین نامه": "آیین‌نامه",
    "آییننامه": "آیین‌نامه",
    "دستورالعملها": "دستورالعمل‌ها",
    "دستورالعمل ها": "دستورالعمل‌ها",

    # اصلاحات بسیار واضح OCR
    "مسیسات آموزش عالی": "مؤسسات آموزش عالی",
    "مسسات آموزش عالی": "مؤسسات آموزش عالی",
    "هر بک": "هر یک",
    "تابید": "تأیید",
    "استعتادهای در خشان": "استعدادهای درخشان",
}


# ============================================================
# نرمال‌سازی متن
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    # حروف عربی → فارسی
    text = text.replace("ي", "ی")
    text = text.replace("ى", "ی")
    text = text.replace("ك", "ک")

    # حذف کاراکترهای جهت‌دهی
    text = re.sub(
        r"[\u200e\u200f\u202a-\u202e]",
        "",
        text
    )

    # فاصله‌های عجیب
    text = text.replace("\t", " ")
    text = re.sub(r"[ ]{2,}", " ", text)

    # اصلاحات امن
    for old, new in SAFE_FIXES.items():
        text = text.replace(old, new)

    # فاصله قبل از علائم
    text = re.sub(
        r"\s+([،؛,:.!؟])",
        r"\1",
        text
    )

    # فاصله بعد از علائم
    text = re.sub(
        r"([،؛])(?=[^\s])",
        r"\1 ",
        text
    )

    return text.strip()


# ============================================================
# تشخیص خطوط غیرمفید / نویز OCR
# ============================================================

def is_noise_line(line):

    line = line.strip()

    if not line:
        return True

    # جداکننده‌ها
    if re.fullmatch(r"[-_=]{3,}", line):
        return True

    # شماره صفحه
    if re.fullmatch(r"صفحه\s*\d+", line):
        return True

    noise_patterns = [
        r"^[+_=\-\"'`]+$",
        r"^[+_=\-\"'`0-9]+$",
        r"^[اه]\s*\d+$",
        r"^\+?\s*\d+\s*[_\"']?$",
    ]

    for pattern in noise_patterns:

        if re.fullmatch(pattern, line):
            return True

    return False


# ============================================================
# الگوی تشخیص ماده
# ============================================================

ARTICLE_PATTERN = re.compile(
    r"^\s*(?:#+\s*)?"
    r"(ماده|مده|ماه|ماد)"
    r"\s*([0-9۰-۹]{1,2})"
    r"\s*[\.\:\-–—]?\s*(.*)$"
)


# ============================================================
# تشخیص ماده
# ============================================================

def normalize_number(number):

    table = str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹",
        "0123456789"
    )

    return int(
        number.translate(table)
    )


def detect_article(line):

    line = line.strip()

    match = ARTICLE_PATTERN.match(line)

    if not match:
        return None

    raw_number = match.group(2)
    title = match.group(3).strip()

    try:
        article_number = normalize_number(
            raw_number
        )
    except Exception:
        return None

    return {
        "number": article_number,
        "title": title
    }


# ============================================================
# جدا کردن ماده‌ای که به انتهای خط چسبیده
# ============================================================

def split_embedded_article(line):

    pattern = re.compile(
        r"^(.*\S)\s+(ماده|مده|ماه|ماد)\s*"
        r"([0-9۰-۹]{1,2})"
        r"\s*[\.\:\-–—]?\s*$"
    )

    match = pattern.match(
        line.strip()
    )

    if not match:
        return [line]

    before = match.group(1).strip()
    number = match.group(3)

    if len(before) < 20:
        return [line]

    article_number = normalize_number(
        number
    )

    return [
        before,
        f"ماده {article_number}"
    ]


# ============================================================
# تشخیص Header
#
# نکته مهم:
# قبلاً Header بر اساس score تشخیص داده می‌شد.
# این کار ممکن بود متن واقعی ماده را حذف کند.
#
# حالا فقط Headerهایی که:
# 1) واقعاً تکرار شده‌اند
# 2) و الگوی Header دارند
# حذف می‌شوند.
# ============================================================

HEADER_KEYWORDS = [
    "آیین‌نامه",
    "آییننامه",
    "مقررات آموزشی",
    "مقطع کارشناسی",
    "ورودی‌های",
    "ورودیها",
]


def normalize_for_header(text):

    text = normalize_text(text)

    # برای مقایسه Header فاصله‌ها را حذف می‌کنیم
    text = re.sub(r"\s+", "", text)

    return text


def build_repeated_headers(lines):

    normalized_lines = []

    for line in lines:

        line = normalize_text(line)

        if not line:
            continue

        normalized = normalize_for_header(
            line
        )

        normalized_lines.append(
            normalized
        )

    counter = Counter(
        normalized_lines
    )

    repeated_headers = set()

    for normalized, count in counter.items():

        if count < 2:
            continue

        # باید حداقل یکی از کلیدواژه‌های Header
        # را داشته باشد
        has_keyword = any(
            normalize_for_header(keyword)
            in normalized
            for keyword in HEADER_KEYWORDS
        )

        if has_keyword:

            repeated_headers.add(
                normalized
            )

    return repeated_headers


def is_header(line, repeated_headers):

    normalized = normalize_for_header(
        line
    )

    if not normalized:
        return False

    # اگر خودش ماده است، هرگز Header محسوب نشود
    if detect_article(line) is not None:
        return False

    # Header باید واقعاً تکرار شده باشد
    if normalized not in repeated_headers:
        return False

    # Headerهای خیلی طولانی را حذف نکن
    # چون ممکن است متن واقعی سند باشند.
    if len(line) > 180:
        return False

    return True


# ============================================================
# تشخیص شماره صفحه
# ============================================================

def extract_page(line):

    match = re.fullmatch(
        r"\s*صفحه\s*(\d+)\s*",
        line
    )

    if match:
        return int(match.group(1))

    return None


# ============================================================
# تشخیص بخش
# ============================================================

def detect_section(line):

    line = line.strip()

    line = re.sub(
        r"^#+\s*",
        "",
        line
    )

    match = re.match(
        r"^\s*(بخش\s+(?:نخست|اول|دوم|سوم|چهارم|پنجم|[\d۰-۹]+))"
        r"\s*[:：\-–—]?\s*(.*)$",
        line
    )

    if match:

        section_name = match.group(1).strip()
        title = match.group(2).strip()

        if title:
            return f"{section_name}: {title}"

        return section_name

    return None


# ============================================================
# تشخیص زیر‌بخش
# ============================================================

def detect_subsection(line):

    line = line.strip()

    line = re.sub(
        r"^#+\s*",
        "",
        line
    )

    patterns = [

        r"^[الفبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]"
        r"\s*[\)\-–—:]\s*(.+)$",

        r"^[الفبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]"
        r"\s*[\.\)]\s*(.+)$",
    ]

    for pattern in patterns:

        match = re.match(
            pattern,
            line
        )

        if match:

            title = match.group(1).strip()

            if len(title) < 180:
                return title

    return None


# ============================================================
# تقسیم متن به جملات
# ============================================================

def split_sentences(text):

    if not text:
        return []

    parts = re.split(
        r"(?<=[\.\!\؟؛])\s+",
        text
    )

    result = []

    for part in parts:

        part = part.strip()

        if part:
            result.append(part)

    return result


# ============================================================
# ساخت چانک‌های یک بخش
# ============================================================

def make_chunks(items, metadata):

    chunks = []

    current_parts = []
    current_pages = []

    def flush():

        nonlocal current_parts
        nonlocal current_pages

        if not current_parts:
            return

        text = " ".join(
            current_parts
        ).strip()

        if not text:

            current_parts = []
            current_pages = []

            return

        chunks.append({

            "text": text,

            "page_start": min(
                current_pages
            ),

            "page_end": max(
                current_pages
            ),

            **metadata
        })

        current_parts = []
        current_pages = []

    for item in items:

        text = item["text"]
        page = item["page"]

        sentences = split_sentences(
            text
        )

        if not sentences:
            sentences = [text]

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            proposed = " ".join(
                current_parts + [sentence]
            )

            if (
                len(proposed) > MAX_CHUNK_SIZE
                and current_parts
            ):

                old_text = " ".join(
                    current_parts
                )

                old_pages = list(
                    current_pages
                )

                flush()

                # ----------------------------
                # overlap
                # ----------------------------

                overlap_parts = []
                overlap_pages = []

                length = 0

                old_sentences = split_sentences(
                    old_text
                )

                # از انتهای chunk قبلی
                # جمله به جمله برمی‌گردیم
                for index in range(
                    len(old_sentences) - 1,
                    -1,
                    -1
                ):

                    old_sentence = old_sentences[
                        index
                    ]

                    if (
                        length + len(old_sentence)
                        > OVERLAP_SIZE
                    ):
                        break

                    overlap_parts.insert(
                        0,
                        old_sentence
                    )

                    # تلاش برای حفظ page
                    if index < len(old_pages):

                        overlap_pages.insert(
                            0,
                            old_pages[index]
                        )

                    length += len(
                        old_sentence
                    )

                current_parts.extend(
                    overlap_parts
                )

                current_pages.extend(
                    overlap_pages
                )

            current_parts.append(
                sentence
            )

            current_pages.append(
                page
            )

    flush()

    return chunks


# ============================================================
# خواندن فایل
# ============================================================

def read_document():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"فایل پیدا نشد:\n{INPUT_FILE}"
        )

    return INPUT_FILE.read_text(
        encoding="utf-8"
    )


# ============================================================
# ساختار سند
# ============================================================

def parse_document(text):

    lines = text.splitlines()

    # --------------------------------------------------------
    # Headerهای تکرارشونده را یک بار شناسایی می‌کنیم
    # --------------------------------------------------------

    repeated_headers = build_repeated_headers(
        lines
    )

    current_page = 1

    current_section = "متن عمومی"

    current_article = None
    current_article_title = ""

    current_items = []

    sections = []

    pre_article_items = []

    page_markers_found = 0

    detected_articles = []

    def save_current_article():

        nonlocal current_items

        if current_article is None:
            return

        if not current_items:
            return

        sections.append({

            "article": current_article,

            "article_title":
                current_article_title,

            "section":
                current_section,

            "items":
                current_items
        })

        current_items = []

    # ========================================================
    # پردازش خطوط
    # ========================================================

    for raw_line in lines:

        line = normalize_text(
            raw_line
        )

        if not line:
            continue

        # ----------------------------------------------------
        # صفحه
        # ----------------------------------------------------

        page = extract_page(
            line
        )

        if page is not None:

            current_page = page

            page_markers_found += 1

            continue

        # ----------------------------------------------------
        # نویز
        # ----------------------------------------------------

        if is_noise_line(line):
            continue

        # ----------------------------------------------------
        # جدا کردن ماده چسبیده
        #
        # این قسمت باید قبل از Header باشد.
        # ----------------------------------------------------

        split_lines = split_embedded_article(
            line
        )

        for subline in split_lines:

            subline = normalize_text(
                subline
            )

            if not subline:
                continue

            # =================================================
            # ماده
            #
            # بسیار مهم:
            # ماده قبل از Header تشخیص داده می‌شود.
            # =================================================

            article = detect_article(
                subline
            )

            if article:

                # ذخیره ماده قبلی
                save_current_article()

                # شروع ماده جدید
                current_article = article[
                    "number"
                ]

                current_article_title = article[
                    "title"
                ]

                current_items = []

                detected_articles.append(
                    current_article
                )

                # اگر عنوان ماده متن داشت
                if current_article_title:

                    current_items.append({

                        "text":
                            current_article_title,

                        "page":
                            current_page
                    })

                continue

            # =================================================
            # Header
            # =================================================

            if is_header(
                subline,
                repeated_headers
            ):
                continue

            # =================================================
            # بخش
            # =================================================

            section = detect_section(
                subline
            )

            if section:

                current_section = section

                continue

            # =================================================
            # زیر‌بخش
            # =================================================

            subsection = detect_subsection(
                subline
            )

            if subsection:

                if current_article is None:

                    pre_article_items.append({

                        "text":
                            subsection,

                        "page":
                            current_page
                    })

                else:

                    current_items.append({

                        "text":
                            subsection,

                        "page":
                            current_page
                    })

                continue

            # =================================================
            # متن عادی
            # =================================================

            item = {

                "text":
                    subline,

                "page":
                    current_page
            }

            if current_article is None:

                pre_article_items.append(
                    item
                )

            else:

                current_items.append(
                    item
                )

    # ========================================================
    # ذخیره آخرین ماده
    # ========================================================

    save_current_article()

    return (
        pre_article_items,
        sections,
        page_markers_found,
        detected_articles,
        repeated_headers
    )


# ============================================================
# نوع محتوای چانک
# ============================================================

def detect_content_type(
    text,
    article
):

    if article is None:

        return "general"

    if re.search(
        r"شیوه‌نامه\s*اجرایی",
        text
    ):

        return "executive_guideline"

    if re.search(
        r"تبصره",
        text
    ):

        return "note"

    if re.search(
        r"(?:^|\s)[0-9۰-۹]+\s*[\-\)]",
        text
    ):

        return "numbered_item"

    return "article"


# ============================================================
# ساخت همه چانک‌ها
# ============================================================

def build_all_chunks(
    pre_article_items,
    sections
):

    all_chunks = []

    # ========================================================
    # متن قبل از ماده اول
    # ========================================================

    if pre_article_items:

        general_metadata = {

            "document_id":
                DOCUMENT_ID,

            "article":
                None,

            "article_title":
                "",

            "section":
                "متن عمومی",

            "content_type":
                "general",

            "source":
                INPUT_FILE.name
        }

        general_chunks = make_chunks(

            pre_article_items,

            general_metadata
        )

        all_chunks.extend(
            general_chunks
        )

    # ========================================================
    # مواد
    # ========================================================

    for section in sections:

        article = section[
            "article"
        ]

        metadata = {

            "document_id":
                DOCUMENT_ID,

            "article":
                article,

            "article_title":
                section[
                    "article_title"
                ],

            "section":
                section[
                    "section"
                ],

            "content_type":
                "article",

            "source":
                INPUT_FILE.name
        }

        chunks = make_chunks(

            section[
                "items"
            ],

            metadata
        )

        all_chunks.extend(
            chunks
        )

    # ========================================================
    # شماره‌گذاری نهایی
    # ========================================================

    final_chunks = []

    chunk_id = 1

    # به جای dict معمولی بر اساس key،
    # ترتیب واقعی سند حفظ می‌شود.
    grouped = {}

    group_order = []

    for chunk in all_chunks:

        key = (
            chunk["article"],
            chunk["section"]
        )

        if key not in grouped:

            grouped[key] = []

            group_order.append(
                key
            )

        grouped[key].append(
            chunk
        )

    for key in group_order:

        group = grouped[key]

        total = len(group)

        for index, chunk in enumerate(
            group,
            start=1
        ):

            text = chunk[
                "text"
            ]

            content_type = detect_content_type(
                text,
                chunk["article"]
            )

            final_chunk = {

                "id":
                    chunk_id,

                "document_id":
                    chunk["document_id"],

                "text":
                    text,

                "article":
                    chunk["article"],

                "article_title":
                    chunk["article_title"],

                "section":
                    chunk["section"],

                "content_type":
                    content_type,

                "page_start":
                    chunk["page_start"],

                "page_end":
                    chunk["page_end"],

                "chunk_index":
                    index,

                "total_chunks":
                    total,

                "text_length":
                    len(text),

                "source":
                    chunk["source"]
            }

            final_chunks.append(
                final_chunk
            )

            chunk_id += 1

    return final_chunks


# ============================================================
# اعتبارسنجی مواد
# ============================================================

def validate_articles(
    chunks,
    detected_articles
):

    print()
    print("=" * 80)
    print("اعتبارسنجی شماره مواد")
    print("=" * 80)

    unique_detected = sorted(
        set(detected_articles)
    )

    print(
        f"مواد تشخیص‌داده‌شده در متن: "
        f"{unique_detected}"
    )

    chunk_articles = sorted(
        set(
            chunk["article"]
            for chunk in chunks
            if chunk["article"] is not None
        )
    )

    print(
        f"مواد موجود در خروجی Chunk: "
        f"{chunk_articles}"
    )

    if not unique_detected:

        print(
            "⚠️ هیچ ماده‌ای شناسایی نشده است."
        )

        return

    max_article = max(
        unique_detected
    )

    expected = set(
        range(
            1,
            max_article + 1
        )
    )

    detected_set = set(
        unique_detected
    )

    missing = sorted(
        expected - detected_set
    )

    if missing:

        print(
            "⚠️ هشدار: شماره مواد زیر "
            "در متن پیدا نشده‌اند:"
        )

        print(
            missing
        )

    else:

        print(
            "✅ شماره مواد از 1 تا "
            f"{max_article} بدون فاصله "
            "تشخیص داده شدند."
        )

    # بررسی تفاوت متن اولیه و خروجی
    chunk_set = set(
        chunk_articles
    )

    missing_from_chunks = sorted(
        detected_set - chunk_set
    )

    if missing_from_chunks:

        print(
            "⚠️ این مواد در متن شناسایی شدند "
            "اما در خروجی Chunk وجود ندارند:"
        )

        print(
            missing_from_chunks
        )

    else:

        print(
            "✅ تمام مواد تشخیص‌داده‌شده "
            "در خروجی Chunk نیز وجود دارند."
        )


# ============================================================
# اعتبارسنجی صفحات
# ============================================================

def validate_pages(
    chunks,
    page_markers_found
):

    print()
    print("=" * 80)
    print("اعتبارسنجی صفحات")
    print("=" * 80)

    if page_markers_found == 0:

        print(
            "⚠️ هیچ Page Markerای در "
            "output_clean2.txt پیدا نشد."
        )

        print(
            "⚠️ بنابراین page_start/page_end "
            "نمی‌توانند دقیق باشند."
        )

        return

    print(
        f"تعداد Page Markerها: "
        f"{page_markers_found}"
    )

    pages = set()

    for chunk in chunks:

        pages.add(
            chunk["page_start"]
        )

        pages.add(
            chunk["page_end"]
        )

    print(
        f"بازه صفحات استفاده‌شده: "
        f"{min(pages)} تا {max(pages)}"
    )

    invalid = []

    for chunk in chunks:

        if (
            chunk["page_start"]
            >
            chunk["page_end"]
        ):

            invalid.append(
                chunk["id"]
            )

    if invalid:

        print(
            "❌ Chunkهای دارای بازه صفحه نامعتبر:"
        )

        print(
            invalid
        )

    else:

        print(
            "✅ بازه صفحات Chunkها معتبر است."
        )


# ============================================================
# اعتبارسنجی طول Chunk
# ============================================================

def validate_chunk_sizes(chunks):

    print()
    print("=" * 80)
    print("اعتبارسنجی اندازه Chunk")
    print("=" * 80)

    oversized = []

    for chunk in chunks:

        if (
            chunk["text_length"]
            > MAX_CHUNK_SIZE
        ):

            oversized.append(
                (
                    chunk["id"],
                    chunk["text_length"]
                )
            )

    if oversized:

        print(
            "⚠️ Chunkهای بزرگ‌تر از حد مجاز:"
        )

        for chunk_id, length in oversized:

            print(
                f"  ID={chunk_id}: "
                f"{length} کاراکتر"
            )

    else:

        print(
            "✅ هیچ Chunkی بزرگ‌تر از "
            f"{MAX_CHUNK_SIZE} کاراکتر نیست."
        )


# ============================================================
# ذخیره JSON
# ============================================================

def save_json(chunks):

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            chunks,
            f,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# ذخیره JSONL
# ============================================================

def save_jsonl(chunks):

    with open(
        OUTPUT_JSONL,
        "w",
        encoding="utf-8"
    ) as f:

        for chunk in chunks:

            f.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                )
                + "\n"
            )


# ============================================================
# خروجی مخصوص Milvus
# ============================================================

def save_milvus_records(chunks):

    with open(
        OUTPUT_MILVUS,
        "w",
        encoding="utf-8"
    ) as f:

        for chunk in chunks:

            record = {

                "id":
                    chunk["id"],

                "text":
                    chunk["text"],

                "article":
                    chunk["article"],

                "article_title":
                    chunk["article_title"],

                "section":
                    chunk["section"],

                "content_type":
                    chunk["content_type"],

                "page_start":
                    chunk["page_start"],

                "page_end":
                    chunk["page_end"],

                "chunk_index":
                    chunk["chunk_index"],

                "total_chunks":
                    chunk["total_chunks"],

                "source":
                    chunk["source"]
            }

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )


# ============================================================
# خروجی TXT
# ============================================================

def save_txt(chunks):

    with open(
        OUTPUT_TXT,
        "w",
        encoding="utf-8"
    ) as f:

        for chunk in chunks:

            f.write(
                "=" * 80
            )

            f.write("\n")

            f.write(
                f"Chunk ID: "
                f"{chunk['id']}\n"
            )

            f.write(
                f"ماده: "
                f"{chunk['article']}\n"
            )

            f.write(
                f"عنوان ماده: "
                f"{chunk['article_title']}\n"
            )

            f.write(
                f"بخش: "
                f"{chunk['section']}\n"
            )

            f.write(
                f"نوع محتوا: "
                f"{chunk['content_type']}\n"
            )

            f.write(
                f"صفحه: "
                f"{chunk['page_start']}"
                f"-"
                f"{chunk['page_end']}\n"
            )

            f.write(
                f"قسمت: "
                f"{chunk['chunk_index']}"
                f"/"
                f"{chunk['total_chunks']}\n"
            )

            f.write(
                f"طول: "
                f"{chunk['text_length']}\n"
            )

            f.write(
                "-" * 80
            )

            f.write("\n")

            f.write(
                chunk["text"]
            )

            f.write("\n\n")


# ============================================================
# گزارش نهایی
# ============================================================

def print_report(chunks):

    print()
    print("=" * 80)
    print("گزارش نهایی Chunking")
    print("=" * 80)

    print(
        f"تعداد کل چانک‌ها: "
        f"{len(chunks)}"
    )

    if not chunks:

        print(
            "❌ هیچ چانکی ساخته نشد."
        )

        return

    lengths = [
        chunk["text_length"]
        for chunk in chunks
    ]

    print(
        f"حداقل طول: "
        f"{min(lengths)}"
    )

    print(
        f"حداکثر طول: "
        f"{max(lengths)}"
    )

    print(
        f"میانگین طول: "
        f"{sum(lengths) // len(lengths)}"
    )

    print()
    print("توزیع مواد:")

    article_counter = Counter()

    for chunk in chunks:

        article = chunk[
            "article"
        ]

        if article is None:

            key = "عمومی"

        else:

            key = f"ماده {article}"

        article_counter[
            key
        ] += 1

    for article, count in sorted(
        article_counter.items()
    ):

        print(
            f"  {article}: "
            f"{count} چانک"
        )

    print()
    print("نمونه چانک‌ها:")
    print("-" * 80)

    for chunk in chunks[:5]:

        print(

            f"ID={chunk['id']} | "

            f"ماده={chunk['article']} | "

            f"صفحه="
            f"{chunk['page_start']}"
            f"-"
            f"{chunk['page_end']} | "

            f"طول="
            f"{chunk['text_length']}"
        )

        preview = chunk[
            "text"
        ][:180]

        print(preview)

        if len(
            chunk["text"]
        ) > 180:

            print("...")

        print(
            "-" * 80
        )

    print()
    print("فایل‌های ساخته‌شده:")

    print(
        f"  {OUTPUT_JSON.name}"
    )

    print(
        f"  {OUTPUT_JSONL.name}"
    )

    print(
        f"  {OUTPUT_MILVUS.name}"
    )

    print(
        f"  {OUTPUT_TXT.name}"
    )

    print("=" * 80)


# ============================================================
# اجرای اصلی
# ============================================================

def main():

    print("=" * 80)
    print("شروع Chunking سند")
    print("=" * 80)

    print(
        f"فایل ورودی: "
        f"{INPUT_FILE.name}"
    )

    text = read_document()

    print(
        f"تعداد کاراکترهای ورودی: "
        f"{len(text)}"
    )

    (
        pre_article_items,
        sections,
        page_markers_found,
        detected_articles,
        repeated_headers
    ) = parse_document(
        text
    )

    print(
        f"تعداد مواد تشخیص‌داده‌شده: "
        f"{len(sections)}"
    )

    print(
        f"تعداد Headerهای تکراری حذف‌شده: "
        f"{len(repeated_headers)}"
    )

    print(
        f"تعداد Page Markerها: "
        f"{page_markers_found}"
    )

    print(
        "ساخت چانک‌ها..."
    )

    chunks = build_all_chunks(
        pre_article_items,
        sections
    )

    # ========================================================
    # ذخیره خروجی‌ها
    # ========================================================

    save_json(chunks)

    save_jsonl(chunks)

    save_milvus_records(chunks)

    save_txt(chunks)

    # ========================================================
    # اعتبارسنجی
    # ========================================================

    validate_articles(
        chunks,
        detected_articles
    )

    validate_pages(
        chunks,
        page_markers_found
    )

    validate_chunk_sizes(
        chunks
    )

    # ========================================================
    # گزارش
    # ========================================= ===============

    print_report(
        chunks
    )


if __name__ == "__main__":

    main()