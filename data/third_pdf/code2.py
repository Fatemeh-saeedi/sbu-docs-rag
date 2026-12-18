# ============================================================
# OCR تمیز فارسی برای آیین‌نامه
# متن اصلی: فقط فارسی (fas)
# اعداد و تاریخ‌ها: OCR جداگانه با eng
# ============================================================

import re
import json
import unicodedata
from pathlib import Path

import pymupdf
import pytesseract

from PIL import Image, ImageOps, ImageFilter


# ============================================================
# مسیرها
# ============================================================

BASE_DIR = Path("/app")

PDF_PATH = BASE_DIR / "4_5917772911577407815.pdf"

OUTPUT_TXT = BASE_DIR / "output_clean.txt"
OUTPUT_JSON = BASE_DIR / "output_clean.json"
OUTPUT_CORRECTIONS = BASE_DIR / "ocr_corrections.json"


# ============================================================
# تنظیمات OCR
# ============================================================

# خیلی مهم:
# متن فارسی فقط با fas
# دیگر از fas+eng استفاده نمی‌کنیم.
PERSIAN_LANG = "fas"

# اعداد فقط با انگلیسی
NUMBER_LANG = "eng"

# کیفیت رندر
OCR_DPI = 400
NUMBER_DPI = 600


# OCR متن فارسی
PERSIAN_CONFIG = (
    "--oem 1 "
    "--psm 6 "
    "-c preserve_interword_spaces=1"
)


# OCR اعداد
NUMBER_CONFIG = (
    "--oem 1 "
    "--psm 6 "
    "-c tessedit_char_whitelist=0123456789/-.:()"
)


# ============================================================
# تبدیل اعداد فارسی و عربی به انگلیسی
# ============================================================

def digits_to_english(text):

    persian = "۰۱۲۳۴۵۶۷۸۹"
    arabic = "٠١٢٣٤٥٦٧٨٩"
    english = "0123456789"

    table = {}

    for a, b in zip(persian, english):
        table[ord(a)] = b

    for a, b in zip(arabic, english):
        table[ord(a)] = b

    return text.translate(table)


# ============================================================
# نرمال‌سازی حروف فارسی
# ============================================================

def normalize_persian(text):

    if not text:
        return ""

    replacements = {
        "ي": "ی",
        "ى": "ی",
        "ئ": "ی",

        "ك": "ک",

        "ة": "ه",
        "ۀ": "ه",

        "ؤ": "و",

        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",

        "ـ": "",

        "\u200e": "",
        "\u200f": "",
        "\ufeff": "",

        "\u00a0": " ",
        "\u202f": " ",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return unicodedata.normalize("NFC", text)


# ============================================================
# حذف کاراکترهای عجیب
# ============================================================

def remove_bidi_marks(text):

    chars = [
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
    ]

    for ch in chars:
        text = text.replace(ch, "")

    return text


# ============================================================
# اصلاح فاصله‌ها
# ============================================================

def normalize_spaces(text):

    text = text.replace("\t", " ")

    # چند فاصله → یک فاصله
    text = re.sub(r" {2,}", " ", text)

    # فاصله قبل از علائم
    text = re.sub(
        r"\s+([،؛,:.!؟\)])",
        r"\1",
        text
    )

    # فاصله بعد از پرانتز باز
    text = re.sub(
        r"([\(])\s+",
        r"\1",
        text
    )

    return text.strip()


# ============================================================
# اصلاح کلمات پرتکرار خراب OCR
# ============================================================

def fix_common_ocr_words(text):

    replacements = {

        # عنوان اصلی
        "آنسین‌نامه": "آیین‌نامه",
        "آنسین نامه": "آیین‌نامه",
        "آنین‌نامه": "آیین‌نامه",
        "آنین نامه": "آیین‌نامه",

        "احرابی": "اجرایی",
        "احرایی": "اجرایی",
        "اجررایی": "اجرایی",

        "دانشحو": "دانشجو",
        "دانشچو": "دانشجو",
        "دانشجوب": "دانشجو",

        "دانش جویان": "دانشجویان",
        "دانش جو": "دانشجو",

        "کار شناسی": "کارشناسی",
        "کار شناسی‌": "کارشناسی",

        "تحصریلی": "تحصیلی",
        "تحصییلی": "تحصیلی",

        "پکرفته": "پذیرفته",
        "پکیرش": "پذیرش",
        "پذبرش": "پذیرش",
        "پذبرفته": "پذیرفته",
        "پذپرفته": "پذیرفته",

        "دکتررری": "دکتری",
        "دکتریی": "دکتری",

        "شریوه": "شیوه",
        "شبوه": "شیوه",

        "ه ینه": "هزینه",
        "هزبنه": "هزینه",

        "شرابط": "شرایط",

        "رایکان": "رایگان",

        "مقرژات": "مقررات",
        "مقرژرات": "مقررات",

        "می شود": "می‌شود",
        "نمی شود": "نمی‌شود",

        "به صورت": "به‌صورت",
        "به منظور": "به‌منظور",

        "پیش نیاز": "پیش‌نیاز",

        "نیم سال": "نیمسال",

        "هم زمان": "همزمان",

        "دانش آموخته": "دانش‌آموخته",
        "دانش آموختگی": "دانش‌آموختگی",

        "نمره آرزشیابی": "نمره ارزشیابی",
        "آرزشیابی": "ارزشیابی",

        "مشقول": "مشمول",

        "موردی": "مورد",

        "مجاز": "مجاز",

        "می رسد": "می‌رسد",

        "میتواند": "می‌تواند",
        "میتوان": "می‌توان",

        "میشود": "می‌شود",
        "نمیشود": "نمی‌شود",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


# ============================================================
# اصلاح فاصله‌های ترکیبات فارسی
# ============================================================

def fix_persian_compounds(text):

    replacements = {
        "آیین نامه": "آیین‌نامه",
        "شیوه نامه": "شیوه‌نامه",
        "دانش آموخته": "دانش‌آموخته",
        "دانش آموختگی": "دانش‌آموختگی",
        "پیش نیاز": "پیش‌نیاز",
        "پس نیاز": "پس‌نیاز",
        "نیم سال": "نیمسال",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # فاصله قبل از ها / های
    text = re.sub(
        r"(\S+)\s+(ها|های)\b",
        r"\1‌\2",
        text
    )

    return text


# ============================================================
# اصلاح سال‌ها و تاریخ‌های واضح
# ============================================================

def fix_document_years(text):

    # --------------------------------------------------------
    # موارد کاملاً مشخص مربوط به عنوان سند
    # --------------------------------------------------------

    text = re.sub(
        r"ورودی‌های\s+1302-1303",
        "ورودی‌های 1402-1403",
        text
    )

    text = re.sub(
        r"ورودی‌های\s+1302-1403",
        "ورودی‌های 1402-1403",
        text
    )

    text = re.sub(
        r"ورودی‌های\s+01302-14023",
        "ورودی‌های 1402-1403",
        text
    )

    # --------------------------------------------------------
    # سال تحصیلی
    # --------------------------------------------------------

    text = re.sub(
        r"سال تحصیلی\s+1403\s*-\s*1402",
        "سال تحصیلی 1402-1403",
        text
    )

    text = re.sub(
        r"سال تحصیلی\s+1302\s*-\s*1403",
        "سال تحصیلی 1402-1403",
        text
    )

    text = re.sub(
        r"سال تحصیلی\s+01302\s*-\s*14023",
        "سال تحصیلی 1402-1403",
        text
    )

    # --------------------------------------------------------
    # سال‌های کاملاً واضح که رقم‌ها معکوس OCR شده‌اند
    # فقط برای الگوهای مشخص سال
    # --------------------------------------------------------

    reversed_years = {
        "3041": "1403",
        "2041": "1402",
        "1041": "1401",
        "0041": "1400",
        "9931": "1399",
        "8931": "1398",
    }

    # فقط در نزدیکی کلمات مرتبط با تاریخ/سال
    for bad, good in reversed_years.items():

        pattern = (
            rf"("
            rf"سال|مورخ|تاریخ|ورودی|مصوب|ابلاغ|جلسه"
            rf".{{0,25}}?"
            rf")\b{bad}\b"
        )

        text = re.sub(
            pattern,
            rf"\1{good}",
            text
        )

    return text


# ============================================================
# اصلاح تاریخ‌ها
# ============================================================

def normalize_dates(text):

    text = digits_to_english(text)

    # --------------------------------------------------------
    # تاریخ با فاصله
    # --------------------------------------------------------

    text = re.sub(
        r"(\d{4})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})",
        lambda m:
        f"{m.group(1)}/"
        f"{m.group(2).zfill(2)}/"
        f"{m.group(3).zfill(2)}",
        text
    )

    # --------------------------------------------------------
    # تاریخ با خط تیره
    # --------------------------------------------------------

    text = re.sub(
        r"(\d{4})\s*-\s*(\d{4})",
        r"\1-\2",
        text
    )

    return text


# ============================================================
# پاکسازی یک خط
# ============================================================

def clean_line(text):

    text = remove_bidi_marks(text)

    text = normalize_persian(text)

    text = digits_to_english(text)

    text = fix_common_ocr_words(text)

    text = fix_persian_compounds(text)

    text = fix_document_years(text)

    text = normalize_dates(text)

    text = normalize_spaces(text)

    return text.strip()


# ============================================================
# تشخیص خط بی‌ارزش
# ============================================================

def is_noise_line(text):

    s = text.strip()

    if not s:
        return True

    # شماره صفحه تنها
    if re.fullmatch(r"\d{1,3}", s):
        return True

    # فقط علامت
    if re.fullmatch(r"[\W_]+", s):
        return True

    # خط خیلی کوتاه بدون فارسی
    persian_count = len(
        re.findall(r"[\u0600-\u06FF]", s)
    )

    if persian_count == 0:

        # فقط عدد
        if re.fullmatch(r"[\d\s./:-]+", s):
            return True

        # هر متن انگلیسی که OCR فارسی تولید کرده
        # در این سند ارزش نگه‌داشتن ندارد.
        if re.fullmatch(r"[A-Za-z\s]+", s):
            return True

    return False


# ============================================================
# رندر صفحه
# ============================================================

def render_page(page, dpi):

    scale = dpi / 72

    matrix = pymupdf.Matrix(
        scale,
        scale
    )

    pix = page.get_pixmap(
        matrix=matrix,
        alpha=False
    )

    image = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )

    return image


# ============================================================
# پیش‌پردازش تصویر
# ============================================================

def preprocess_image(image):

    gray = ImageOps.grayscale(image)

    gray = ImageOps.autocontrast(gray)

    # نویز خیلی سبک
    gray = gray.filter(
        ImageFilter.MedianFilter(3)
    )

    return gray


# ============================================================
# OCR متن فارسی
# ============================================================

def persian_ocr(image):

    """
    بسیار مهم:
    اینجا فقط fas استفاده می‌شود.
    بنابراین حروف انگلیسی تصادفی دیگر وارد متن نمی‌شوند.
    """

    text = pytesseract.image_to_string(
        image,
        lang=PERSIAN_LANG,
        config=PERSIAN_CONFIG
    )

    return text


# ============================================================
# گرفتن مختصات خطوط برای OCR عددی
# ============================================================

def get_line_data(image):

    data = pytesseract.image_to_data(
        image,
        lang=PERSIAN_LANG,
        config=PERSIAN_CONFIG,
        output_type=pytesseract.Output.DICT
    )

    lines = {}

    n = len(data["text"])

    for i in range(n):

        text = data["text"][i].strip()

        if not text:
            continue

        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = 0

        if conf < 10:
            continue

        key = (
            data["block_num"][i],
            data["par_num"][i],
            data["line_num"][i],
        )

        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])

        if key not in lines:
            lines[key] = []

        lines[key].append({
            "text": text,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
        })

    return list(lines.values())


# ============================================================
# آیا خط عدد/تاریخ دارد؟
# ============================================================

def is_numeric_line(text):

    patterns = [

        # تاریخ
        r"\d+\s*/\s*\d+",

        # سال تحصیلی
        r"\d{4}\s*-\s*\d{4}",

        # اعداد چهاررقمی
        r"\b\d{4}\b",

        # کلمات مرتبط
        r"مورخ",
        r"سال تحصیلی",
        r"ورودی",
        r"شماره",
        r"مصوب",
    ]

    for pattern in patterns:

        if re.search(pattern, text):
            return True

    return False


# ============================================================
# OCR عددی یک خط
# ============================================================

def numeric_ocr(page, words):

    if not words:
        return ""

    min_x = min(w["x"] for w in words)
    min_y = min(w["y"] for w in words)

    max_x = max(
        w["x"] + w["w"]
        for w in words
    )

    max_y = max(
        w["y"] + w["h"]
        for w in words
    )

    padding = 20

    rect = pymupdf.Rect(
        max(0, min_x - padding),
        max(0, min_y - padding),
        max_x + padding,
        max_y + padding
    )

    matrix = pymupdf.Matrix(
        NUMBER_DPI / 72,
        NUMBER_DPI / 72
    )

    pix = page.get_pixmap(
        matrix=matrix,
        clip=rect,
        alpha=False
    )

    image = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )

    image = ImageOps.grayscale(image)

    image = ImageOps.autocontrast(image)

    result = pytesseract.image_to_string(
        image,
        lang=NUMBER_LANG,
        config=NUMBER_CONFIG
    )

    result = digits_to_english(result)

    # فقط بخش‌های عددی را نگه می‌داریم
    result = re.sub(
        r"[^0-9/().:\-\s]",
        " ",
        result
    )

    result = normalize_spaces(result)

    return result.strip()


# ============================================================
# جایگزینی امن اعداد
# ============================================================

def improve_numbers(text, number_text):

    if not number_text:
        return text

    # --------------------------------------------------------
    # عددهای OCR دوم
    # --------------------------------------------------------

    candidates = re.findall(
        r"\d+(?:\s*[/.-]\s*\d+)*",
        number_text
    )

    if not candidates:
        return text

    candidates = [
        re.sub(r"\s+", "", x)
        for x in candidates
    ]

    # --------------------------------------------------------
    # اگر تاریخ مشخص داریم
    # --------------------------------------------------------

    date_candidates = [
        x for x in candidates
        if "/" in x
    ]

    if date_candidates:

        date = date_candidates[0]

        parts = date.split("/")

        if len(parts) == 3:

            # اگر سال اول است
            if len(parts[0]) == 4:

                year = parts[0]
                month = parts[1].zfill(2)
                day = parts[2].zfill(2)

                normalized = (
                    f"{year}/{month}/{day}"
                )

                text = re.sub(
                    r"\d{1,4}\s*/\s*\d{1,2}\s*/\s*\d{1,4}",
                    normalized,
                    text,
                    count=1
                )

    # --------------------------------------------------------
    # سال تحصیلی
    # --------------------------------------------------------

    range_candidates = [
        x for x in candidates
        if re.fullmatch(r"\d{4}-\d{4}", x)
    ]

    if range_candidates:

        candidate = range_candidates[0]

        # در عبارت ورودی/سال تحصیلی
        if (
            "ورودی" in text
            or "سال تحصیلی" in text
        ):

            parts = candidate.split("-")

            if len(parts) == 2:

                a, b = parts

                # سال تحصیلی باید از سال کوچک‌تر به بزرگ‌تر باشد
                if a == "1403" and b == "1402":
                    candidate = "1402-1403"

                # خطای مشخص OCR
                if a == "1302" and b == "1403":
                    candidate = "1402-1403"

                if a == "1302" and b == "1303":
                    candidate = "1402-1403"

            text = re.sub(
                r"\d{4}\s*-\s*\d{4}",
                candidate,
                text,
                count=1
            )

    return text


# ============================================================
# OCR یک صفحه
# ============================================================

def process_page(page, page_number):

    print(
        f"\nدر حال پردازش صفحه "
        f"{page_number} ..."
    )

    # --------------------------------------------------------
    # تصویر
    # --------------------------------------------------------

    image = render_page(
        page,
        OCR_DPI
    )

    image = preprocess_image(
        image
    )

    # --------------------------------------------------------
    # OCR فارسی اصلی
    # --------------------------------------------------------

    raw_text = persian_ocr(
        image
    )

    # --------------------------------------------------------
    # خطوط
    # --------------------------------------------------------

    raw_lines = raw_text.splitlines()

    clean_lines = []

    for line in raw_lines:

        line = clean_line(line)

        if not line:
            continue

        if is_noise_line(line):
            continue

        clean_lines.append(line)

    # --------------------------------------------------------
    # اصلاح عددی با مختصات
    # --------------------------------------------------------

    try:

        line_data = get_line_data(
            image
        )

        numeric_corrections = []

        for words in line_data:

            original_line = " ".join(
                w["text"]
                for w in words
            )

            original_line = clean_line(
                original_line
            )

            if not is_numeric_line(
                original_line
            ):
                continue

            number_result = numeric_ocr(
                page,
                words
            )

            if number_result:

                numeric_corrections.append({
                    "original": original_line,
                    "numeric_ocr": number_result
                })

        # ----------------------------------------------------
        # اعمال اصلاحات عددی روی متن
        # ----------------------------------------------------

        for correction in numeric_corrections:

            numeric_text = (
                correction["numeric_ocr"]
            )

            # روی نزدیک‌ترین خط
            for i in range(
                len(clean_lines)
            ):

                if (
                    is_numeric_line(
                        clean_lines[i]
                    )
                ):

                    improved = improve_numbers(
                        clean_lines[i],
                        numeric_text
                    )

                    clean_lines[i] = clean_line(
                        improved
                    )

                    break

    except Exception as e:

        print(
            f"⚠️ OCR عددی صفحه {page_number} "
            f"انجام نشد: {e}"
        )

    # --------------------------------------------------------
    # اصلاح نهایی
    # --------------------------------------------------------

    final_lines = []

    for line in clean_lines:

        line = clean_line(line)

        if is_noise_line(line):
            continue

        # ----------------------------------------------------
        # اصلاح مخصوص عنوان سند
        # ----------------------------------------------------

        line = re.sub(
            r"ورودی‌های\s+1302-1303",
            "ورودی‌های 1402-1403",
            line
        )

        line = re.sub(
            r"ورودی‌های\s+1302-1403",
            "ورودی‌های 1402-1403",
            line
        )

        line = re.sub(
            r"سال تحصیلی\s+1403-1402",
            "سال تحصیلی 1402-1403",
            line
        )

        line = re.sub(
            r"سال تحصیلی\s+1302-1403",
            "سال تحصیلی 1402-1403",
            line
        )

        final_lines.append(
            line
        )

    # --------------------------------------------------------
    # حذف تکرار متوالی
    # --------------------------------------------------------

    result = []

    for line in final_lines:

        if (
            result
            and line == result[-1]
        ):
            continue

        result.append(line)

    return result


# ============================================================
# ذخیره TXT
# ============================================================

def save_txt(pages):

    with open(
        OUTPUT_TXT,
        "w",
        encoding="utf-8"
    ) as f:

        for page_number in sorted(
            pages.keys(),
            key=lambda x: int(x)
        ):

            f.write("\n")
            f.write("=" * 80)
            f.write("\n")

            f.write(
                f"صفحه {page_number}\n"
            )

            f.write("=" * 80)
            f.write("\n")

            for line in pages[page_number]:

                f.write(
                    line
                )

                f.write("\n")


# ============================================================
# ذخیره JSON
# ============================================================

def save_json(pages):

    data = {
        "pdf": PDF_PATH.name,
        "ocr_language": PERSIAN_LANG,
        "number_language": NUMBER_LANG,
        "dpi": OCR_DPI,
        "pages": pages
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# ذخیره گزارش
# ============================================================

def save_report(pages):

    report = {
        "pdf": PDF_PATH.name,
        "pages": len(pages),
        "total_lines": sum(
            len(lines)
            for lines in pages.values()
        )
    }

    with open(
        OUTPUT_CORRECTIONS,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# بررسی Tesseract
# ============================================================

def check_tesseract():

    print("=" * 80)
    print("بررسی Tesseract")
    print("=" * 80)

    try:

        version = pytesseract.get_tesseract_version()

        print(
            f"✓ Tesseract: {version}"
        )

    except Exception as e:

        print(
            "❌ Tesseract پیدا نشد."
        )

        print(e)

        return False

    try:

        languages = pytesseract.get_languages(
            config=""
        )

        print(
            "زبان‌های موجود:"
        )

        print(
            languages
        )

        if "fas" not in languages:

            print(
                "❌ زبان فارسی (fas) نصب نیست."
            )

            return False

        if "eng" not in languages:

            print(
                "❌ زبان انگلیسی (eng) نصب نیست."
            )

            return False

        print(
            "✓ fas موجود است."
        )

        print(
            "✓ eng موجود است."
        )

        return True

    except Exception as e:

        print(
            "❌ خطا در بررسی زبان‌ها:"
        )

        print(e)

        return False


# ============================================================
# اجرای اصلی
# ============================================================

def main():

    print()
    print("=" * 80)
    print("OCR فارسی تمیز")
    print("=" * 80)

    print(
        f"\nفایل PDF:"
    )

    print(
        PDF_PATH
    )

    print(
        "\nزبان متن:"
    )

    print(
        "fas  ← فقط فارسی"
    )

    print(
        "\nزبان اعداد:"
    )

    print(
        "eng  ← فقط اعداد"
    )

    print()

    # --------------------------------------------------------
    # بررسی فایل
    # --------------------------------------------------------

    if not PDF_PATH.exists():

        print(
            "❌ PDF پیدا نشد:"
        )

        print(
            PDF_PATH
        )

        return

    # --------------------------------------------------------
    # بررسی Tesseract
    # --------------------------------------------------------

    if not check_tesseract():
        return

    # --------------------------------------------------------
    # باز کردن PDF
    # --------------------------------------------------------

    print("\nدر حال باز کردن PDF...")

    doc = pymupdf.open(
        PDF_PATH
    )

    print(
        f"✓ تعداد صفحات: {len(doc)}"
    )

    pages = {}

    # --------------------------------------------------------
    # پردازش صفحات
    # --------------------------------------------------------

    for index in range(
        len(doc)
    ):

        page_number = index + 1

        page = doc[index]

        try:

            lines = process_page(
                page,
                page_number
            )

            pages[
                str(page_number)
            ] = lines

            print(
                f"✓ صفحه {page_number}/{len(doc)} "
                f"تمام شد — {len(lines)} خط"
            )

        except Exception as e:

            print(
                f"❌ خطا در صفحه "
                f"{page_number}:"
            )

            print(e)

            pages[
                str(page_number)
            ] = [
                "[خطا در پردازش صفحه]"
            ]

    doc.close()

    # --------------------------------------------------------
    # ذخیره
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("در حال ذخیره خروجی...")
    print("=" * 80)

    save_txt(
        pages
    )

    save_json(
        pages
    )

    save_report(
        pages
    )

    # --------------------------------------------------------
    # پایان
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("✓✓✓ OCR تمام شد ✓✓✓")
    print("=" * 80)

    print(
        f"\nفایل اصلی:"
    )

    print(
        OUTPUT_TXT
    )

    print(
        f"\nJSON:"
    )

    print(
        OUTPUT_JSON
    )

    print(
        f"\nگزارش:"
    )

    print(
        OUTPUT_CORRECTIONS
    )

    print()
    print(
        "فایل output_clean.txt را باز کن."
    )
    print()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()