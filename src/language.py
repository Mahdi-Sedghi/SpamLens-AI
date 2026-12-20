import re

# محدوده کاراکترهای فارسی و عربی در یونیکد
PERSIAN_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """Detect whether text is primarily English, Persian, or Unsupported."""
    fa_count = len(PERSIAN_ARABIC_RE.findall(text))
    en_count = len(LATIN_RE.findall(text))

    if fa_count == 0 and en_count == 0:
        return "unknown"
    if fa_count > 0 and fa_count >= en_count * 0.25:
        return "persian"
    if en_count > 0:
        return "english"
    return "unknown"