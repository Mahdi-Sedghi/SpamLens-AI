import base64
import html
import quopri

import email
from email.header import decode_header
import imaplib
import re
from dataclasses import dataclass

from src.language import detect_language
from src.search import KeywordBestFirstSearcher


@dataclass
class ScannedEmail:
    uid: str
    sender: str
    subject: str
    body: str
    language: str       # "english", "persian", "unknown"
    status: str         # "spam", "ham", "unsupported"
    spam_prob: float
    top_keywords: list[str]


def _decode_mime_header(raw_value: str | None) -> str:
    if not raw_value:
        return "(No Subject)"
    parts = decode_header(raw_value)
    decoded = []
    for text, charset in parts:
        if isinstance(text, bytes):
            decoded.append(text.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(str(text))
    return "".join(decoded).strip()


def _extract_plain_body(msg: email.message.Message) -> str:
    """Extract plain text body (falling back to stripped HTML if needed)."""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace").strip()
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    html = payload.decode(charset, errors="replace")
                    return re.sub(r"<[^>]+>", " ", html).strip()
        return ""
    payload = msg.get_payload(decode=True)
    if not payload:
        return ""
    charset = msg.get_content_charset() or "utf-8"
    text = payload.decode(charset, errors="replace")
    if msg.get_content_type() == "text/html":
        text = re.sub(r"<[^>]+>", " ", text)
    return text.strip()


def _decode_raw_body(raw_body: bytes) -> str:
    """Decode MIME quoted-printable / base64 chunks and strip HTML/CSS noise."""
    text = raw_body.decode("utf-8", errors="replace")

    # Decode quoted-printable (e.g. =D8=B3=D9=84=D8=A7=D9=85)
    if "=D8" in text or "=D9" in text or "=3D" in text:
        try:
            text = quopri.decodestring(raw_body).decode("utf-8", errors="replace")
        except Exception:
            pass

    # Decode base64 MIME blocks if present
    b64_blocks = re.findall(r"(?:[A-Za-z0-9+/]{40,}\r?\n?)+={0,2}", text)
    decoded_parts = []
    for block in b64_blocks:
        cleaned_b64 = re.sub(r"\s+", "", block)
        try:
            decoded_bytes = base64.b64decode(cleaned_b64, validate=False)
            decoded_str = decoded_bytes.decode("utf-8", errors="ignore")
            if decoded_str.strip():
                decoded_parts.append(decoded_str)
        except Exception:
            pass
    if decoded_parts:
        text = text + "\n" + "\n".join(decoded_parts)

    # Remove <style>/<script> blocks, HTML tags, and unescape HTML entities
    text = re.sub(r"<(style|script)[^>]*>.*?</\1>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def scan_inbox_readonly(
    imap_host: str,
    email_address: str,
    app_password: str,
    searcher: KeywordBestFirstSearcher,
    limit: int = 20,
    top_k: int = 5,
    timeout: int = 12,
) -> dict:
    """Connect to IMAP inbox in READ-ONLY mode, decode MIME text, and skip non-English emails."""
    mail = imaplib.IMAP4_SSL(imap_host, 993, timeout=timeout)
    try:
        mail.login(email_address, app_password.replace(" ", "").strip())
        status, _ = mail.select("INBOX", readonly=True)
        if status != "OK":
            raise RuntimeError("Could not open INBOX in read-only mode.")

        _, data = mail.search(None, "ALL")
        all_ids = data[0].split()
        recent_ids = list(reversed(all_ids[-limit:]))

        results: list[ScannedEmail] = []
        counts = {"total": 0, "spam": 0, "ham": 0, "unsupported": 0}

        for msg_id in recent_ids:
            _, msg_data = mail.fetch(
                msg_id, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT)] BODY.PEEK[TEXT]<0.8192>)"
            )
            if not msg_data:
                continue

            raw_header, raw_body = b"", b""
            for part in msg_data:
                if isinstance(part, tuple):
                    meta = part[0].upper()
                    if b"HEADER" in meta:
                        raw_header = part[1]
                    elif b"TEXT" in meta:
                        raw_body = part[1]

            hdr_msg = email.message_from_bytes(raw_header)
            subject = _decode_mime_header(hdr_msg.get("Subject"))
            sender = _decode_mime_header(hdr_msg.get("From"))
            body_text = _decode_raw_body(raw_body)
            full_text = f"{subject}\n{body_text}".strip()

            # Check subject first (fastest catch for Persian), then full decoded text
            subj_lang = detect_language(subject)
            lang = "persian" if subj_lang == "persian" else detect_language(full_text)
            counts["total"] += 1

            if lang != "english":
                counts["unsupported"] += 1
                results.append(
                    ScannedEmail(
                        uid=msg_id.decode(errors="ignore"),
                        sender=sender,
                        subject=subject,
                        body=full_text,
                        language=lang,
                        status="unsupported",
                        spam_prob=0.0,
                        top_keywords=[],
                    )
                )
                continue

            res = searcher.search(full_text, top_k=top_k)
            pred = res["prediction"]
            label = pred["label"]
            counts[label] += 1
            results.append(
                ScannedEmail(
                    uid=msg_id.decode(errors="ignore"),
                    sender=sender,
                    subject=subject,
                    body=full_text,
                    language="english",
                    status=label,
                    spam_prob=pred["probabilities"]["spam"],
                    top_keywords=[kw.word for kw in res["keywords"]],
                )
            )

        return {"counts": counts, "emails": results}
    finally:
        try:
            mail.close()
        except Exception:
            pass
        mail.logout()