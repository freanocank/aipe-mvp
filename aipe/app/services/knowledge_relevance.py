"""Filter localization guidance by its subject, not its file's language pair."""
from __future__ import annotations

import re

from app.schemas.rag import RAGSearchResult

_LANGUAGE_NAMES = {
    "zh": r"中文|汉语|漢語|简体中文|繁體中文|\bChinese\b|\bMandarin\b",
    "en": r"英语|英文|英語|\bEnglish\b",
    "ja": r"日语|日文|日語|日本語|\bJapanese\b",
    "ko": r"韩语|韩文|韓語|한국어|\bKorean\b",
    "de": r"德语|德文|德語|\bGerman\b|\bDeutsch\b",
    "fr": r"法语|法文|法語|\bFrench\b|\bFrançais\b",
    "ru": r"俄语|俄文|俄語|\bRussian\b|Русский",
    "es": r"西班牙语|西班牙文|西语|\bSpanish\b|\bEspañol\b",
    "pt": r"葡萄牙语|葡萄牙文|葡语|\bPortuguese\b|\bPortuguês\b",
    "tr": r"土耳其语|土耳其文|\bTurkish\b|\bTürkçe\b",
    "th": r"泰语|泰文|泰語|\bThai\b|ภาษาไทย",
    "id": r"印尼语|印尼文|印度尼西亚语|\bIndonesian\b|Bahasa Indonesia",
    "it": r"意大利语|意大利文|\bItalian\b|\bItaliano\b",
    "ar": r"阿拉伯语|阿拉伯文|\bArabic\b|العربية",
    "vi": r"越南语|越南文|\bVietnamese\b|Tiếng Việt",
    "nl": r"荷兰语|荷兰文|\bDutch\b|\bNederlands\b",
    "pl": r"波兰语|波兰文|\bPolish\b|\bPolski\b",
    "uk": r"乌克兰语|\bUkrainian\b|Українська",
}
_NAME_PATTERNS = {code: re.compile(pattern, re.IGNORECASE) for code, pattern in _LANGUAGE_NAMES.items()}
_CODES = "|".join(_LANGUAGE_NAMES)
_TAG = re.compile(rf"(?:[（(\[]\s*({_CODES})\s*[）)\]]|\b({_CODES})[-_](?:[a-z]{{2}}|hans|hant)\b)", re.IGNORECASE)


def mentioned_languages(text: str) -> set[str]:
    languages = {code for code, pattern in _NAME_PATTERNS.items() if pattern.search(text)}
    languages.update((match[0] or match[1]).lower() for match in _TAG.findall(text))
    return languages


def _subject_languages(item: RAGSearchResult) -> set[str]:
    # source_lang/target_lang describe the upload, not the topic of a chapter.
    title = str(item.metadata.get("title") or item.context or "")
    filename = str(item.metadata.get("filename") or "")
    languages = mentioned_languages(title)
    if title.strip().lower() in _LANGUAGE_NAMES:
        languages.add(title.strip().lower())
    languages.update(mentioned_languages(filename.replace("_", " ")))
    return languages


def select_localization_references(
    items: list[RAGSearchResult],
    *,
    question: str,
    target_lang: str | None,
    top_k: int,
    min_similarity: float = 0.45,
) -> list[RAGSearchResult]:
    requested = mentioned_languages(question)
    if not requested and target_lang:
        requested = {target_lang}
    selected = []
    for item in items:
        subject = _subject_languages(item)
        if requested and subject and requested.isdisjoint(subject):
            continue
        # Never treat the RRF ranking score as a cosine confidence score.
        if item.similarity is not None and item.similarity < min_similarity:
            continue
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected
