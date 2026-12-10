"""Small word lists used by the language and dialect hints (heuristics, not models).

* ``ARABIC_FUNCTION_WORDS`` / ``ENGLISH_FUNCTION_WORDS``: very frequent function words;
  their presence raises the confidence of a language hint.
* ``DIALECT_MARKERS``: words that are *typical* of a regional variety in informal
  writing. Many are shared between varieties, appear in Modern Standard Arabic with
  another meaning, or are spelled in several ways; most texts contain none. A match is a
  *possible dialectal feature*, never a reliable dialect label (docs/limitations.md).

Every word is stored in the ``MATCHING`` normal form (``aitextkit.normalize.match_key``):
alef forms unified, alef maqsura -> ya, taa marbuta -> ha, no diacritics.
"""

from __future__ import annotations

from .normalize import match_key

__all__ = [
    "ARABIC_FUNCTION_WORDS",
    "DIALECTS",
    "DIALECT_MARKERS",
    "ENGLISH_FUNCTION_WORDS",
    "PERSIAN_URDU_LETTERS",
]

_AR = (
    "في من إلى على عن مع هذا هذه ذلك تلك التي الذي الذين أن إن كان كانت لا ما لم لن قد ثم أو "
    "هو هي هم نحن أنا أنت كل بعد قبل حتى عند بين أي كما لكن ليس هناك هنا إذا لقد منذ عندما حيث "
    "أيضا بل غير وهو وهي وفي ومن وعلى"
)
_EN = (
    "the and of to in is it that for on with as was are be this have not you at by from or "
    "an but they we he she his her their our will would can there what which who when been "
    "has had do does did if so no my your its into than then them these those"
)

#: Frequent Arabic function words (MATCHING form).
ARABIC_FUNCTION_WORDS: frozenset[str] = frozenset(match_key(w) for w in _AR.split())
#: Frequent English function words (lower case).
ENGLISH_FUNCTION_WORDS: frozenset[str] = frozenset(_EN.split())

#: The varieties a dialect hint can name.
DIALECTS: tuple[str, ...] = ("sudanese", "gulf", "egyptian", "levantine")

_MARKERS: dict[str, tuple[str, ...]] = {
    "sudanese": (
        "زول",
        "زولة",
        "هسي",
        "هسع",
        "هسه",
        "داير",
        "دايرة",
        "دايرين",
        "شنو",
        "ياخ",
        "ساي",
        "كدي",
        "دا",
        "حبوبة",
        "قروش",
        # From a Sudanese glossary supplied by a native speaker (2026-12-10). Words that
        # are also common Modern Standard Arabic with another meaning (for example سمح,
        # ساكت, شديد, مالك, قبيل, كسرة, ملاح, فطور) are left out on purpose: they would mark
        # ordinary MSA text as dialect. Words shared with Egyptian Arabic are kept and also
        # count for that variety.
        "كيفنك",
        "زاتو",
        "ذاتو",
        "عديل",
        "عدييل",
        "دوبني",
        "دوب",
        "هوي",
        "نقة",
        "كضب",
        "شافع",
        "شفع",
        "جغمة",
        "جاط",
        "كشح",
        "كراع",
        "ضرا",
        "راكوبة",
        "عنقريب",
        "نضمي",
        "نضم",
        "اتلم",
        "برضو",
        "لسه",
        "كباية",
        "موية",
        "اها",
        "براهو",
        "براها",
        "براي",
        "براك",
        "براهم",
        "بصاحبو",
        # Distinctive words picked from the 1,000-entry glossary in data/ (2026-12-10).
        # Loanwords, pan-Arabic words and Modern Standard Arabic homographs (متين, مخلوع,
        # خلوة, عراقي, ملاح, كسرة, ...) are deliberately not markers.
        "زولين",
        "زولات",
        "ياخي",
        "منو",
        "كيفن",
        "عشانو",
        "ديل",
        "ديلك",
        "هناي",
        "اسي",
        "قبال",
        "تب",
        "برضك",
        "برانا",
        "ليهو",
        "عليهو",
        "فيهو",
        "بيهو",
        "اكان",
        "كعب",
        "كعبة",
        "حقو",
        "بشويش",
        "زهجان",
        "عيان",
        "متونس",
        "ونسة",
        "اتونس",
        "نضام",
        "نقاق",
        "كضاب",
        "هظار",
        "هظر",
        "ارح",
        "خت",
        "اتلحلح",
        "دفر",
        "خشا",
        "وداني",
        "وريني",
        "وراهو",
        "عاين",
        "خشيم",
        "اضان",
        "كرعين",
        "سخانة",
        "حليل",
        "حبابك",
        "حبابكم",
        "حلتنا",
        "بنبر",
        "هبابة",
        "مفراكة",
        "دوكة",
        "برمة",
        "كبابي",
        "مركوب",
        "كمساري",
        "عتالي",
        "فكي",
        "تمورجي",
        "دواية",
        "مقاضي",
        "قطاعي",
        "ابري",
        "قنقليز",
        "عرديب",
        "لالوب",
        "دكوة",
        "قراصة",
        "ويكة",
        "مفروكة",
        "تقلية",
        "شرموط",
        "كمونية",
        "سجك",
        "عجور",
        "خدرة",
        "مانقة",
        "فتريتة",
        "دندورمة",
        "ملعلع",
        "جوطة",
        "سماية",
        "جرتق",
        "حكامة",
        "دلوكة",
        "دوباي",
        "مسدار",
        "حجوة",
        "حجاوي",
        "دلكة",
        "ضفرة",
        "كديسة",
        "كدايس",
        "قطوس",
        "ورل",
        "حواشة",
        "قوز",
        "حفير",
        "ركشة",
        "دفار",
        "بنطون",
        "استبنة",
        "دركسون",
        "شفخانة",
        "مكحكح",
        "مسيد",
        "نجيض",
        "زابط",
        "اتدبس",
        "غلبتو",
        "مغلب",
        "اتكعبل",
        "دحدر",
        "اتدحدر",
        "عجاج",
        "هبوب",
        "صهد",
        "عصرية",
        "رادي",
        "عديييل",
    ),
    "gulf": (
        "وايد",
        "شلون",
        "يبي",
        "ابغى",
        "ابغا",
        "يبغى",
        "الحين",
        "هالحين",
        "مب",
        "چذي",
        "جذي",
        "شفيك",
        "وش",
        "ترا",
        "شنو",
        "ليش",
    ),
    "egyptian": (
        "ازاي",
        "عايز",
        "عاوز",
        "عايزة",
        "كده",
        "دلوقتي",
        "برضو",
        "لسه",
        "كباية",
        "بتاع",
        "بتاعة",
        "مش",
        "ده",
        "اوي",
        "ليه",
        "كتير",
        "خالص",
    ),
    "levantine": (
        "شو",
        "هلق",
        "كتير",
        "منيح",
        "منيحة",
        "بدي",
        "بدك",
        "هيك",
        "مشان",
        "ليش",
        "لسا",
        "هون",
        "هنيك",
        "مش",
    ),
}


_ARTICLES = ("وال", "فال", "بال", "كال", "لل", "ال")


def candidate_keys(key: str) -> list[str]:
    """``key`` (a MATCHING form) and its forms without a leading و or ف and/or a leading
    article (ال, بال, وال, فال, كال, لل), as long as at least 3 letters remain."""
    options = [key]
    if len(key) > 3 and key[0] in "وف":
        options.append(key[1:])
    for base in list(options):
        for art in _ARTICLES:
            if base.startswith(art) and len(base) - len(art) >= 3:
                options.append(base[len(art) :])
                break
    return list(dict.fromkeys(options))


def _invert() -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = {}
    for dialect in DIALECTS:
        for word in _MARKERS[dialect]:
            key = match_key(word)
            if dialect not in out.setdefault(key, []):
                out[key].append(dialect)
    return {w: tuple(d) for w, d in sorted(out.items())}


#: Marker word (MATCHING form) -> the varieties it is typical of.
DIALECT_MARKERS: dict[str, tuple[str, ...]] = _invert()

#: Letters used in Persian or Urdu but not in standard Arabic spelling (چ and گ are also
#: used in Gulf and Iraqi informal writing).
PERSIAN_URDU_LETTERS: frozenset[str] = frozenset("پچژگکیٹڈڑںھے")
