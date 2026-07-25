"""
language_registry.py — Central Language Registry for CT AutoDubber v2.1

Single source of truth for all language-specific settings:
  - display_name    : UI display string (matches dropdown value)
  - iso_code        : BCP-47 / ISO 639-1 language code
  - whisper_code    : Code used by faster-whisper for detection
  - gemini_name     : Exact language name to pass into Gemini prompts
  - edge_tts_male   : Edge-TTS male voice ID
  - edge_tts_female : Edge-TTS female voice ID
  - subtitle_font   : Recommended subtitle font for this script
  - writing_system  : Script family (latin / cjk / khmer / cyrillic / hangul / …)
  - word_wrap_mode  : Wrapping algorithm (word / cjk / khmer_safe)
  - filler_phrase   : Short audible phrase when Edge would otherwise emit silence
  - extra_voices    : Optional extra Edge neural voices (multi-cast pools)

Supports every locale Microsoft Edge-TTS exposes (100+).
"""

from __future__ import annotations

from typing import Dict, List, Optional


def _entry(
    display: str,
    iso: str,
    whisper: str,
    gemini: str,
    male: str,
    female: str,
    font: str = "Arial",
    writing: str = "latin",
    wrap: str = "word",
    filler: str = "Yes.",
    extra_male: Optional[List[str]] = None,
    extra_female: Optional[List[str]] = None,
) -> dict:
    return {
        "display_name": display,
        "iso_code": iso,
        "whisper_code": whisper,
        "gemini_name": gemini,
        "male_voice": male,
        "female_voice": female,
        "narrator_voice": male,
        "fallback_voice": male,
        "edge_tts_male": male,
        "edge_tts_female": female,
        "subtitle_font": font,
        "writing_system": writing,
        "word_wrap_mode": wrap,
        "filler_phrase": filler,
        "extra_voices_male": list(extra_male or []),
        "extra_voices_female": list(extra_female or []),
    }


# ---------------------------------------------------------------------------
# Full registry (display name → settings)
# ---------------------------------------------------------------------------
LANGUAGE_REGISTRY: Dict[str, dict] = {
    # ── Core (original 11) ────────────────────────────────────────────────
    "Spanish": _entry(
        "Spanish", "es", "es", "Spanish",
        "es-ES-AlvaroNeural", "es-ES-ElviraNeural",
        filler="Sí.",
        extra_male=["es-MX-JorgeNeural", "es-AR-TomasNeural", "es-CO-GonzaloNeural", "es-US-AlonsoNeural"],
        extra_female=["es-MX-DaliaNeural", "es-AR-ElenaNeural", "es-CO-SalomeNeural", "es-US-PalomaNeural"],
    ),
    "Vietnamese": _entry(
        "Vietnamese", "vi", "vi", "Vietnamese",
        "vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural",
        filler="Vâng.",
    ),
    "English": _entry(
        "English", "en", "en", "English",
        "en-US-GuyNeural", "en-US-JennyNeural",
        filler="Yes.",
        extra_male=[
            "en-US-DavisNeural", "en-US-ChristopherNeural", "en-US-EricNeural",
            "en-US-SteffanNeural", "en-GB-RyanNeural", "en-AU-WilliamMultilingualNeural", "en-CA-LiamNeural",
        ],
        extra_female=[
            "en-US-AriaNeural", "en-US-SaraNeural", "en-US-MichelleNeural",
            "en-US-AnaNeural", "en-GB-SoniaNeural", "en-AU-NatashaNeural", "en-CA-ClaraNeural",
        ],
    ),
    "French": _entry(
        "French", "fr", "fr", "French",
        "fr-FR-HenriNeural", "fr-FR-DeniseNeural",
        filler="Oui.",
        extra_male=["fr-FR-RemyMultilingualNeural", "fr-CA-JeanNeural", "fr-CA-AntoineNeural", "fr-BE-GerardNeural"],
        extra_female=["fr-FR-EloiseNeural", "fr-FR-VivienneMultilingualNeural", "fr-CA-SylvieNeural", "fr-BE-CharlineNeural"],
    ),
    "Japanese": _entry(
        "Japanese", "ja", "ja", "Japanese",
        "ja-JP-KeitaNeural", "ja-JP-NanamiNeural",
        font="Noto Sans CJK JP", writing="cjk", wrap="cjk", filler="はい。",
        extra_male=["ja-JP-DaichiNeural"],
        extra_female=["ja-JP-AoiNeural", "ja-JP-MayuNeural", "ja-JP-ShioriNeural"],
    ),
    "Chinese": _entry(
        "Chinese", "zh", "zh", "Simplified Chinese",
        "zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural",
        font="Noto Sans CJK SC", writing="cjk", wrap="cjk", filler="嗯。",
        extra_male=["zh-CN-YunjianNeural", "zh-CN-YunyangNeural", "zh-CN-YunxiaNeural", "zh-TW-YunJheNeural", "zh-HK-WanLungNeural"],
        extra_female=["zh-CN-XiaoyiNeural", "zh-CN-liaoning-XiaobeiNeural", "zh-TW-HsiaoChenNeural", "zh-HK-HiuMaanNeural", "zh-HK-HiuGaaiNeural"],
    ),
    "German": _entry(
        "German", "de", "de", "German",
        "de-DE-ConradNeural", "de-DE-AmalaNeural",
        filler="Ja.",
        extra_male=["de-DE-KillianNeural", "de-AT-JonasNeural"],
        extra_female=["de-DE-KatjaNeural", "de-AT-IngridNeural"],
    ),
    "Korean": _entry(
        "Korean", "ko", "ko", "Korean",
        "ko-KR-InJoonNeural", "ko-KR-SunHiNeural",
        font="Noto Sans CJK KR", writing="hangul", wrap="cjk", filler="네.",
        extra_male=["ko-KR-HyunsuMultilingualNeural", "ko-KR-BongJinNeural"],
        extra_female=["ko-KR-JiMinNeural", "ko-KR-SeoHyeonNeural"],
    ),
    "Russian": _entry(
        "Russian", "ru", "ru", "Russian",
        "ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural",
        writing="cyrillic", filler="Да.",
        extra_female=["ru-RU-DariyaNeural"],
    ),
    "Italian": _entry(
        "Italian", "it", "it", "Italian",
        "it-IT-DiegoNeural", "it-IT-ElsaNeural",
        filler="Sì.",
        extra_male=["it-IT-GiuseppeNeural"],
        extra_female=["it-IT-IsabellaNeural"],
    ),
    "Khmer": _entry(
        "Khmer", "km", "km", "Khmer",
        "km-KH-PisethNeural", "km-KH-SreymomNeural",
        font="Noto Sans Khmer", writing="khmer", wrap="khmer_safe", filler="បាទ។",
    ),

    # ── Expanded Edge-TTS languages ───────────────────────────────────────
    "Portuguese": _entry(
        "Portuguese", "pt", "pt", "Portuguese",
        "pt-BR-AntonioNeural", "pt-BR-FranciscaNeural",
        filler="Sim.",
        extra_male=["pt-PT-DuarteNeural"],
        extra_female=["pt-BR-ThalitaMultilingualNeural", "pt-PT-RaquelNeural"],
    ),
    "Thai": _entry(
        "Thai", "th", "th", "Thai",
        "th-TH-NiwatNeural", "th-TH-PremwadeeNeural",
        font="Noto Sans Thai", writing="thai", wrap="word", filler="ครับ.",
    ),
    "Indonesian": _entry(
        "Indonesian", "id", "id", "Indonesian",
        "id-ID-ArdiNeural", "id-ID-GadisNeural",
        filler="Ya.",
    ),
    "Malay": _entry(
        "Malay", "ms", "ms", "Malay",
        "ms-MY-OsmanNeural", "ms-MY-YasminNeural",
        filler="Ya.",
    ),
    "Filipino": _entry(
        "Filipino", "fil", "tl", "Filipino",
        "fil-PH-AngeloNeural", "fil-PH-BlessicaNeural",
        filler="Oo.",
    ),
    "Arabic": _entry(
        "Arabic", "ar", "ar", "Arabic",
        "ar-EG-ShakirNeural", "ar-EG-SalmaNeural",
        writing="arabic", wrap="word", filler="نعم.",
        extra_male=["ar-SA-HamedNeural", "ar-AE-HamdanNeural", "ar-DZ-IsmaelNeural"],
        extra_female=["ar-SA-ZariyahNeural", "ar-AE-FatimaNeural", "ar-DZ-AminaNeural"],
    ),
    "Hindi": _entry(
        "Hindi", "hi", "hi", "Hindi",
        "hi-IN-MadhurNeural", "hi-IN-SwaraNeural",
        writing="devanagari", filler="हाँ।",
    ),
    "Bengali": _entry(
        "Bengali", "bn", "bn", "Bengali",
        "bn-BD-PradeepNeural", "bn-BD-NabanitaNeural",
        writing="bengali", filler="হ্যাঁ।",
        extra_male=["bn-IN-BashkarNeural"],
        extra_female=["bn-IN-TanishaaNeural"],
    ),
    "Tamil": _entry(
        "Tamil", "ta", "ta", "Tamil",
        "ta-IN-ValluvarNeural", "ta-IN-PallaviNeural",
        writing="tamil", filler="ஆம்.",
        extra_male=["ta-MY-SuryaNeural", "ta-SG-AnbuNeural"],
        extra_female=["ta-MY-KaniNeural", "ta-SG-VenbaNeural"],
    ),
    "Telugu": _entry(
        "Telugu", "te", "te", "Telugu",
        "te-IN-MohanNeural", "te-IN-ShrutiNeural",
        writing="telugu", filler="అవును.",
    ),
    "Marathi": _entry(
        "Marathi", "mr", "mr", "Marathi",
        "mr-IN-ManoharNeural", "mr-IN-AarohiNeural",
        writing="devanagari", filler="होय.",
    ),
    "Gujarati": _entry(
        "Gujarati", "gu", "gu", "Gujarati",
        "gu-IN-NiranjanNeural", "gu-IN-DhwaniNeural",
        writing="gujarati", filler="હા.",
    ),
    "Kannada": _entry(
        "Kannada", "kn", "kn", "Kannada",
        "kn-IN-GaganNeural", "kn-IN-SapnaNeural",
        writing="kannada", filler="ಹೌದು.",
    ),
    "Malayalam": _entry(
        "Malayalam", "ml", "ml", "Malayalam",
        "ml-IN-MidhunNeural", "ml-IN-SobhanaNeural",
        writing="malayalam", filler="അതെ.",
    ),
    "Urdu": _entry(
        "Urdu", "ur", "ur", "Urdu",
        "ur-PK-AsadNeural", "ur-PK-UzmaNeural",
        writing="arabic", filler="جی ہاں.",
        extra_male=["ur-IN-SalmanNeural"],
        extra_female=["ur-IN-GulNeural"],
    ),
    "Persian": _entry(
        "Persian", "fa", "fa", "Persian",
        "fa-IR-FaridNeural", "fa-IR-DilaraNeural",
        writing="arabic", filler="بله.",
    ),
    "Turkish": _entry(
        "Turkish", "tr", "tr", "Turkish",
        "tr-TR-AhmetNeural", "tr-TR-EmelNeural",
        filler="Evet.",
    ),
    "Polish": _entry(
        "Polish", "pl", "pl", "Polish",
        "pl-PL-MarekNeural", "pl-PL-ZofiaNeural",
        filler="Tak.",
    ),
    "Dutch": _entry(
        "Dutch", "nl", "nl", "Dutch",
        "nl-NL-MaartenNeural", "nl-NL-ColetteNeural",
        filler="Ja.",
        extra_male=["nl-BE-ArnaudNeural"],
        extra_female=["nl-NL-FennaNeural", "nl-BE-DenaNeural"],
    ),
    "Swedish": _entry(
        "Swedish", "sv", "sv", "Swedish",
        "sv-SE-MattiasNeural", "sv-SE-SofieNeural",
        filler="Ja.",
    ),
    "Norwegian": _entry(
        "Norwegian", "nb", "no", "Norwegian",
        "nb-NO-FinnNeural", "nb-NO-PernilleNeural",
        filler="Ja.",
    ),
    "Danish": _entry(
        "Danish", "da", "da", "Danish",
        "da-DK-JeppeNeural", "da-DK-ChristelNeural",
        filler="Ja.",
    ),
    "Finnish": _entry(
        "Finnish", "fi", "fi", "Finnish",
        "fi-FI-HarriNeural", "fi-FI-NooraNeural",
        filler="Kyllä.",
    ),
    "Hungarian": _entry(
        "Hungarian", "hu", "hu", "Hungarian",
        "hu-HU-TamasNeural", "hu-HU-NoemiNeural",
        filler="Igen.",
    ),
    "Czech": _entry(
        "Czech", "cs", "cs", "Czech",
        "cs-CZ-AntoninNeural", "cs-CZ-VlastaNeural",
        filler="Ano.",
    ),
    "Slovak": _entry(
        "Slovak", "sk", "sk", "Slovak",
        "sk-SK-LukasNeural", "sk-SK-ViktoriaNeural",
        filler="Áno.",
    ),
    "Romanian": _entry(
        "Romanian", "ro", "ro", "Romanian",
        "ro-RO-EmilNeural", "ro-RO-AlinaNeural",
        filler="Da.",
    ),
    "Bulgarian": _entry(
        "Bulgarian", "bg", "bg", "Bulgarian",
        "bg-BG-BorislavNeural", "bg-BG-KalinaNeural",
        writing="cyrillic", filler="Да.",
    ),
    "Ukrainian": _entry(
        "Ukrainian", "uk", "uk", "Ukrainian",
        "uk-UA-OstapNeural", "uk-UA-PolinaNeural",
        writing="cyrillic", filler="Так.",
    ),
    "Greek": _entry(
        "Greek", "el", "el", "Greek",
        "el-GR-NestorasNeural", "el-GR-AthinaNeural",
        writing="greek", filler="Ναι.",
    ),
    "Hebrew": _entry(
        "Hebrew", "he", "he", "Hebrew",
        "he-IL-AvriNeural", "he-IL-HilaNeural",
        writing="hebrew", filler="כן.",
    ),
    "Croatian": _entry(
        "Croatian", "hr", "hr", "Croatian",
        "hr-HR-SreckoNeural", "hr-HR-GabrijelaNeural",
        filler="Da.",
    ),
    "Bosnian": _entry(
        "Bosnian", "bs", "bs", "Bosnian",
        "bs-BA-GoranNeural", "bs-BA-VesnaNeural",
        filler="Da.",
    ),
    "Serbian": _entry(
        "Serbian", "sr", "sr", "Serbian",
        "sr-RS-NicholasNeural", "sr-RS-SophieNeural",
        writing="cyrillic", filler="Да.",
    ),
    "Slovenian": _entry(
        "Slovenian", "sl", "sl", "Slovenian",
        "sl-SI-RokNeural", "sl-SI-PetraNeural",
        filler="Da.",
    ),
    "Macedonian": _entry(
        "Macedonian", "mk", "mk", "Macedonian",
        "mk-MK-AleksandarNeural", "mk-MK-MarijaNeural",
        writing="cyrillic", filler="Да.",
    ),
    "Albanian": _entry(
        "Albanian", "sq", "sq", "Albanian",
        "sq-AL-IlirNeural", "sq-AL-AnilaNeural",
        filler="Po.",
    ),
    "Catalan": _entry(
        "Catalan", "ca", "ca", "Catalan",
        "ca-ES-EnricNeural", "ca-ES-JoanaNeural",
        filler="Sí.",
    ),
    "Galician": _entry(
        "Galician", "gl", "gl", "Galician",
        "gl-ES-RoiNeural", "gl-ES-SabelaNeural",
        filler="Si.",
    ),
    "Welsh": _entry(
        "Welsh", "cy", "cy", "Welsh",
        "cy-GB-AledNeural", "cy-GB-NiaNeural",
        filler="Ie.",
    ),
    "Irish": _entry(
        "Irish", "ga", "ga", "Irish",
        "ga-IE-ColmNeural", "ga-IE-OrlaNeural",
        filler="Sea.",
    ),
    "Icelandic": _entry(
        "Icelandic", "is", "is", "Icelandic",
        "is-IS-GunnarNeural", "is-IS-GudrunNeural",
        filler="Já.",
    ),
    "Maltese": _entry(
        "Maltese", "mt", "mt", "Maltese",
        "mt-MT-JosephNeural", "mt-MT-GraceNeural",
        filler="Iva.",
    ),
    "Estonian": _entry(
        "Estonian", "et", "et", "Estonian",
        "et-EE-KertNeural", "et-EE-AnuNeural",
        filler="Jah.",
    ),
    "Latvian": _entry(
        "Latvian", "lv", "lv", "Latvian",
        "lv-LV-NilsNeural", "lv-LV-EveritaNeural",
        filler="Jā.",
    ),
    "Lithuanian": _entry(
        "Lithuanian", "lt", "lt", "Lithuanian",
        "lt-LT-LeonasNeural", "lt-LT-OnaNeural",
        filler="Taip.",
    ),
    "Burmese": _entry(
        "Burmese", "my", "my", "Burmese",
        "my-MM-ThihaNeural", "my-MM-NilarNeural",
        writing="myanmar", filler="ဟုတ်ကဲ့။",
    ),
    "Lao": _entry(
        "Lao", "lo", "lo", "Lao",
        "lo-LA-ChanthavongNeural", "lo-LA-KeomanyNeural",
        writing="lao", filler="ເຈົ້າ.",
    ),
    "Javanese": _entry(
        "Javanese", "jv", "jv", "Javanese",
        "jv-ID-DimasNeural", "jv-ID-SitiNeural",
        filler="Inggih.",
    ),
    "Sundanese": _entry(
        "Sundanese", "su", "su", "Sundanese",
        "su-ID-JajangNeural", "su-ID-TutiNeural",
        filler="Muhun.",
    ),
    "Swahili": _entry(
        "Swahili", "sw", "sw", "Swahili",
        "sw-KE-RafikiNeural", "sw-KE-ZuriNeural",
        filler="Ndiyo.",
    ),
    "Afrikaans": _entry(
        "Afrikaans", "af", "af", "Afrikaans",
        "af-ZA-WillemNeural", "af-ZA-AdriNeural",
        filler="Ja.",
    ),
    "Zulu": _entry(
        "Zulu", "zu", "zu", "Zulu",
        "zu-ZA-ThembaNeural", "zu-ZA-ThandoNeural",
        filler="Yebo.",
    ),
    "Amharic": _entry(
        "Amharic", "am", "am", "Amharic",
        "am-ET-AmehaNeural", "am-ET-MekdesNeural",
        writing="ethiopic", filler="አዎ.",
    ),
    "Somali": _entry(
        "Somali", "so", "so", "Somali",
        "so-SO-MuuseNeural", "so-SO-UbaxNeural",
        filler="Haa.",
    ),
    "Nepali": _entry(
        "Nepali", "ne", "ne", "Nepali",
        "ne-NP-SagarNeural", "ne-NP-HemkalaNeural",
        writing="devanagari", filler="हो.",
    ),
    "Sinhala": _entry(
        "Sinhala", "si", "si", "Sinhala",
        "si-LK-SameeraNeural", "si-LK-ThiliniNeural",
        writing="sinhala", filler="ඔව්.",
    ),
    "Georgian": _entry(
        "Georgian", "ka", "ka", "Georgian",
        "ka-GE-GiorgiNeural", "ka-GE-EkaNeural",
        writing="georgian", filler="დიახ.",
    ),
    "Kazakh": _entry(
        "Kazakh", "kk", "kk", "Kazakh",
        "kk-KZ-DauletNeural", "kk-KZ-AigulNeural",
        writing="cyrillic", filler="Иә.",
    ),
    "Uzbek": _entry(
        "Uzbek", "uz", "uz", "Uzbek",
        "uz-UZ-SardorNeural", "uz-UZ-MadinaNeural",
        filler="Ha.",
    ),
    "Mongolian": _entry(
        "Mongolian", "mn", "mn", "Mongolian",
        "mn-MN-BataaNeural", "mn-MN-YesuiNeural",
        writing="cyrillic", filler="Тийм.",
    ),
    "Azerbaijani": _entry(
        "Azerbaijani", "az", "az", "Azerbaijani",
        "az-AZ-BabekNeural", "az-AZ-BanuNeural",
        filler="Bəli.",
    ),
    "Pashto": _entry(
        "Pashto", "ps", "ps", "Pashto",
        "ps-AF-GulNawazNeural", "ps-AF-LatifaNeural",
        writing="arabic", filler="هو.",
    ),
}

# Preferred UI order (popular first, then alphabetical rest)
_PREFERRED_ORDER = [
    "English", "Spanish", "French", "German", "Italian", "Portuguese",
    "Chinese", "Japanese", "Korean", "Vietnamese", "Thai", "Indonesian",
    "Malay", "Filipino", "Khmer", "Burmese", "Lao",
    "Hindi", "Bengali", "Tamil", "Telugu", "Marathi", "Gujarati", "Kannada", "Malayalam", "Urdu",
    "Arabic", "Persian", "Hebrew", "Turkish",
    "Russian", "Ukrainian", "Polish", "Dutch", "Swedish", "Norwegian", "Danish", "Finnish",
    "Czech", "Slovak", "Hungarian", "Romanian", "Bulgarian", "Greek",
    "Croatian", "Bosnian", "Serbian", "Slovenian", "Macedonian", "Albanian",
    "Catalan", "Galician", "Welsh", "Irish", "Icelandic", "Maltese",
    "Estonian", "Latvian", "Lithuanian",
    "Swahili", "Afrikaans", "Zulu", "Amharic", "Somali",
    "Nepali", "Sinhala", "Georgian", "Kazakh", "Uzbek", "Mongolian",
    "Azerbaijani", "Pashto", "Javanese", "Sundanese",
]

# ---------------------------------------------------------------------------
# Reverse lookups
# ---------------------------------------------------------------------------
_WHISPER_TO_DISPLAY = {
    entry["whisper_code"]: name
    for name, entry in LANGUAGE_REGISTRY.items()
}
_ISO_TO_DISPLAY = {
    entry["iso_code"]: name
    for name, entry in LANGUAGE_REGISTRY.items()
}
_WHISPER_CODE_ALIASES = {
    "zh": "Chinese",
    "cmn": "Chinese",
    "yue": "Chinese",
    "nb": "Norwegian",
    "nn": "Norwegian",
    "no": "Norwegian",
    "tl": "Filipino",
    "fil": "Filipino",
    "iw": "Hebrew",
    "fa": "Persian",
    "farsi": "Persian",
    "pt": "Portuguese",
    "msa": "Malay",
    "zsm": "Malay",
}

# Locale prefix (e.g. "vi-vn") → display name for Edge voice fallbacks
_LOCALE_PREFIX_TO_DISPLAY: Dict[str, str] = {}
for _name, _ent in LANGUAGE_REGISTRY.items():
    for _v in (
        _ent.get("edge_tts_male"),
        _ent.get("edge_tts_female"),
        *(_ent.get("extra_voices_male") or []),
        *(_ent.get("extra_voices_female") or []),
    ):
        if _v and "-" in _v:
            # "vi-VN-NamMinhNeural" → "vi-vn"
            parts = _v.split("-")
            if len(parts) >= 2:
                _LOCALE_PREFIX_TO_DISPLAY[f"{parts[0].lower()}-{parts[1].lower()}"] = _name
            _LOCALE_PREFIX_TO_DISPLAY[parts[0].lower()] = _name


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_registry_entry(display_name: str) -> dict:
    """Return the full registry entry for a display name, or {} if not found."""
    name = resolve_display_name(display_name)
    return LANGUAGE_REGISTRY.get(name, {})


def resolve_display_name(name: str) -> str:
    """
    Fuzzy-resolve a language string to a registry display name.
    Accepts display names, ISO codes, whisper codes, gemini names, aliases.
    """
    if not name:
        return ""
    raw = str(name).strip()
    if raw in LANGUAGE_REGISTRY:
        return raw
    # case-insensitive display name
    low = raw.lower()
    for k in LANGUAGE_REGISTRY:
        if k.lower() == low:
            return k
    # gemini_name match
    for k, ent in LANGUAGE_REGISTRY.items():
        if ent.get("gemini_name", "").lower() == low:
            return k
    # ISO / whisper
    if low in _ISO_TO_DISPLAY:
        return _ISO_TO_DISPLAY[low]
    if low in _WHISPER_TO_DISPLAY:
        return _WHISPER_TO_DISPLAY[low]
    if low in _WHISPER_CODE_ALIASES:
        return _WHISPER_CODE_ALIASES[low]
    # common aliases
    aliases = {
        "simplified chinese": "Chinese",
        "traditional chinese": "Chinese",
        "mandarin": "Chinese",
        "cantonese": "Chinese",
        "farsi": "Persian",
        "tagalog": "Filipino",
        "brasilian": "Portuguese",
        "brazilian portuguese": "Portuguese",
        "portugal": "Portuguese",
        "myanmar": "Burmese",
        "burma": "Burmese",
        "cambodia": "Khmer",
        "kampuchea": "Khmer",
        "siamese": "Thai",
        "norsk": "Norwegian",
        "bokmål": "Norwegian",
    }
    if low in aliases:
        return aliases[low]
    # partial contains
    for k in LANGUAGE_REGISTRY:
        if low in k.lower() or k.lower() in low:
            return k
    return raw


def get_gemini_name(display_name: str) -> str:
    """Return the Gemini-safe language name for use in prompts."""
    entry = get_registry_entry(display_name)
    if entry:
        return entry["gemini_name"]
    return display_name or "English"


def get_iso_code(display_name: str) -> str:
    """Return ISO 639-1 code for a language display name."""
    entry = get_registry_entry(display_name)
    return entry.get("iso_code", "en")


def get_whisper_code(display_name: str) -> str:
    """Return the faster-whisper language code for a display name."""
    entry = get_registry_entry(display_name)
    return entry.get("whisper_code", "en")


def get_tts_voices(display_name: str, gender: str = "Male") -> str:
    """
    Return the Edge-TTS voice ID for a language and gender.
    Returns empty string if no voice is available.
    """
    entry = get_registry_entry(display_name)
    if not entry:
        return ""
    if str(gender).lower().startswith("f"):
        return entry.get("female_voice", entry.get("edge_tts_female", ""))
    return entry.get("male_voice", entry.get("edge_tts_male", ""))


def get_voice_for_role(display_name: str, gender: str, role: str) -> str:
    """Return the voice ID based on the speaker's role (e.g. narrator, fallback)."""
    entry = get_registry_entry(display_name)
    if not entry:
        return ""
    role_str = (role or "").lower()
    if "narrator" in role_str:
        return entry.get("narrator_voice", get_tts_voices(display_name, gender))
    if "fallback" in role_str:
        return entry.get("fallback_voice", get_tts_voices(display_name, gender))
    return get_tts_voices(display_name, gender)


def get_voice_pool_for_language(display_name: str, gender: str = "Male") -> List[str]:
    """
    Ordered list of Edge neural voices for multi-cast (primary + extras).
    Always returns at least one voice when the language is registered.
    """
    entry = get_registry_entry(display_name)
    if not entry:
        # English fallback pool
        entry = LANGUAGE_REGISTRY.get("English", {})
    is_female = str(gender).lower().startswith("f")
    primary = entry.get("edge_tts_female" if is_female else "edge_tts_male", "")
    extras = entry.get("extra_voices_female" if is_female else "extra_voices_male", []) or []
    # If only one gender has extras, still include the other gender's primary as last resort
    other = entry.get("edge_tts_male" if is_female else "edge_tts_female", "")
    ordered: List[str] = []
    for v in [primary, *extras, other]:
        if v and v not in ordered:
            ordered.append(v)
    if not ordered:
        ordered = ["en-US-GuyNeural"] if not is_female else ["en-US-JennyNeural"]
    return ordered


def get_filler_phrase(display_name: str) -> str:
    """Short audible phrase for emergency TTS recovery (never silence)."""
    entry = get_registry_entry(display_name)
    return entry.get("filler_phrase") or "Yes."


def get_edge_fallbacks_for_voice(voice_id: str, text: str = "") -> List[str]:
    """
    Same-language alternate Edge voices when primary fails.
    Uses locale prefix of voice_id, then script detection on text.
    """
    v = (voice_id or "").strip()
    vl = v.lower()
    display = ""
    if "-" in vl:
        parts = vl.split("-")
        if len(parts) >= 2:
            display = _LOCALE_PREFIX_TO_DISPLAY.get(f"{parts[0]}-{parts[1]}", "")
        if not display:
            display = _LOCALE_PREFIX_TO_DISPLAY.get(parts[0], "")
    if not display and text:
        display = detect_language_from_text(text)
    if not display:
        display = "English"
    # Prefer matching gender from voice id if possible
    is_female = any(x in vl for x in (
        "female", "hoaimy", "jenny", "aria", "nanami", "xiaoxiao", "elvira",
        "denise", "amala", "sunhi", "svetlana", "elsa", "sreymom", "francisca",
        "premwadee", "gadis", "salma", "swara", "emel", "zofia", "colette",
    ))
    gender = "Female" if is_female else "Male"
    pool = get_voice_pool_for_language(display, gender)
    other = get_voice_pool_for_language(display, "Female" if gender == "Male" else "Male")
    ordered: List[str] = []
    if v and not v.lower().endswith((".wav", ".pth")) and "\\" not in v and "/" not in v:
        ordered.append(v)
    for x in pool + other:
        if x and x not in ordered:
            ordered.append(x)
    if not ordered:
        ordered = ["en-US-GuyNeural"]
    return ordered


def detect_language_from_text(text: str) -> str:
    """Heuristic script → display language (for TTS fallbacks when voice id missing)."""
    t = text or ""
    if any("\u1780" <= c <= "\u17ff" or "\u19e0" <= c <= "\u19ff" for c in t):
        return "Khmer"
    if any("\u0400" <= c <= "\u04ff" for c in t):
        return "Russian"
    if any("\u0600" <= c <= "\u06ff" for c in t):
        return "Arabic"
    if any("\u0900" <= c <= "\u097f" for c in t):
        return "Hindi"
    if any("\u0980" <= c <= "\u09ff" for c in t):
        return "Bengali"
    if any("\u0b80" <= c <= "\u0bff" for c in t):
        return "Tamil"
    if any("\u0c00" <= c <= "\u0c7f" for c in t):
        return "Telugu"
    if any("\u0e00" <= c <= "\u0e7f" for c in t):
        return "Thai"
    if any("\u0e80" <= c <= "\u0eff" for c in t):
        return "Lao"
    if any("\u1000" <= c <= "\u109f" for c in t):
        return "Burmese"
    if any("\uac00" <= c <= "\ud7af" for c in t):
        return "Korean"
    if any("\u3040" <= c <= "\u30ff" for c in t):
        return "Japanese"
    if any("\u4e00" <= c <= "\u9fff" for c in t):
        return "Chinese"
    if any("\u0370" <= c <= "\u03ff" for c in t):
        return "Greek"
    if any("\u0590" <= c <= "\u05ff" for c in t):
        return "Hebrew"
    if any("\u1200" <= c <= "\u137f" for c in t):
        return "Amharic"
    if any("\u10a0" <= c <= "\u10ff" for c in t):
        return "Georgian"
    # Vietnamese diacritics
    vi_chars = (
        "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        "ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ"
    )
    if any(c in vi_chars for c in t):
        return "Vietnamese"
    return "English"


def get_subtitle_font(display_name: str, fallback: str = "Arial") -> str:
    """Return the recommended subtitle font for this language."""
    entry = get_registry_entry(display_name)
    return entry.get("subtitle_font", fallback)


def get_word_wrap_mode(display_name: str) -> str:
    """Return the subtitle word-wrap mode for this language."""
    entry = get_registry_entry(display_name)
    return entry.get("word_wrap_mode", "word")


def get_writing_system(display_name: str) -> str:
    """Return the writing system family for this language."""
    entry = get_registry_entry(display_name)
    return entry.get("writing_system", "latin")


def display_name_from_whisper_code(whisper_code: str) -> str:
    """Reverse-lookup Whisper code → display name."""
    code = (whisper_code or "").lower().strip()
    if code in _WHISPER_CODE_ALIASES:
        return _WHISPER_CODE_ALIASES[code]
    return _WHISPER_TO_DISPLAY.get(code, whisper_code)


def get_all_display_names() -> list:
    """Return all registered language display names (popular first)."""
    ordered = [n for n in _PREFERRED_ORDER if n in LANGUAGE_REGISTRY]
    rest = sorted(n for n in LANGUAGE_REGISTRY if n not in ordered)
    return ordered + rest


def get_drama_style_hint(display_name: str) -> str:
    """
    Expressive dramatic tone for voice instructions (any language).
    Chinese defaults to historical-drama delivery; others use film/drama tone.
    """
    name = resolve_display_name(display_name) or display_name or "the target language"
    gemini = get_gemini_name(name)
    writing = get_writing_system(name)

    if name == "Chinese":
        return (
            "Expressive and dramatic, suitable for a Chinese historical drama. "
            "Clear native Mandarin pronunciation, proper rhythm and pauses."
        )
    if name == "Vietnamese":
        return (
            "Expressive and dramatic, suitable for historical drama. "
            "Natural conversational Vietnamese, clear pronunciation, proper rhythm and pauses."
        )
    if name == "Japanese":
        return (
            "Expressive and dramatic, suitable for period/historical drama. "
            "Clear natural Japanese pronunciation and pacing."
        )
    if name == "Korean":
        return (
            "Expressive and dramatic, suitable for historical (sageuk) drama. "
            "Clear natural Korean pronunciation and pacing."
        )
    if name == "Khmer":
        return (
            "Expressive and dramatic, suitable for film and historical drama. "
            "Clear natural Khmer pronunciation, proper rhythm and pauses."
        )
    if writing in ("cjk", "hangul", "khmer", "thai", "myanmar", "lao"):
        return (
            f"Expressive and dramatic, suitable for film/historical drama in {gemini}. "
            f"Clear native pronunciation, proper rhythm and pauses."
        )
    return (
        f"Expressive and dramatic, suitable for film and historical drama in {gemini}. "
        f"Natural conversational delivery, clear pronunciation, proper rhythm and pauses."
    )
