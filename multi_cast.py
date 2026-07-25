"""
Multi-character casting for CT AutoDubber v2.1.

- Builds a distinct voice for every speaker detected in the video
- Extracts per-speaker reference clips for VoxCPM zero-shot cloning
- Tags per-segment emotions from dialogue context
- Maps emotion → rate / pitch / volume (Edge-TTS) and clone style (VoxCPM)
"""

from __future__ import annotations

import os
import re
import json
import hashlib
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Emotion → delivery modifiers (Edge-TTS rate/pitch/volume)
# ---------------------------------------------------------------------------
EMOTION_MODIFIERS = {
    # Core
    "Neutral":     {"rate": "+0%",  "pitch": "+0Hz",  "volume": "+0%"},
    "Happy":       {"rate": "+8%",  "pitch": "+3Hz",  "volume": "+5%"},
    "Excited":     {"rate": "+12%", "pitch": "+5Hz",  "volume": "+8%"},
    "Sad":         {"rate": "-12%", "pitch": "-3Hz",  "volume": "+0%"},
    "Angry":       {"rate": "+5%",  "pitch": "-2Hz",  "volume": "+10%"},
    "Fearful":     {"rate": "+10%", "pitch": "+4Hz",  "volume": "+0%"},
    "Calm":        {"rate": "-10%", "pitch": "-2Hz",  "volume": "+0%"},
    "Warm":        {"rate": "-5%",  "pitch": "+1Hz",  "volume": "+3%"},
    "Gentle":      {"rate": "-8%",  "pitch": "+2Hz",  "volume": "+0%"},
    "Deep Calm":   {"rate": "-15%", "pitch": "-5Hz",  "volume": "+0%"},
    "Lower Slower":{"rate": "-12%", "pitch": "-4Hz",  "volume": "+0%"},
    # Drama / localization set (match prompt emotions)
    "Worried":     {"rate": "+3%",  "pitch": "+2Hz",  "volume": "+0%"},
    "Urgent":      {"rate": "+15%", "pitch": "+3Hz",  "volume": "+8%"},
    "Innocent":    {"rate": "-5%",  "pitch": "+4Hz",  "volume": "+0%"},
    "Crying":      {"rate": "-15%", "pitch": "-2Hz",  "volume": "+0%"},
    "Tears":       {"rate": "-12%", "pitch": "-1Hz",  "volume": "+0%"},
    "Soft":        {"rate": "-8%",  "pitch": "+1Hz",  "volume": "+0%"},
    "Tender":      {"rate": "-6%",  "pitch": "+2Hz",  "volume": "+0%"},
    "Nervous":     {"rate": "+8%",  "pitch": "+3Hz",  "volume": "+0%"},
    "Scared":      {"rate": "+10%", "pitch": "+5Hz",  "volume": "+3%"},
    "Shouting":    {"rate": "+8%",  "pitch": "+2Hz",  "volume": "+12%"},
    "Whisper":     {"rate": "-10%", "pitch": "-1Hz",  "volume": "-8%"},
    "Serious":     {"rate": "-5%",  "pitch": "-2Hz",  "volume": "+3%"},
    "Romantic":    {"rate": "-6%",  "pitch": "+1Hz",  "volume": "+0%"},
    "Playful":     {"rate": "+6%",  "pitch": "+4Hz",  "volume": "+3%"},
    "Determined":  {"rate": "+0%",  "pitch": "-1Hz",  "volume": "+5%"},
    "Ashamed":     {"rate": "-10%", "pitch": "-2Hz",  "volume": "-3%"},
    "Surprised":   {"rate": "+10%", "pitch": "+5Hz",  "volume": "+5%"},
}

# Age → pitch bias (applied on top of character pitch for child/elder clarity)
AGE_PITCH_BIAS = {
    "child": "+8Hz",
    "kid": "+8Hz",
    "young child": "+10Hz",
    "6-8": "+10Hz",
    "teen": "+3Hz",
    "teenager": "+3Hz",
    "young adult": "+0Hz",
    "adult": "+0Hz",
    "middle": "-1Hz",
    "elder": "-4Hz",
    "elderly": "-4Hz",
    "old": "-4Hz",
}


def age_pitch_bias(age: str) -> str:
    """Return pitch offset string for age (e.g. '+8Hz' for children)."""
    a = (age or "Adult").strip().lower()
    if not a:
        return "+0Hz"
    for key, val in AGE_PITCH_BIAS.items():
        if key in a:
            return val
    # numeric age hints e.g. "Female Child 6-8 years"
    m = re.search(r"\b(\d{1,2})\b", a)
    if m:
        n = int(m.group(1))
        if n <= 8:
            return "+10Hz"
        if n <= 12:
            return "+8Hz"
        if n <= 17:
            return "+3Hz"
        if n >= 60:
            return "-4Hz"
    return "+0Hz"


def _combine_pitch(base: str, bias: str) -> str:
    """Add two Edge-style pitch strings like '+3Hz' + '+8Hz' → '+11Hz' (clamped)."""
    def _hz(s):
        m = re.search(r"([+-]?\d+)", str(s or "0"))
        return int(m.group(1)) if m else 0
    total = max(-20, min(20, _hz(base) + _hz(bias)))
    return f"{total:+d}Hz"

# Pitch ladders for making many distinct characters when only 1–2 base voices exist
MALE_PITCH_LADDER = ["-8Hz", "-5Hz", "-2Hz", "+0Hz", "+3Hz", "+6Hz", "-10Hz", "+8Hz"]
FEMALE_PITCH_LADDER = ["+0Hz", "+3Hz", "+6Hz", "-2Hz", "+8Hz", "-4Hz", "+10Hz", "-6Hz"]
RATE_LADDER = ["+0%", "-5%", "+5%", "-8%", "+8%", "-12%", "+10%", "+3%"]

# Expanded Edge-TTS pools (language display name → gender → voice list)
VOICE_POOLS = {
    "English": {
        "Male": [
            "en-US-GuyNeural", "en-US-DavisNeural", "en-US-ChristopherNeural",
            "en-US-EricNeural", "en-US-SteffanNeural", "en-GB-RyanNeural",
            "en-AU-WilliamMultilingualNeural", "en-CA-LiamNeural",
        ],
        "Female": [
            "en-US-JennyNeural", "en-US-AriaNeural", "en-US-SaraNeural",
            "en-US-MichelleNeural", "en-US-AnaNeural", "en-GB-SoniaNeural",
            "en-AU-NatashaNeural", "en-CA-ClaraNeural",
        ],
    },
    "Chinese": {
        "Male": [
            "zh-CN-YunxiNeural", "zh-CN-YunjianNeural", "zh-CN-YunyangNeural",
            "zh-CN-YunxiaNeural", "zh-TW-YunJheNeural", "zh-HK-WanLungNeural",
        ],
        "Female": [
            "zh-CN-XiaoxiaoNeural", "zh-CN-XiaoyiNeural", "zh-CN-liaoning-XiaobeiNeural",
            "zh-TW-HsiaoChenNeural", "zh-HK-HiuMaanNeural", "zh-HK-HiuGaaiNeural",
        ],
    },
    "Spanish": {
        "Male": [
            "es-ES-AlvaroNeural", "es-MX-JorgeNeural", "es-AR-TomasNeural",
            "es-CO-GonzaloNeural", "es-CL-LorenzoNeural", "es-US-AlonsoNeural",
        ],
        "Female": [
            "es-ES-ElviraNeural", "es-MX-DaliaNeural", "es-AR-ElenaNeural",
            "es-CO-SalomeNeural", "es-CL-CatalinaNeural", "es-US-PalomaNeural",
        ],
    },
    "French": {
        "Male": [
            "fr-FR-HenriNeural", "fr-FR-RemyMultilingualNeural", "fr-CA-JeanNeural",
            "fr-CA-AntoineNeural", "fr-BE-GerardNeural",
        ],
        "Female": [
            "fr-FR-DeniseNeural", "fr-FR-EloiseNeural", "fr-FR-VivienneMultilingualNeural",
            "fr-CA-SylvieNeural", "fr-BE-CharlineNeural",
        ],
    },
    "German": {
        "Male": ["de-DE-ConradNeural", "de-DE-KillianNeural", "de-AT-JonasNeural"],
        "Female": ["de-DE-AmalaNeural", "de-DE-KatjaNeural", "de-AT-IngridNeural"],
    },
    "Japanese": {
        "Male": ["ja-JP-KeitaNeural", "ja-JP-DaichiNeural"],
        "Female": ["ja-JP-NanamiNeural", "ja-JP-AoiNeural", "ja-JP-MayuNeural", "ja-JP-ShioriNeural"],
    },
    "Korean": {
        "Male": ["ko-KR-InJoonNeural", "ko-KR-HyunsuMultilingualNeural", "ko-KR-BongJinNeural"],
        "Female": ["ko-KR-SunHiNeural", "ko-KR-JiMinNeural", "ko-KR-SeoHyeonNeural"],
    },
    "Russian": {
        "Male": ["ru-RU-DmitryNeural"],
        "Female": ["ru-RU-SvetlanaNeural", "ru-RU-DariyaNeural"],
    },
    "Italian": {
        "Male": ["it-IT-DiegoNeural", "it-IT-GiuseppeNeural"],
        "Female": ["it-IT-ElsaNeural", "it-IT-IsabellaNeural"],
    },
    "Vietnamese": {
        "Male": ["vi-VN-NamMinhNeural"],
        "Female": ["vi-VN-HoaiMyNeural"],
    },
    "Khmer": {
        "Male": ["km-KH-PisethNeural"],
        "Female": ["km-KH-SreymomNeural"],
    },
}


def _safe_slug(name: str) -> str:
    s = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE).strip().lower()
    s = re.sub(r"[-\s]+", "_", s)
    return (s or "speaker")[:40]


def emotion_modifiers(emotion: str) -> Dict[str, str]:
    if not emotion:
        return dict(EMOTION_MODIFIERS["Neutral"])
    key = emotion.strip()
    if key in EMOTION_MODIFIERS:
        return dict(EMOTION_MODIFIERS[key])
    # fuzzy
    low = key.lower()
    for k, v in EMOTION_MODIFIERS.items():
        if k.lower() in low or low in k.lower():
            return dict(v)
    return dict(EMOTION_MODIFIERS["Neutral"])


def get_voice_pool(target_lang: str, gender: str) -> List[str]:
    """
    Edge neural voices for multi-cast. Uses expanded VOICE_POOLS when present,
    otherwise the central language_registry (covers 70+ Edge locales).
    """
    g = "Female" if str(gender).lower().startswith("f") else "Male"
    # Prefer explicit multi-cast pools (richer variety for major languages)
    try:
        from language_registry import resolve_display_name, get_voice_pool_for_language
        resolved = resolve_display_name(target_lang) or target_lang
    except Exception:
        resolved = target_lang
        get_voice_pool_for_language = None

    pools = VOICE_POOLS.get(resolved) or VOICE_POOLS.get(target_lang) or {}
    from_pool = list(pools.get(g) or pools.get("Male") or [])
    if from_pool:
        return from_pool

    if get_voice_pool_for_language:
        reg = get_voice_pool_for_language(resolved or target_lang, g)
        if reg:
            return reg
    return ["en-US-JennyNeural"] if g == "Female" else ["en-US-GuyNeural"]


def assign_distinct_edge_voice(
    target_lang: str,
    gender: str,
    index: int,
    base_emotion: str = "Neutral",
) -> Dict[str, Any]:
    """
    Build a unique Edge-TTS voice dict for the Nth speaker of a gender.
    Uses multiple neural voices when available, else pitch/rate ladders.
    """
    pool = get_voice_pool(target_lang, gender)
    voice_id = pool[index % len(pool)]
    ladder_i = index // max(1, len(pool))  # extra distinctness after pool exhausted
    pitch_ladder = FEMALE_PITCH_LADDER if str(gender).lower().startswith("f") else MALE_PITCH_LADDER
    base_pitch = pitch_ladder[index % len(pitch_ladder)]
    base_rate = RATE_LADDER[(index + ladder_i) % len(RATE_LADDER)]

    emo = emotion_modifiers(base_emotion)
    # Keep pitch ladder for character IDENTITY; emotion mainly changes rate/volume
    # (small pitch nudge from emotion, but ladder remains dominant)
    return {
        "voice": voice_id,
        "rate": emo.get("rate", base_rate) if base_emotion and base_emotion != "Neutral" else base_rate,
        "pitch": base_pitch,
        "volume": emo.get("volume", "+0%"),
        "emotion": base_emotion or "Neutral",
        "gender": gender,
        "variant_index": index,
    }


def pick_best_speaker_window(segments: List[dict], speaker: str, min_sec: float = 4.0, max_sec: float = 12.0) -> Optional[Tuple[float, float]]:
    """
    Pick the best contiguous time window for cloning a speaker:
    prefer longer clean lines, merge adjacent lines of same speaker.
    """
    spk_segs = [s for s in segments if s.get("speaker") == speaker]
    if not spk_segs:
        return None
    spk_segs = sorted(spk_segs, key=lambda s: float(s.get("start", 0)))

    # Score individual segments by duration
    best = None
    best_score = -1.0
    for s in spk_segs:
        start = float(s.get("start", 0))
        end = float(s.get("end", start))
        dur = end - start
        text = (s.get("original_text") or s.get("text") or "").strip()
        score = dur + min(2.0, len(text) / 40.0)
        if dur >= 1.0 and score > best_score:
            best_score = score
            best = (start, end)

    # Try merging adjacent same-speaker gaps < 0.6s into longer windows
    merged = []
    cur_s = float(spk_segs[0]["start"])
    cur_e = float(spk_segs[0]["end"])
    for s in spk_segs[1:]:
        st, en = float(s["start"]), float(s["end"])
        if st - cur_e <= 0.6:
            cur_e = en
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = st, en
    merged.append((cur_s, cur_e))

    for st, en in merged:
        dur = en - st
        if dur < min_sec:
            continue
        # Cap window
        if dur > max_sec:
            # take middle max_sec
            mid = (st + en) / 2
            st2 = mid - max_sec / 2
            en2 = mid + max_sec / 2
        else:
            st2, en2 = st, en
        score = (en2 - st2) + 1.0
        if score > best_score:
            best_score = score
            best = (st2, en2)

    if best is None and spk_segs:
        s = max(spk_segs, key=lambda x: float(x.get("end", 0)) - float(x.get("start", 0)))
        best = (float(s["start"]), float(s["end"]))
    return best


def extract_speaker_reference(
    ffmpeg_path: str,
    audio_path: str,
    start: float,
    end: float,
    out_wav: str,
    log=None,
) -> bool:
    """Extract mono 16kHz reference clip for one speaker."""
    import process_manager

    dur = max(0.5, end - start)
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    af = "highpass=f=80,lowpass=f=8000,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11"
    cmd = [
        ffmpeg_path, "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{dur:.3f}",
        "-i", audio_path,
        "-ac", "1", "-ar", "16000",
        "-af", af,
        out_wav,
    ]
    try:
        r = process_manager.run_ffmpeg(cmd, log_callback=log)
        return r.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000
    except Exception as e:
        if log:
            log(f"[MULTI-CAST] Extract failed: {e}")
        return False


def build_multi_character_cast(
    segments: List[dict],
    target_lang: str,
    speaker_profiles: Optional[Dict[str, dict]] = None,
    gender_assignments: Optional[Dict[str, dict]] = None,
    audio_path: str = None,
    project_folder: str = None,
    ffmpeg_path: str = "ffmpeg",
    clone_mode: bool = True,
    log_callback=None,
    base_clone_wav: str = None,
    base_clone_transcript: str = None,
) -> Dict[str, Any]:
    """
    Create voice_mapping for every unique speaker with distinct voices + emotions.
    When clone_mode and audio_path exist, extract per-speaker VoxCPM refs.

    Returns:
      {
        "voice_mapping": {speaker: voice_dict},
        "speaker_refs": {speaker: {"wav": path, "transcript": str, "window": [s,e]}},
        "cast_summary": [...]
      }
    """
    def _log(msg):
        if log_callback:
            log_callback(msg)

    speaker_profiles = speaker_profiles or {}
    gender_assignments = gender_assignments or {}

    # Preserve speaker order by first appearance
    seen = []
    for s in segments:
        spk = s.get("speaker") or "Speaker"
        if spk not in seen:
            seen.append(spk)

    male_i = 0
    female_i = 0
    voice_mapping: Dict[str, Any] = {}
    speaker_refs: Dict[str, dict] = {}
    cast_summary = []

    refs_dir = None
    if project_folder:
        refs_dir = os.path.join(project_folder, "character_voice_refs")
        os.makedirs(refs_dir, exist_ok=True)
    elif audio_path:
        refs_dir = os.path.join(os.path.dirname(os.path.abspath(audio_path)), "character_voice_refs")
        os.makedirs(refs_dir, exist_ok=True)

    for spk in seen:
        prof = speaker_profiles.get(spk, {})
        ginfo = gender_assignments.get(spk, {})
        gender = prof.get("gender") or ginfo.get("gender") or "Male"
        if str(gender).lower() in ("unknown", ""):
            gender = "Male"
        age = prof.get("age") or "Adult"
        emotion = prof.get("emotion") or "Neutral"
        style = prof.get("speaking_style") or ""
        narrator = bool(prof.get("narrator"))

        if str(gender).lower().startswith("f"):
            idx = female_i
            female_i += 1
        else:
            idx = male_i
            male_i += 1

        if narrator:
            emotion = emotion if emotion not in ("Neutral",) else "Calm"

        edge_voice = assign_distinct_edge_voice(target_lang, gender, idx, emotion)

        # Per-speaker clone sample from original video audio
        clone_wav = None
        clone_tr = ""
        window = None
        if clone_mode and audio_path and os.path.exists(audio_path) and refs_dir:
            window = pick_best_speaker_window(segments, spk)
            if window:
                slug = _safe_slug(spk)
                out_wav = os.path.join(refs_dir, f"{slug}_ref.wav")
                ok = extract_speaker_reference(
                    ffmpeg_path, audio_path, window[0], window[1], out_wav, log=_log
                )
                if ok:
                    clone_wav = out_wav
                    # Use original dialogue in that window as transcript
                    texts = []
                    for s in segments:
                        if s.get("speaker") != spk:
                            continue
                        st, en = float(s.get("start", 0)), float(s.get("end", 0))
                        if st >= window[0] - 0.15 and en <= window[1] + 0.15:
                            t = (s.get("original_text") or s.get("text") or "").strip()
                            if t:
                                texts.append(t)
                    clone_tr = " ".join(texts).strip()
                    speaker_refs[spk] = {
                        "wav": clone_wav,
                        "transcript": clone_tr,
                        "window": [window[0], window[1]],
                    }
                    _log(f"[MULTI-CAST] Clone ref for '{spk}': {window[0]:.1f}s–{window[1]:.1f}s → {os.path.basename(out_wav)}")

        # If no per-speaker clip, fall back to global pro VO (with pitch variant for identity)
        if not clone_wav and base_clone_wav and os.path.exists(base_clone_wav):
            clone_wav = base_clone_wav
            clone_tr = base_clone_transcript or ""

        voice_dict = {
            "voice": clone_wav if clone_wav else edge_voice["voice"],
            "edge_voice": edge_voice["voice"],
            "rate": edge_voice["rate"],
            "pitch": edge_voice["pitch"],
            "volume": edge_voice["volume"],
            "emotion": emotion,
            "gender": gender,
            "age": age,
            "speaking_style": style,
            "narrator": narrator,
            "clone_wav": clone_wav or "",
            "clone_transcript": clone_tr,
            "variant_index": idx,
        }
        voice_mapping[spk] = voice_dict
        cast_summary.append({
            "speaker": spk,
            "gender": gender,
            "age": age,
            "emotion": emotion,
            "voice": voice_dict["voice"],
            "edge_voice": edge_voice["voice"],
            "cloned": bool(clone_wav and clone_wav != base_clone_wav),
        })
        _log(
            f"[MULTI-CAST] {spk} → {gender}/{age} emotion={emotion} "
            f"voice={os.path.basename(str(voice_dict['voice'])) if clone_wav else edge_voice['voice']} "
            f"pitch={edge_voice['pitch']} rate={edge_voice['rate']}"
        )

    # Persist cast sheet
    if project_folder:
        try:
            cast_path = os.path.join(project_folder, "multi_character_cast.json")
            with open(cast_path, "w", encoding="utf-8") as f:
                json.dump({
                    "target_lang": target_lang,
                    "speakers": cast_summary,
                    "voice_mapping": voice_mapping,
                    "speaker_refs": speaker_refs,
                }, f, indent=2, ensure_ascii=False)
            _log(f"[MULTI-CAST] Saved cast sheet ({len(seen)} characters) → multi_character_cast.json")
        except Exception as e:
            _log(f"[MULTI-CAST] Failed to save cast sheet: {e}")

    return {
        "voice_mapping": voice_mapping,
        "speaker_refs": speaker_refs,
        "cast_summary": cast_summary,
    }


def apply_line_emotions(
    segments: List[dict],
    speaker_profiles: Optional[Dict[str, dict]] = None,
    call_gemini=None,
    log_callback=None,
) -> List[dict]:
    """
    Assign per-line emotion.
    Uses speaker default, then optional Gemini batch for expressive lines.
    """
    def _log(msg):
        if log_callback:
            log_callback(msg)

    speaker_profiles = speaker_profiles or {}
    for seg in segments:
        spk = seg.get("speaker", "Speaker")
        if not seg.get("emotion"):
            seg["emotion"] = (speaker_profiles.get(spk) or {}).get("emotion") or "Neutral"

    # Optional Gemini pass for richer per-line emotion (batch)
    if call_gemini and len(segments) > 0:
        batch = []
        for i, seg in enumerate(segments):
            text = (seg.get("original_text") or seg.get("text") or "").strip()
            if not text:
                continue
            batch.append({
                "id": i,
                "speaker": seg.get("speaker", ""),
                "text": text[:200],
                "default_emotion": seg.get("emotion", "Neutral"),
            })
        # Cap batch size
        if batch:
            sample = batch[:80]
            prompt = (
                "You are a dialogue emotion tagger for dubbing actors.\n"
                "For each line, pick ONE emotion from: "
                "Neutral, Happy, Sad, Angry, Fearful, Excited, Calm, Warm, Gentle, "
                "Worried, Urgent, Innocent, Crying, Soft, Tender, Nervous, Scared, "
                "Shouting, Whisper, Serious, Romantic, Playful, Determined, Ashamed, Surprised, Deep Calm.\n"
                "Prefer drama-accurate labels (Worried/Urgent/Crying/Innocent) when clear from text.\n"
                "Return ONLY a JSON array of {\"id\": number, \"emotion\": string}.\n\n"
                f"Lines:\n{json.dumps(sample, ensure_ascii=False)}"
            )
            try:
                res = call_gemini(prompt, response_mime_json=True)
                items = res
                if isinstance(res, dict):
                    items = res.get("emotions") or res.get("segments") or res.get("items") or []
                if isinstance(items, list):
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        idx = item.get("id")
                        emo = item.get("emotion")
                        if idx is not None and emo and 0 <= int(idx) < len(segments):
                            segments[int(idx)]["emotion"] = emo
                    _log(f"[MULTI-CAST] Tagged emotions for {len(items)} lines via AI.")
            except Exception as e:
                _log(f"[MULTI-CAST] Line emotion AI pass skipped: {e}")

    return segments


def resolve_delivery_for_segment(seg: dict, voice_mapping: dict) -> Dict[str, Any]:
    """
    Merge character voice mapping + line emotion into final TTS delivery params.

    Professional dub defaults:
      - Rate near 1.0 (emotion may nudge slightly)
      - Volume at least full speaking level (never intentionally quiet except Whisper)
      - Pitch includes character identity + age bias (children slightly higher)
    """
    spk = seg.get("speaker", "Default Speaker")
    base = voice_mapping.get(spk, {})
    if not isinstance(base, dict):
        base = {"voice": base}

    line_emo = seg.get("emotion") or base.get("emotion") or "Neutral"
    emo_mod = emotion_modifiers(line_emo)

    gender = (
        seg.get("gender")
        or base.get("gender")
        or "Auto"
    )
    age = seg.get("age") or base.get("age") or "Adult"
    speaking_style = base.get("speaking_style") or seg.get("speaking_style") or ""

    # Character pitch identity first; add age bias (child ↑) then small emotion pitch
    base_pitch = base.get("pitch") or "+0Hz"
    pitch = _combine_pitch(base_pitch, age_pitch_bias(age))
    pitch = _combine_pitch(pitch, emo_mod.get("pitch") or "+0Hz")

    # Prefer normal speed; apply emotion rate when not Neutral
    if line_emo and str(line_emo).lower() not in ("neutral", "none", ""):
        rate = emo_mod.get("rate") or base.get("rate") or "+0%"
    else:
        rate = base.get("rate") or "+0%"

    # Full speaking volume (100% target): never quiet except Whisper
    volume = emo_mod.get("volume") or base.get("volume") or "+0%"
    try:
        m = re.search(r"([+-]?\d+)", str(volume))
        vol_n = int(m.group(1)) if m else 0
    except Exception:
        vol_n = 0
    emo_l = str(line_emo).lower()
    if emo_l not in ("whisper", "soft") and vol_n < 0:
        vol_n = 0
    # Strong, easy-to-hear drama dialogue (Edge applies offline in post_process)
    if emo_l == "whisper":
        volume = f"{max(-12, vol_n):+d}%"
    elif emo_l == "soft":
        volume = f"{max(0, vol_n):+d}%"
    else:
        # Floor at +8% so lines stay loud and clear over BGM
        volume = f"{max(8, vol_n):+d}%"

    voice = base.get("clone_wav") or base.get("voice") or ""
    edge_voice = base.get("edge_voice") or base.get("voice") or ""
    if isinstance(voice, str) and not voice.lower().endswith((".wav", ".pth")) and not os.path.exists(str(voice)):
        edge_voice = voice

    return {
        "voice": voice,
        "edge_voice": edge_voice,
        "rate": rate,
        "pitch": pitch,
        "volume": volume,
        "emotion": line_emo,
        "gender": gender,
        "age": age,
        "speaking_style": speaking_style,
        "clone_wav": base.get("clone_wav") or "",
        "clone_transcript": base.get("clone_transcript") or "",
    }
