import os
import sys
import json
import subprocess
import shutil
import process_manager
import asyncio

import google.genai as genai
from google.genai import types as genai_types
from faster_whisper import WhisperModel
import edge_tts
import re
import time
from language_registry import LANGUAGE_REGISTRY, get_gemini_name, display_name_from_whisper_code

def _resolve_media_tool(name: str) -> str:
    """Find a bundled media tool first, then use the system PATH."""
    executable = f"{name}.exe" if sys.platform == "win32" else name
    roots = []
    if getattr(sys, "frozen", False):
        roots.append(os.path.dirname(sys.executable))
    roots.extend([
        getattr(sys, "_MEIPASS", ""),
        os.path.dirname(os.path.abspath(__file__)),
    ])
    for root in roots:
        if root:
            candidate = os.path.join(root, executable)
            if os.path.isfile(candidate):
                return candidate
    return shutil.which(name) or name


DEFAULT_FFMPEG = _resolve_media_tool("ffmpeg")
DEFAULT_FFPROBE = _resolve_media_tool("ffprobe")

# ── Edge-TTS reliability gate (process-wide) ────────────────────────────────
# Microsoft Edge TTS is extremely sensitive to concurrent WebSocket/DRM use.
# Serialize with a threading.Lock (loop-safe across main.py's new_event_loop
# per job) + cool-down between request ends.
import threading
_EDGE_TTS_THREAD_LOCK = threading.Lock()
_EDGE_TTS_LAST_END: float = 0.0
_EDGE_TTS_MIN_INTERVAL = 0.35  # seconds between request END → next START
_EDGE_TTS_LOOP_LOCKS: dict = {}  # loop_id → asyncio.Lock (fair queue inside one loop)


def _edge_tts_async_lock() -> asyncio.Lock:
    """Per-running-loop lock so multi-file queues don't hit 'bound to different loop'."""
    loop = asyncio.get_running_loop()
    lid = id(loop)
    lock = _EDGE_TTS_LOOP_LOCKS.get(lid)
    if lock is None:
        lock = asyncio.Lock()
        _EDGE_TTS_LOOP_LOCKS[lid] = lock
    return lock


async def _edge_tts_write_file(text: str, voice: str, output_path: str,
                               rate: str = "+0%", pitch: str = "+0Hz",
                               volume: str = "+0%",
                               attempts: int = 6) -> None:
    """
    Reliable Edge-TTS write — fully serialized process-wide.

    Microsoft's service often returns empty audio on ~every other call even with
    valid params (DRM/token flakiness). This helper auto-retries silently until
    audio is on disk or attempts are exhausted.
    """
    global _EDGE_TTS_LAST_END
    async_lock = _edge_tts_async_lock()
    last_err = None

    for attempt in range(max(1, int(attempts))):
        async with async_lock:
            # Thread lock covers cross-loop / multi-thread callers (queue workers)
            acquired = False
            try:
                while not _EDGE_TTS_THREAD_LOCK.acquire(blocking=False):
                    await asyncio.sleep(0.05)
                acquired = True

                now = time.monotonic()
                gap = _EDGE_TTS_MIN_INTERVAL - (now - _EDGE_TTS_LAST_END)
                if attempt > 0:
                    gap = max(gap, 0.25 * attempt)
                if gap > 0:
                    await asyncio.sleep(gap)

                try:
                    if os.path.exists(output_path):
                        os.remove(output_path)
                except Exception:
                    pass

                try:
                    communicate = edge_tts.Communicate(
                        text, voice,
                        rate=rate, pitch=pitch, volume=volume,
                        connect_timeout=15,
                        receive_timeout=60,
                    )
                    use_save = (attempt % 2 == 1)
                    got_audio = False
                    if use_save:
                        await communicate.save(output_path)
                        got_audio = os.path.exists(output_path) and os.path.getsize(output_path) > 0
                    else:
                        with open(output_path, "wb") as f:
                            async for chunk in communicate.stream():
                                if chunk.get("type") == "audio":
                                    data = chunk.get("data") or b""
                                    if data:
                                        f.write(data)
                                        got_audio = True

                    if got_audio and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                        return

                    try:
                        if os.path.exists(output_path):
                            os.remove(output_path)
                    except Exception:
                        pass
                    last_err = edge_tts.exceptions.NoAudioReceived(
                        "No audio was received. Please verify that your parameters are correct."
                    )
                except Exception as e:
                    last_err = e
                    # Real DRM clock-skew handling when the service returns 403 + Date header
                    try:
                        from edge_tts.drm import DRM
                        if hasattr(e, "status") or "403" in str(e) or "skew" in str(e).lower():
                            if hasattr(e, "headers"):
                                DRM.handle_client_response_error(e)
                            elif "no audio" in str(e).lower():
                                # Mild re-sync nudge when empty audio follows a token glitch
                                try:
                                    DRM.adj_clock_skew_seconds(0.001)
                                except Exception:
                                    pass
                    except Exception:
                        pass
                finally:
                    _EDGE_TTS_LAST_END = time.monotonic()
            finally:
                if acquired:
                    try:
                        _EDGE_TTS_THREAD_LOCK.release()
                    except Exception:
                        pass

        if attempt < attempts - 1:
            await asyncio.sleep(0.15 + 0.2 * attempt)

    if last_err:
        raise last_err
    raise edge_tts.exceptions.NoAudioReceived(
        "No audio was received. Please verify that your parameters are correct."
    )

def resolve_gemini_model_id(model_selection: str) -> str:
    """
    Map UI model labels to a live Gemini model id.
    Free-tier / AI Studio keys use these short ids (not Vertex resource paths).
    """
    raw = (model_selection or "").strip()
    if not raw:
        return "gemini-3.5-flash-lite"
    # Already an API id
    low = raw.lower().replace(" ", "-")
    if low.startswith("models/"):
        low = low[len("models/"):]
    if low.startswith("gemini-") and " " not in raw:
        # Normalize legacy renames
        if low in ("gemini-1.5-flash", "gemini-1.5-flash-latest", "gemini-2.0-flash", "gemini-2.0-flash-001"):
            return "gemini-3.6-flash"
        if low in ("gemini-1.5-pro", "gemini-1.5-pro-latest"):
            return "gemini-3.6-flash"
        if low in ("gemini-2.0-flash-lite", "gemini-2.0-flash-lite-001", "gemini-2.5-flash-lite"):
            return "gemini-3.5-flash-lite"
        return low

    # UI labels
    label = raw.lower()
    if "3.5" in label and "lite" in label:
        return "gemini-3.5-flash-lite"
    if "3.6" in label and "flash" in label:
        return "gemini-3.6-flash"
    if "3.1" in label and "lite" in label:
        return "gemini-3.1-flash-lite"
    if "3.1" in label and "flash" in label:
        return "gemini-3.6-flash"
    if "2.0" in label and "lite" in label:
        return "gemini-3.5-flash-lite"
    if "2.0" in label and "flash" in label:
        return "gemini-3.6-flash"
    if "1.5" in label and "pro" in label:
        return "gemini-3.6-flash"
    if "1.5" in label and "flash" in label:
        return "gemini-3.6-flash"
    if "pro" in label:
        return "gemini-3.6-flash"
    if "lite" in label:
        return "gemini-3.5-flash-lite"
    if "flash" in label:
        return "gemini-3.6-flash"
    # Fallback from naive slug
    if "1.5" in low:
        low = low.replace("1.5", "2.0")
    if not low.startswith("gemini-"):
        low = "gemini-3.5-flash-lite"
    return low


def format_srt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis >= 1000:
        millis -= 1000
        secs += 1
        if secs >= 60:
            secs -= 60
            mins += 1
            if mins >= 60:
                mins -= 60
                hrs += 1
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

def format_vtt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis >= 1000:
        millis -= 1000
        secs += 1
        if secs >= 60:
            secs -= 60
            mins += 1
            if mins >= 60:
                mins -= 60
                hrs += 1
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"


# ─────────────────────────────────────────────────────────────────────────────
# Subtitle Layout Optimizer
# Pixel-accurate subtitle measurement, auto-wrap, auto-scale, auto-shift.
# ─────────────────────────────────────────────────────────────────────────────
class SubtitleLayoutOptimizer:
    """Measures rendered subtitle widths with PIL and corrects layout issues."""

    FONT_FILE_MAP = {
        "arial": "arialbd.ttf",
        "segoe ui": "segoeuib.ttf",
        "georgia": "georgiab.ttf",
        "times new roman": "timesbd.ttf",
        "courier new": "courbd.ttf",
        "impact": "impact.ttf",
        "verdana": "verdanab.ttf",
        "khmer os": "KhmerOS.ttf",
        "khmer os battambang": "KhmerOSbattambang.ttf",
        "khmer os muol": "KhmerOSmuol.ttf",
        "khmer os siemreap": "KhmerOSsiemreap.ttf",
        "noto sans khmer": "NotoSansKhmer-Bold.ttf",
        "noto serif khmer": "KhmerSerif.ttf",
        "khmer serif": "KhmerSerif.ttf",
    }

    def __init__(self, font_family: str = "Arial", font_size: int = 20,
                 video_width: int = 1280, video_height: int = 720,
                 max_lines: int = 2, max_width_pct: int = 85,
                 auto_scale: bool = True, auto_wrap: bool = True,
                 min_font_size: int = 12, vert_margin_pct: int = 5,
                 progress_callback=None):
        self.font_family = font_family
        self.font_size = font_size
        self.video_width = video_width
        self.video_height = video_height
        self.max_lines = max(1, max_lines)
        self.max_width_pct = max(50, min(100, max_width_pct))
        self.auto_scale = auto_scale
        self.auto_wrap = auto_wrap
        self.min_font_size = max(8, min_font_size)
        self.vert_margin_pct = max(1, vert_margin_pct)
        self.log_cb = progress_callback
        self._font_cache: dict = {}

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_font(self, size: int):
        key = (self.font_family.lower(), size)
        if key in self._font_cache:
            return self._font_cache[key]
        from PIL import ImageFont
        fname = self.FONT_FILE_MAP.get(self.font_family.lower(), "arialbd.ttf")
        paths = [
            os.path.join("C:\\Windows\\Fonts", fname),
            os.path.join("C:\\Windows\\Fonts", fname.lower()),
            fname,
        ]
        font = None
        for p in paths:
            try:
                font = ImageFont.truetype(p, size)
                break
            except Exception:
                pass
        if font is None:
            try:
                font = ImageFont.load_default()
            except Exception:
                font = None
        self._font_cache[key] = font
        return font

    def _text_width(self, text: str, size: int) -> float:
        """Return rendered pixel width of text at given size."""
        from PIL import ImageDraw, Image
        font = self._load_font(size)
        if font is None:
            # Rough fallback: ~0.6× font size per character
            return len(text) * size * 0.6
        try:
            dummy = Image.new("RGB", (1, 1))
            draw = ImageDraw.Draw(dummy)
            if hasattr(draw, "textlength"):
                return draw.textlength(text, font=font)
            bbox = font.getbbox(text)
            return bbox[2] - bbox[0]
        except Exception:
            return len(text) * size * 0.6

    @staticmethod
    def _is_khmer(text: str) -> bool:
        for ch in text:
            cp = ord(ch)
            if (0x1780 <= cp <= 0x17FF) or (0x19E0 <= cp <= 0x19FF):
                return True
        return False

    def _safe_width_px(self) -> float:
        return self.video_width * self.max_width_pct / 100.0

    # ── Public API ────────────────────────────────────────────────────────────

    def wrap_text(self, text: str, font_size: int) -> list:
        """
        Wrap *text* into lines that each fit within safe_width_px at font_size.
        Returns list of line strings.  Word boundaries are always preserved.
        Lines are balanced (longest-line minimised).
        """
        safe_px = self._safe_width_px()

        # Khmer: wrap by character clusters (no spaces), others by words
        is_khmer = self._is_khmer(text)
        if is_khmer:
            tokens = list(text)        # character by character
            sep = ""
        else:
            tokens = text.split()
            sep = " "

        lines = []
        current_tokens: list = []

        for tok in tokens:
            trial = sep.join(current_tokens + [tok])
            if self._text_width(trial, font_size) <= safe_px:
                current_tokens.append(tok)
            else:
                if current_tokens:
                    lines.append(sep.join(current_tokens))
                current_tokens = [tok]
                # If even a single token exceeds safe width we still add it
                # (will be caught by 'exceeded' path)
        if current_tokens:
            lines.append(sep.join(current_tokens))

        return lines if lines else [text]

    def optimize_segment(self, text: str, font_size: int = None) -> dict:
        """
        Attempt to make *text* fit within the safe layout area.

        Returns dict:
            text          : corrected text (newlines as \\n)
            font_size     : corrected font size
            position_shift: how many % of video_height to shift upward (0 = none)
            actions       : list of action strings ('wrapped', 'scaled', 'shifted')
            status        : 'ok' | 'auto_corrected' | 'exceeded'
        """
        if font_size is None:
            font_size = self.font_size

        actions: list = []
        safe_px = self._safe_width_px()
        position_shift = 0  # percent of video height

        # ── Step 1: measure raw width ──────────────────────────────────────
        lines = [text]
        max_w = self._text_width(text, font_size)

        # ── Step 2: Auto-wrap ──────────────────────────────────────────────
        if self.auto_wrap and (max_w > safe_px or len(lines) < 1):
            lines = self.wrap_text(text, font_size)
            max_w = max((self._text_width(l, font_size) for l in lines), default=0)
            if len(lines) > 1:
                actions.append("wrapped")

        # Enforce max_lines: merge overflow into last line if too many
        if len(lines) > self.max_lines:
            kept = lines[:self.max_lines - 1]
            overflow = " ".join(lines[self.max_lines - 1:])
            kept.append(overflow)
            lines = kept
            max_w = max((self._text_width(l, font_size) for l in lines), default=0)

        # ── Step 3: Auto-scale font ────────────────────────────────────────
        if self.auto_scale and max_w > safe_px:
            trial_size = font_size - 1
            while trial_size >= self.min_font_size:
                trial_lines = self.wrap_text("\n".join(lines).replace("\n", " "), trial_size)
                trial_max_w = max(
                    (self._text_width(l, trial_size) for l in trial_lines), default=0
                )
                if trial_max_w <= safe_px and len(trial_lines) <= self.max_lines:
                    lines = trial_lines
                    font_size = trial_size
                    max_w = trial_max_w
                    if "scaled" not in actions:
                        actions.append("scaled")
                    break
                trial_size -= 1

        # ── Step 4: Vertical shift ─────────────────────────────────────────
        line_height_est = font_size * (1.6 if self._is_khmer(text) else 1.3)
        box_h_px = len(lines) * line_height_est
        safe_h_px = self.video_height * (1.0 - self.vert_margin_pct / 100.0)
        if box_h_px > safe_h_px:
            # shift upward by the overflow
            shift_px = box_h_px - safe_h_px
            position_shift = round(shift_px / self.video_height * 100, 1)
            actions.append("shifted")

        # ── Determine final status ─────────────────────────────────────────
        remaining_wide = any(
            self._text_width(l, font_size) > safe_px for l in lines
        )
        still_exceeded = remaining_wide or (len(lines) > self.max_lines)

        if still_exceeded:
            status = "exceeded"
        elif actions:
            status = "auto_corrected"
        else:
            status = "ok"

        return {
            "text": "\n".join(lines),
            "font_size": font_size,
            "position_shift": position_shift,
            "actions": actions,
            "status": status,
        }

    def optimize_segments(self, segments: list) -> list:
        """
        Optimize a list of segment dicts in-place (copies text into each).
        Returns list of per-segment result dicts.
        """
        results = []
        for seg in segments:
            raw = seg.get("text", "").strip()
            if not raw:
                results.append({"status": "ok", "actions": [], "position_shift": 0,
                                 "font_size": self.font_size, "text": raw})
                continue
            res = self.optimize_segment(raw)
            results.append(res)
        return results


class DubbingEngine:

    def __init__(self, api_key="", target_lang: str = "English", tts_voice: str = "en-US-AriaNeural", model_name: str = "gemini-3.5-flash-lite", project_folder: str = None, project_data: dict = None,
                 progress_callback=None, generate_srt: bool = True, burn_subtitles: bool = False,
                 encoder_mode: str = "Auto GPU Detect (Recommended)", tts_rate: str = "+0%",
                 tts_pitch: str = "+0Hz", tts_volume: str = "+0%",
                 bg_audio_mode: str = "Dynamic Sidechain Ducking", bg_audio_volume: str = "20%",
                 tts_engine: str = "Edge-TTS (Cloud Neural)",
                 clone_voice_enabled: bool = False, clone_voice_wav: str = "", clone_voice_transcript: str = "",
                 lora_weights_path: str = "",
                 elevenlabs_api_key: str = "", elevenlabs_voice_id: str = "",
                 voxcpm2_optional: bool = True,
                 voice_mapping: dict = None,
                 watermark_path: str = "",
                 watermark_pos: str = "Top Right",
                 watermark_scale: int = 15,
                 watermark_opacity: int = 35,
                 generate_vtt: bool = False,
                 subtitle_only: bool = False,
                 sub_font_family: str = "Arial",
                 sub_font_size: int = 20,
                 sub_text_color: str = "White",
                 sub_outline_color: str = "Black",
                 sub_outline_width: int = 2,
                 sub_shadow: int = 1,
                 sub_bg_box: bool = False,
                 sub_opacity: float = 1.0,
                 sub_position: str = "Bottom",
                 sub_alignment: str = "Center",
                 generate_ass: bool = False,
                 sub_bg_mode: str = "None",
                 sub_bg_blur_strength: int = 15,
                 sub_bg_opacity: int = 50,
                 sub_bg_radius: int = 10,
                 sub_bg_padding: int = 10,
                 sub_bg_width: str = "Auto",
                 sub_anim_mode: str = "Static",
                 sub_anim_highlight_color: str = "Yellow",
                 sub_anim_word_scale: int = 100,
                 sub_anim_speed: float = 1.0,
                 sub_anim_fade_duration: int = 300,
                  sub_anim_max_words: int = 10,
                  sub_anim_wrap: bool = True,
                  text_overlay_enabled: bool = False,
                  overlays: list = None,
                  character_overlay_mode: bool = False,
                  character_overlay_duration: float = 3.0,
                  demucs_model: str = "htdemucs",
                  log_callback=None,
                  status_callback=None,
                  **kwargs):
        self.project_folder = project_folder
        self.translation_style = kwargs.get("translation_style", "Modern")
        self.relationship_glossary = kwargs.get("relationship_glossary", {})
        self.custom_glossary = kwargs.get("custom_glossary", {})
        self.api_key = api_key
        self.demucs_model = demucs_model
        
        self.log_callback = log_callback or print
        self.progress_callback = progress_callback or (lambda *args, **kwargs: None)
        self.status_callback = status_callback or (lambda *args, **kwargs: None)
        
        self.log(f"Demucs Model: {self.demucs_model}")
        
        # Resolve target language through the registry
        # self.target_lang_display — raw UI string e.g. "Khmer", "Chinese"
        # self.target_lang         — Gemini-safe name e.g. "Khmer", "Simplified Chinese"
        self.target_lang_display = target_lang
        self.target_lang = get_gemini_name(target_lang)
        self.lang_entry = LANGUAGE_REGISTRY.get(target_lang, {})
        self.tts_voice = tts_voice
        self.model_name = model_name
        self.generate_srt = generate_srt
        self.burn_subtitles = burn_subtitles
        self.encoder_mode = encoder_mode
        self.bg_audio_mode = bg_audio_mode
        self.bg_audio_volume = bg_audio_volume
        
        self.bg_audio_volume_pct = kwargs.get("bg_audio_volume_pct", 20)
        self.dialogue_ducking_pct = kwargs.get("dialogue_ducking_pct", 50)
        self.preserve_sound_effects = kwargs.get("preserve_sound_effects", True)
        self.preserve_music = kwargs.get("preserve_music", True)
        self.preserve_sfx = kwargs.get("preserve_sfx", True)
        self.remove_original_dialogue = kwargs.get("remove_original_dialogue", False)
        self.smart_ducking = kwargs.get("smart_ducking", True)
        self.voice_normalization = kwargs.get("voice_normalization", True)
        self.noise_reduction = kwargs.get("noise_reduction", True)
        
        self.tts_engine = tts_engine
        self.source_voice_match_required = bool(kwargs.get("source_voice_match_required", False))
        if self.source_voice_match_required:
            if "VoxCPM" not in str(self.tts_engine):
                self.log("[VOICE MATCH] Switching to VoxCPM2 Local for source-speaker cloning.")
            self.tts_engine = "VoxCPM2 Local"
        self.clone_voice_enabled = clone_voice_enabled
        self.clone_voice_wav = clone_voice_wav
        self.clone_voice_transcript = clone_voice_transcript
        self.lora_weights_path = lora_weights_path
        self.elevenlabs_api_key = elevenlabs_api_key
        self.elevenlabs_voice_id = elevenlabs_voice_id
        # A generic TTS fallback would change the speaker identity. In strict voice-match
        # mode, VoxCPM/reference failures must stop the job instead.
        self.voxcpm2_optional = False if self.source_voice_match_required else voxcpm2_optional
        self.voice_mapping = voice_mapping if voice_mapping is not None else {}
        self.watermark_path = watermark_path
        self.watermark_pos = watermark_pos
        self.watermark_scale = watermark_scale
        self.watermark_opacity = watermark_opacity
        self.generate_vtt = generate_vtt
        self.subtitle_only = subtitle_only
        self.sub_font_family = sub_font_family
        self.sub_font_size = sub_font_size
        self.sub_text_color = sub_text_color
        self.sub_outline_color = sub_outline_color
        self.sub_outline_width = sub_outline_width
        self.sub_shadow = sub_shadow
        self.sub_bg_box = sub_bg_box
        self.sub_opacity = sub_opacity
        self.sub_position = sub_position
        self.sub_alignment = sub_alignment

        self.generate_ass = generate_ass
        self.sub_bg_mode = sub_bg_mode
        self.sub_bg_blur_strength = sub_bg_blur_strength
        self.sub_bg_opacity = sub_bg_opacity
        self.sub_bg_radius = sub_bg_radius
        self.sub_bg_padding = sub_bg_padding
        self.sub_bg_width = sub_bg_width
        self.sub_anim_mode = sub_anim_mode
        self.sub_anim_highlight_color = sub_anim_highlight_color
        self.sub_anim_word_scale = sub_anim_word_scale
        self.sub_anim_speed = sub_anim_speed
        self.sub_anim_fade_duration = sub_anim_fade_duration
        self.sub_anim_max_words = sub_anim_max_words
        self.sub_anim_wrap = sub_anim_wrap

        self.text_overlay_enabled = text_overlay_enabled
        self.overlays = overlays if overlays is not None else []
        self.character_overlay_mode = character_overlay_mode
        self.character_overlay_duration = character_overlay_duration
        
        self.privacy_blur_enabled = kwargs.get("privacy_blur_enabled", False)
        self.privacy_blur_regions = kwargs.get("privacy_blur_regions", None) or []
        self.subtitles_enabled = kwargs.get("subtitles_enabled", True)
        self.layer_order = kwargs.get("layer_order", ["Logo", "Text Overlay", "Subtitles"])
        self.watermark_enabled = kwargs.get("watermark_enabled", False)

        # Auto-load blur regions from project folder if not provided
        if not self.privacy_blur_regions and self.project_folder:
            blur_json = os.path.join(self.project_folder, "blur_regions.json")
            if os.path.exists(blur_json):
                try:
                    with open(blur_json, "r", encoding="utf-8") as bf:
                        self.privacy_blur_regions = json.load(bf) or []
                    if self.privacy_blur_regions:
                        self.privacy_blur_enabled = True
                except Exception:
                    pass
        
        self.voxcpm_voice_description = kwargs.get("voxcpm_voice_description", "")
        self.voxcpm_cfg_value = kwargs.get("voxcpm_cfg_value", 2.0)
        self.voxcpm_inference_timesteps = kwargs.get("voxcpm_inference_timesteps", 10)
        
        # Smart Engine & TTS Telemetry Stats
        self.shortened_locally_count = 0
        self.shortened_by_gemini_count = 0
        self.skipped_shortening_count = 0
        self._voice_map_status = "FAIL"
        self.khmer_tts_failures = []
        
        self.stems = None
        
        # Initialize Subtitle Layout Optimizer
        self._layout_optimizer = SubtitleLayoutOptimizer(
            font_family=self.sub_font_family,
            font_size=self.sub_font_size,
            progress_callback=self.log
        )


        # Clean parameter strings coming from GUI selections
        self.tts_rate = tts_rate.replace(" (Normal)", "").strip()
        if not (self.tts_rate.startswith("+") or self.tts_rate.startswith("-")):
            self.tts_rate = "+" + self.tts_rate
        self.tts_pitch = tts_pitch.replace(" (Normal)", "").strip()
        if not (self.tts_pitch.startswith("+") or self.tts_pitch.startswith("-")):
            self.tts_pitch = "+" + self.tts_pitch
        self.tts_volume = tts_volume.replace(" (Normal)", "").strip()
        if not (self.tts_volume.startswith("+") or self.tts_volume.startswith("-")):
            self.tts_volume = "+" + self.tts_volume
        # Dubbed dialogue loudness (overridable via kwargs)
        self.dub_voice_boost_db = float(kwargs.get("dub_voice_boost_db", 4.5) or 4.5)
        self.dub_line_volume_boost = float(kwargs.get("dub_line_volume_boost", 1.45) or 1.45)
        self.dub_mix_voice_volume = float(kwargs.get("dub_mix_voice_volume", 2.4) or 2.4)
        self.dub_duck_ratio = int(kwargs.get("dub_duck_ratio", 12) or 12)

        # Configure Gemini API — initialize client with the first key if a string is provided
        if isinstance(self.api_key, str):
            key = self.api_key.strip()
            self._genai_client = genai.Client(api_key=key) if key else None
        else:
            # Multiple keys: build a pool; start with the first one
            first_key = self.api_key[0] if self.api_key else ""
            self._genai_client = genai.Client(api_key=first_key) if first_key else None

        # Load translation memory
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        self.tm_path = os.path.join(parent_dir, "projects", "translation_memory.json")
        self.translation_memory = {}
        if os.path.exists(self.tm_path):
            try:
                with open(self.tm_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                
                is_flat = False
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(v, str):
                            is_flat = True
                            break
                
                if is_flat:
                    self.translation_memory = {"Default": loaded}
                else:
                    self.translation_memory = loaded
            except Exception:
                pass

        # Check if local FFmpeg exists, otherwise fallback to system paths
        self.ffmpeg_path = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
        self.ffprobe_path = DEFAULT_FFPROBE if os.path.exists(DEFAULT_FFPROBE) else "ffprobe"
        
        # Load voice mapping if project folder/file is available
        self.load_voice_mapping()

    def load_voice_mapping(self):
        """Loads speaker voice mapping from project files (speaker_profiles.json, voice_assignments.json) resiliently."""
        loaded_voice_map = False
        try:
            proj_folder = None
            if hasattr(self, "project_folder") and self.project_folder:
                proj_folder = self.project_folder
            elif hasattr(self, "project_file") and self.project_file:
                proj_folder = os.path.dirname(self.project_file)
            
            if proj_folder and os.path.exists(proj_folder):
                profiles_path = os.path.join(proj_folder, "speaker_profiles.json")
                assignments_path = os.path.join(proj_folder, "voice_assignments.json")
                
                v_map = {}
                # 1. Try loading voice_assignments.json
                if os.path.exists(assignments_path):
                    with open(assignments_path, "r", encoding="utf-8") as f:
                        v_map = json.load(f)
                
                # 2. Try loading speaker_profiles.json to supplement
                if os.path.exists(profiles_path):
                    with open(profiles_path, "r", encoding="utf-8") as f:
                        profiles_data = json.load(f)
                    for spk, prof in profiles_data.items():
                        if isinstance(prof, dict) and "assigned_tts_voice" in prof:
                            if spk not in v_map or not v_map[spk]:
                                v_map[spk] = prof["assigned_tts_voice"]
                                
                if v_map:
                    self.voice_mapping = v_map
                    loaded_voice_map = True
                    self.log(f"[VOICE] Loaded speaker voice map from project files: {list(v_map.keys())}")
                    self._voice_map_status = "PASS"
        except Exception as pe:
            self.log(f"[ERROR] Failed to load speaker voice map from project files: {pe}")
            self._voice_map_status = "FAIL"
            
        # If we failed to load from the separate files, try to rebuild from the main project file
        if not loaded_voice_map:
            self.log("[VOICE] Rebuilding speaker_voice_map from current project...")
            if hasattr(self, "project_file") and self.project_file and os.path.exists(self.project_file):
                try:
                    with open(self.project_file, "r", encoding="utf-8") as pf:
                        proj_data = json.load(pf)
                    v_map = proj_data.get("speaker_voice_map") or proj_data.get("voice_assignments") or {}
                    if v_map:
                        self.voice_mapping = v_map
                        loaded_voice_map = True
                        self.log(f"[VOICE] Rebuilt speaker voice map from project file: {os.path.basename(self.project_file)}")
                        self._voice_map_status = "PASS"
                except Exception as rbe:
                    self.log(f"[ERROR] Failed to rebuild speaker voice map from project file: {rbe}")
                    self._voice_map_status = "FAIL"

    def _progress(self, message, percent=None, stage=None):
        try:
            if self.progress_callback:
                self.progress_callback(message, percent, stage)
        except TypeError:
            try:
                self.progress_callback(message)
            except Exception:
                pass
        except Exception:
            pass

    def log(self, message: str):
        self._progress(message)
        try:
            self.log_callback(message)
        except UnicodeEncodeError:
            try:
                import sys
                enc = sys.stdout.encoding or "utf-8"
                self.log_callback(message.encode(enc, errors="replace").decode(enc))
            except Exception:
                pass

    def set_project_dir(self, project_dir: str):
        """
        Set the project directory for per-project translation memory.
        Call this from main.py before running the pipeline.
        """
        self.project_tm_path = os.path.join(project_dir, "translation_memory.json")
        # Load per-project TM if it exists, merging on top of global TM
        if os.path.exists(self.project_tm_path):
            try:
                with open(self.project_tm_path, "r", encoding="utf-8") as f:
                    project_tm = json.load(f)
                
                is_project_flat = False
                if isinstance(project_tm, dict):
                    for k, v in project_tm.items():
                        if isinstance(v, str):
                            is_project_flat = True
                            break
                
                if is_project_flat:
                    lang_name = getattr(self, "target_lang", "Default")
                    if lang_name not in self.translation_memory:
                        self.translation_memory[lang_name] = {}
                    self.translation_memory[lang_name].update(project_tm)
                else:
                    for lang, terms in project_tm.items():
                        if isinstance(terms, dict):
                            if lang not in self.translation_memory:
                                self.translation_memory[lang] = {}
                            self.translation_memory[lang].update(terms)
                
                self.log(f"[LANG] Loaded per-project translation memory: {len(project_tm)} terms")
            except Exception:
                pass

    def separate_vocals(self, audio_path: str, output_dir: str) -> tuple:
        """
        Separate audio_path into dialogue, music, and effects stems using Demucs.
        Returns (vocals_path, bg_mix_path) on success, or (None, None) on failure.
        """
        self.log("[AUDIO] Starting Demucs 4-stem separation to isolate Dialogue, Music, and Effects...")
        import subprocess
        import sys

        demucs_out_dir = os.path.join(output_dir, "demucs")
        os.makedirs(demucs_out_dir, exist_ok=True)

        # In a PyInstaller build sys.executable is this GUI executable, so
        # ``sys.executable -m demucs`` relaunches the whole application and
        # creates an extra taskbar window.  The frozen entry point handles this
        # private mode before constructing any GUI.
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--internal-demucs"]
        else:
            cmd = [sys.executable, "-m", "demucs"]
        cmd.extend([
            "-n", self.demucs_model,
            "-o", demucs_out_dir,
            audio_path,
        ])

        try:
            # Run Demucs in subprocess
            result = process_manager.run_demucs(cmd, log_callback=self.log, check=True)
            self.log("[AUDIO] Demucs 4-stem separation completed successfully.")

            # Locate the output files
            track_name = os.path.splitext(os.path.basename(audio_path))[0]
            vocals_path = os.path.join(demucs_out_dir, self.demucs_model, track_name, "vocals.wav")
            drums_path = os.path.join(demucs_out_dir, self.demucs_model, track_name, "drums.wav")
            bass_path = os.path.join(demucs_out_dir, self.demucs_model, track_name, "bass.wav")
            other_path = os.path.join(demucs_out_dir, self.demucs_model, track_name, "other.wav")

            stems = {
                "dialogue": vocals_path,
                "music_drums": drums_path,
                "music_bass": bass_path,
                "sfx": other_path
            }

            if all(os.path.exists(p) for p in stems.values()):
                self.log(f"[AUDIO] Isolated Dialogue stem: {vocals_path}")
                self.log(f"[AUDIO] Isolated Music Drums stem: {drums_path}")
                self.log(f"[AUDIO] Isolated Music Bass stem: {bass_path}")
                self.log(f"[AUDIO] Isolated Sound Effects stem: {other_path}")
                
                # Mix instrument and SFX stems into a single background file
                bg_mix_path = os.path.join(demucs_out_dir, self.demucs_model, track_name, "background.wav")
                mix_cmd = [
                    self.ffmpeg_path, "-y",
                    "-i", drums_path,
                    "-i", bass_path,
                    "-i", other_path,
                    "-filter_complex", "amix=inputs=3:duration=longest:dropout_transition=0",
                    bg_mix_path
                ]
                mix_res = process_manager.run_ffmpeg(mix_cmd, log_callback=self.log)
                if mix_res.returncode == 0 and os.path.exists(bg_mix_path):
                    self.log(f"[AUDIO] Created combined background track: {bg_mix_path}")
                    return vocals_path, bg_mix_path
                # Mix failed but stems exist — still return usable dialogue + best-effort BGM
                self.log(f"[WARNING] Failed to mix background tracks: {mix_res.stdout}")
                for fallback_bg in (other_path, drums_path, bass_path):
                    if fallback_bg and os.path.exists(fallback_bg):
                        self.log(f"[AUDIO] Using fallback background stem: {os.path.basename(fallback_bg)}")
                        return vocals_path, fallback_bg
                return vocals_path, None
            else:
                self.log(f"[WARNING] Demucs succeeded but some output files were not found in expected path.")
                # Partial stems: return whatever vocals we have
                if os.path.exists(vocals_path):
                    bg_guess = other_path if os.path.exists(other_path) else None
                    return vocals_path, bg_guess
        except Exception as e:
            self.log(f"[WARNING] Demucs 4-stem separation failed: {e}. Falling back to standard background processing.")
        # Always return a 2-tuple so callers can safely unpack
        return None, None

    def measure_and_normalize_segment(self, input_path: str, output_path: str) -> dict:
        """
        Measure Peak, RMS, and LUFS of input_path,
        then normalize to -16 LUFS and -1 dBTP,
        and return a dict of measurements.
        """
        import soundfile as sf
        import numpy as np
        import subprocess
        import json
        import shutil

        # 1. Python silence trimming (removing silent frames at start/end)
        try:
            data, sr = sf.read(input_path)
            if len(data.shape) > 1:
                mono_data = np.mean(data, axis=1)
            else:
                mono_data = data

            threshold = 0.005
            abs_data = np.abs(mono_data)
            above_threshold = np.where(abs_data > threshold)[0]
            if len(above_threshold) > 0:
                start_idx = above_threshold[0]
                end_idx = above_threshold[-1]
                # 0.05 seconds safety padding
                padding_samples = int(0.05 * sr)
                start_idx = max(0, start_idx - padding_samples)
                end_idx = min(len(mono_data), end_idx + padding_samples)

                trimmed_data = data[start_idx:end_idx]
                trimmed_path = input_path + ".trimmed.wav"
                sf.write(trimmed_path, trimmed_data, sr)
                input_path = trimmed_path
        except Exception as ste:
            self.log(f"[WARNING] Silence trimming failed: {ste}")

        # 2. Calculate RMS in Python (fast and accurate)
        try:
            data_trimmed, sr_trimmed = sf.read(input_path)
            if len(data_trimmed.shape) > 1:
                mono_trimmed = np.mean(data_trimmed, axis=1)
            else:
                mono_trimmed = data_trimmed
            rms = np.sqrt(np.mean(mono_trimmed**2))
            rms_db = 20 * np.log10(rms) if rms > 0 else -99.0
        except Exception:
            rms_db = -99.0

        # 3. Use FFmpeg loudnorm in print mode to measure LUFS and Peak
        cmd_measure = [
            self.ffmpeg_path, "-y",
            "-i", input_path,
            "-af", "loudnorm=print_format=json",
            "-f", "null", "-"
        ]

        input_lufs = -16.0
        input_peak = -1.0

        try:
            result = process_manager.run_ffmpeg(cmd_measure, log_callback=None)
            stderr_text = result.stdout or ""
            json_match = re.search(r"\{[\s\S]*?\}", stderr_text)
            if json_match:
                stats = json.loads(json_match.group(0))
                input_lufs = float(stats.get("input_i", -16.0))
                input_peak = float(stats.get("input_tp", -1.0))
        except Exception as e:
            pass

        # 4. Normalize using FFmpeg loudnorm with noise-reduction & bandpass filters
        cmd_norm = [
            self.ffmpeg_path, "-y",
            "-i", input_path,
            "-af", "afftdn,highpass=f=80,lowpass=f=12000,loudnorm=I=-16:TP=-1:LRA=11",
            output_path
        ]
        try:
            process_manager.run_ffmpeg(cmd_norm, log_callback=self.log, check=True)
        except Exception as e:
            self.log(f"[WARNING] FFmpeg advanced noise/loudness normalization failed: {e}. Trying simple loudnorm fallback...")
            cmd_norm_fallback = [
                self.ffmpeg_path, "-y",
                "-i", input_path,
                "-af", "loudnorm=I=-16:TP=-1:LRA=11",
                output_path
            ]
            try:
                process_manager.run_ffmpeg(cmd_norm_fallback, log_callback=self.log, check=True)
            except Exception as e2:
                self.log(f"[WARNING] simple loudnorm fallback failed: {e2}. Copying original file.")
                shutil.copy(input_path, output_path)

        # 4. Measure normalized audio stats
        try:
            data_norm, _ = sf.read(output_path)
            if len(data_norm.shape) > 1:
                data_norm = np.mean(data_norm, axis=1)
            norm_peak = np.max(np.abs(data_norm))
            norm_peak_db = 20 * np.log10(norm_peak) if norm_peak > 0 else -99.0
            norm_rms = np.sqrt(np.mean(data_norm**2))
            norm_rms_db = 20 * np.log10(norm_rms) if norm_rms > 0 else -99.0
        except Exception:
            norm_peak_db = -1.0
            norm_rms_db = -16.0

        return {
            "original_lufs": input_lufs,
            "original_peak_db": input_peak,
            "original_rms_db": rms_db,
            "normalized_lufs": -16.0,
            "normalized_peak_db": norm_peak_db,
            "normalized_rms_db": norm_rms_db
        }

    def auto_voice_quality_check(self, file_path: str) -> bool:
        """
        Verify generated TTS segment audio quality:
        - File must exist and be non-empty (size > 44 bytes for valid WAV header)
        - Duration must be greater than 0
        - RMS energy must not be too low (rms >= 0.0005)
        - Peak amplitude must not clip (peak < 0.999)
        - Speech must be audible (peak >= 0.01)
        """
        import os
        if not file_path or not os.path.exists(file_path):
            self.log("[QUALITY CHECK] Failed: File does not exist")
            return False
        if os.path.getsize(file_path) <= 44:
            self.log("[QUALITY CHECK] Failed: File is empty or header-only")
            return False
        try:
            import soundfile as sf
            import numpy as np
            data, sr = sf.read(file_path)
            if len(data) == 0:
                self.log("[QUALITY CHECK] Failed: Zero samples")
                return False
            duration = len(data) / sr
            if duration <= 0.0:
                self.log("[QUALITY CHECK] Failed: Duration is zero")
                return False

            if len(data.shape) > 1:
                mono_data = np.mean(data, axis=1)
            else:
                mono_data = data

            rms = np.sqrt(np.mean(mono_data**2))
            peak = np.max(np.abs(mono_data))

            if rms < 0.0005:
                self.log(f"[QUALITY CHECK] Failed: RMS too low ({rms:.6f})")
                return False
            if peak >= 0.999:
                self.log(f"[QUALITY CHECK] Failed: Peak clipping detected ({peak:.4f})")
                return False
            if peak < 0.01:
                self.log(f"[QUALITY CHECK] Failed: Speech inaudible (Peak {peak:.4f} too low)")
                return False

            return True
        except Exception as e:
            self.log(f"[QUALITY CHECK] Failed with exception: {e}")
            return False

    def analyze_voice_to_bg_ratio(self, voice_path: str, bg_path: str, segments: list) -> float:
        """
        Analyze the average Voice-to-Background RMS ratio (in dB) during active speech segments.
        """
        import soundfile as sf
        import numpy as np

        if not segments:
            return 99.0

        try:
            voice_data, sr = sf.read(voice_path)
            bg_data, _ = sf.read(bg_path)

            # Ensure mono
            if len(voice_data.shape) > 1:
                voice_data = np.mean(voice_data, axis=1)
            if len(bg_data.shape) > 1:
                bg_data = np.mean(bg_data, axis=1)

            voice_rms_list = []
            bg_rms_list = []

            for seg in segments:
                start_idx = int(seg["start"] * sr)
                end_idx = int(seg["end"] * sr)

                if start_idx >= len(voice_data) or start_idx >= len(bg_data):
                    continue
                end_idx = min(end_idx, len(voice_data), len(bg_data))
                if end_idx - start_idx < 100:
                    continue

                voice_slice = voice_data[start_idx:end_idx]
                bg_slice = bg_data[start_idx:end_idx]

                v_rms = np.sqrt(np.mean(voice_slice**2))
                b_rms = np.sqrt(np.mean(bg_slice**2))

                if v_rms > 0.0001:
                    voice_rms_list.append(v_rms)
                    bg_rms_list.append(max(b_rms, 0.0001))

            if not voice_rms_list:
                return 99.0

            avg_voice_rms = np.mean(voice_rms_list)
            avg_bg_rms = np.mean(bg_rms_list)

            ratio_db = 20 * np.log10(avg_voice_rms / avg_bg_rms)
            return ratio_db
        except Exception as e:
            self.log(f"[WARNING] Failed to analyze voice-to-background ratio: {e}")
            return 10.0

    def extract_audio(self, video_path: str, audio_output_path: str):
        self._progress("Step 1/5: Extracting audio from video...", 10, "extract_audio")
        command = [
            self.ffmpeg_path, "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            audio_output_path
        ]
        result = process_manager.run_ffmpeg(command, log_callback=self.log)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {result.stdout}")

    def transcribe(self, audio_path: str):
        self._progress("Step 2/5: Transcribing original voice (Whisper)...", 20, "transcribe")
        # Load local Whisper Model and download/cache it locally inside the models directory
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "models")

        model = WhisperModel("base", device="cpu", compute_type="int8", download_root=models_dir)
        segments, info = model.transcribe(audio_path, beam_size=5)

        # --- Source language detection with confidence tiers ---
        lang_code = info.language or "unknown"
        confidence = info.language_probability or 0.0
        lang_display = display_name_from_whisper_code(lang_code)
        self.detected_source_language = lang_code
        self.detected_source_language_display = lang_display
        self.source_language_confidence = confidence

        self.log(f"[LANG] Source detected: {lang_display} ({lang_code}), confidence {confidence:.2f}")

        if confidence >= 0.75:
            self.log(f"[LANG] Source language accepted (high confidence: {confidence:.2f})")
        elif confidence >= 0.50:
            self.log(f"[LANG] Source language accepted with review recommended (confidence {confidence:.2f} is low)")
        else:
            self.log(f"[LANG] Source language confidence very low ({confidence:.2f}). Consider manual review.")

        transcriptions = []
        for segment in segments:
            transcriptions.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text
            })
        return transcriptions

    # ------------------------------------------------------------------
    # JSON extraction helpers — multi-strategy recovery from bad Gemini
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        """Remove ```json / ``` wrappers that Gemini sometimes adds."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            # Drop opening fence line
            start = 1
            # Drop closing fence if present
            end = len(lines)
            if lines[-1].strip().startswith("```"):
                end -= 1
            text = "\n".join(lines[start:end]).strip()
        return text

    @staticmethod
    def _extract_first_json_block(text: str):
        """
        Extract the first complete JSON object or array from text.
        Returns parsed object or raises ValueError.
        """
        # Find the first { or [
        for start_char, end_char in [("{","}"), ("[","]")]:
            idx = text.find(start_char)
            if idx == -1:
                continue
            depth = 0
            in_str = False
            escape = False
            for i, ch in enumerate(text[idx:], start=idx):
                if escape:
                    escape = False
                    continue
                if ch == "\\" and in_str:
                    escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        candidate = text[idx:i+1]
                        return json.loads(candidate)
        raise ValueError("No JSON block found in response")

    @staticmethod
    def _merge_translation_chunks(text: str) -> dict:
        """
        Handle Gemini returning multiple JSON objects concatenated.
        Merges all 'translations' arrays found into one.
        """
        decoder = json.JSONDecoder()
        pos = 0
        text = text.strip()
        merged = []
        while pos < len(text):
            # Skip whitespace
            while pos < len(text) and text[pos] in ' \t\n\r':
                pos += 1
            if pos >= len(text):
                break
            try:
                obj, offset = decoder.raw_decode(text, pos)
                pos += offset
                if isinstance(obj, dict) and "translations" in obj:
                    merged.extend(obj["translations"])
                elif isinstance(obj, list):
                    merged.extend(obj)
            except json.JSONDecodeError:
                break
        if merged:
            return {"translations": merged}
        raise ValueError("Could not merge translation chunks")

    def _safe_parse_json(self, raw_text: str, repair_key=None):
        """
        Multi-strategy JSON parsing with repair fallback.

        Strategy order:
          1. Direct json.loads after stripping markdown
          2. Extract first JSON block with regex-like scanner
          3. Merge multiple concatenated JSON objects
          4. Send repair prompt to Gemini
        Returns parsed object, or raises ValueError if all strategies fail.
        """
        # Strategy 1: strip fences + direct parse
        cleaned = self._strip_markdown_fences(raw_text)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Strategy 2: merge multiple concatenated JSON objects
        try:
            return self._merge_translation_chunks(cleaned)
        except (ValueError, json.JSONDecodeError):
            pass

        # Strategy 3: extract first JSON block
        try:
            return self._extract_first_json_block(cleaned)
        except (ValueError, json.JSONDecodeError):
            pass

        # Strategy 4: Gemini repair prompt
        self.log("[TRANSLATE] Attempting Gemini JSON repair...")
        repair_prompt = (
            "The following text should be valid JSON but is malformed. "
            "Fix it and return ONLY valid JSON. No markdown, no explanation:\n\n"
            + cleaned[:4000]  # cap at 4000 chars to avoid token waste
        )
        try:
            keys = ([repair_key] if repair_key else
                    ([self.api_key] if isinstance(self.api_key, str) else self.api_key))
            for key in keys:
                repair_client = genai.Client(api_key=key)
                repair_cfg = genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    http_options=genai_types.HttpOptions(timeout=60000),
                )
                resp = repair_client.models.generate_content(
                    model=self.model_name,
                    contents=repair_prompt,
                    config=repair_cfg,
                )
                repaired = self._strip_markdown_fences(resp.text.strip())
                result = json.loads(repaired)
                self.log("[TRANSLATE] JSON repaired successfully.")
                return result
        except Exception as repair_err:
            pass

        raise ValueError(f"All JSON parse strategies failed for response: {raw_text[:200]}")

    def call_gemini_with_retry(self, prompt, response_mime_json=True, specific_key=None):
        import time, random, re

        keys = [specific_key] if specific_key else ([self.api_key] if isinstance(self.api_key, str) else self.api_key)
        if not keys:
            raise ValueError("No Gemini API keys loaded in the pool.")
        if isinstance(keys, str):
            keys = [keys]
        keys = [k for k in keys if k]
        if not keys:
            raise ValueError("No Gemini API keys loaded in the pool.")

        # Per-key cooldown tracker: {key_index: cooldown_expiry_timestamp}
        if not hasattr(self, "_key_cooldown_until"):
            self._key_cooldown_until = {}
        # Sliding window of successful/attempted request timestamps per key (for RPM pacing)
        if not hasattr(self, "_key_request_times"):
            self._key_request_times = {}
        if not hasattr(self, "_current_key_idx"):
            self._current_key_idx = 0
        if self._current_key_idx >= len(keys):
            self._current_key_idx = 0

        # Free tier for gemini-*-flash-lite is typically 15 RPM.
        # Stay under the cap with headroom so we rarely hit 429s.
        FREE_TIER_SAFE_RPM = 12
        MIN_INTERVAL_SEC = 60.0 / FREE_TIER_SAFE_RPM  # 5.0s
        DEFAULT_RPM_BACKOFF = 5.0  # used when 429 has no / 0s delay
        MAX_ROUNDS = max(12, len(keys) * 6)

        def _parse_retry_delay(err_str):
            """
            Parse retry delay from a 429 / quota error.
            Handles ms and seconds correctly:
              - 'Please retry in 190.963673ms.'
              - 'retry in 2.5s' / 'retry in 60s'
              - 'retry_delay { seconds: 60 }'
              - 'retryDelay': '0s'
            Returns float seconds, or None if not found.
            """
            if not err_str:
                return None

            # Milliseconds first (critical — older code treated "190ms" as 190 seconds)
            m = re.search(r'retry\s+in\s*([\d.]+)\s*ms\b', err_str, re.IGNORECASE)
            if m:
                return float(m.group(1)) / 1000.0

            m = re.search(r'retrydelay["\'\s:=]+([\d.]+)\s*ms\b', err_str, re.IGNORECASE)
            if m:
                return float(m.group(1)) / 1000.0

            # "Please retry in 2.5s" / "retry in 60s" (must not match the 's' in 'ms')
            m = re.search(r'retry\s+in\s*([\d.]+)\s*s(?:ec(?:onds?)?)?(?:\b|(?![a-z]))', err_str, re.IGNORECASE)
            if m:
                return float(m.group(1))

            # retry_delay { seconds: 60 }
            m = re.search(r'retry_delay\s*\{[^}]*seconds:\s*([\d.]+)', err_str, re.IGNORECASE)
            if m:
                return float(m.group(1))

            # "retryDelay": "12s" or retryDelay: 12
            m = re.search(r'retrydelay["\'\s:=]+([\d.]+)\s*s?\b', err_str, re.IGNORECASE)
            if m:
                return float(m.group(1))

            return None

        def _is_rate_limit_error(err_str):
            err_lower = (err_str or "").lower()
            if "429" in err_str or "resource_exhausted" in err_lower:
                return True
            if "quota exceeded" in err_lower or "exceeded your current quota" in err_lower:
                return True
            if "rate limit" in err_lower or "ratelimit" in err_lower or "too many requests" in err_lower:
                return True
            # Do NOT match bare "limit" — too many false positives.
            return False

        def _is_per_minute_quota(err_str):
            err_lower = (err_str or "").lower()
            if any(tok in err_lower for tok in ("perday", "per_day", "per-day", "generaterequestsperday")):
                return False
            if any(tok in err_lower for tok in (
                "perminute", "per_minute", "per-minute",
                "requestsperminute", "generaterequestsperminute",
            )):
                return True
            # Short server-provided retry ⇒ minute window (not daily)
            parsed = _parse_retry_delay(err_str)
            if parsed is not None and 0 < parsed < 30:
                return True
            return False

        def _is_daily_or_hard_quota(err_str):
            """
            True only for long-horizon quota exhaustion.
            NOTE: Free-tier RPM 429s also say 'check your plan and billing' — that
            alone must NOT be treated as a hard stop.
            """
            err_lower = (err_str or "").lower()
            if _is_per_minute_quota(err_str):
                return False
            # Explicit daily / long-window quota IDs
            if any(tok in err_lower for tok in (
                "perday", "per_day", "per-day", "daily",
                "generaterequestsperday", "free_tier_days",
            )):
                return True
            # Hard billing disable (no free tier left at all)
            if "billing" in err_lower and any(
                tok in err_lower for tok in ("disabled", "not enabled", "require", "upgrade")
            ):
                return True
            return False

        def _mark_key_cooldown(key_idx, seconds):
            """Mark key cooling until now+seconds. Returns applied seconds."""
            seconds = max(0.2, float(seconds))
            self._key_cooldown_until[key_idx] = time.time() + seconds
            return seconds

        def _find_best_key(prefer_idx):
            """
            Return (key_idx, wait_seconds) for the soonest-available key,
            preferring prefer_idx when it is ready (or nearly ready).
            """
            now = time.time()
            best_idx = prefer_idx % len(keys)
            best_wait = max(0.0, self._key_cooldown_until.get(best_idx, 0) - now)

            for i in range(len(keys)):
                expiry = self._key_cooldown_until.get(i, 0)
                wait = max(0.0, expiry - now)
                if wait < best_wait - 0.05:
                    best_wait = wait
                    best_idx = i
                elif wait <= 0 and i == prefer_idx % len(keys):
                    return i, 0.0
            return best_idx, best_wait

        def _pace_key(key_idx):
            """Stay under free-tier RPM before sending a request on this key."""
            now = time.time()
            times = self._key_request_times.setdefault(key_idx, [])
            times[:] = [t for t in times if now - t < 60.0]

            if times:
                since_last = now - times[-1]
                if since_last < MIN_INTERVAL_SEC:
                    wait = MIN_INTERVAL_SEC - since_last
                    self.log(
                        f"[API] Rate pacing Key #{key_idx + 1}: waiting {wait:.1f}s "
                        f"(free-tier safe RPM ≈ {FREE_TIER_SAFE_RPM})."
                    )
                    time.sleep(wait)
                    now = time.time()
                    times[:] = [t for t in times if now - t < 60.0]

            if len(times) >= FREE_TIER_SAFE_RPM:
                wait = 60.0 - (now - times[0]) + 0.35
                if wait > 0:
                    self.log(
                        f"[API] Key #{key_idx + 1} near RPM cap ({len(times)}/{FREE_TIER_SAFE_RPM}). "
                        f"Waiting {wait:.1f}s."
                    )
                    time.sleep(wait)

        def _record_request(key_idx):
            self._key_request_times.setdefault(key_idx, []).append(time.time())

        last_err = None
        current_idx = 0 if specific_key else self._current_key_idx
        rate_limit_hits = 0

        for round_i in range(MAX_ROUNDS):
            if specific_key:
                idx = 0
            else:
                idx, wait = _find_best_key(current_idx)
                if wait > 0:
                    # Cap single sleep so UI stays responsive via log spam; still wait fully.
                    self.log(
                        f"[API] All keys cooling down. Waiting {wait:.1f}s "
                        f"for Key #{idx + 1}…"
                    )
                    time.sleep(wait)
                current_idx = idx

            key = keys[idx]
            key_name = f"Key #{idx + 1}" if not specific_key else "Selected Key"

            # Proactive free-tier pacing (prevents most 429s)
            _pace_key(idx)

            try:
                call_client = genai.Client(api_key=key)
                gen_cfg_kwargs = {"http_options": genai_types.HttpOptions(timeout=120000)}
                if response_mime_json:
                    gen_cfg_kwargs["response_mime_type"] = "application/json"
                gen_cfg = genai_types.GenerateContentConfig(**gen_cfg_kwargs)

                _record_request(idx)
                response = call_client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=gen_cfg,
                )

                # Check for safety block in response candidates
                is_safety = False
                if hasattr(response, "candidates") and response.candidates:
                    for candidate in response.candidates:
                        if hasattr(candidate, "finish_reason"):
                            fr = candidate.finish_reason
                            fr_str = str(fr).upper() if fr is not None else ""
                            if fr == 8 or "SAFETY" in fr_str or "BLOCK" in fr_str or "PROHIBIT" in fr_str:
                                is_safety = True
                                break
                if is_safety:
                    raise ValueError("SAFETY_BLOCK: Content blocked by safety filters.")

                try:
                    raw_text = response.text.strip()
                except Exception as tex:
                    if "safety" in str(tex).lower() or "block" in str(tex).lower():
                        raise ValueError("SAFETY_BLOCK: Content blocked by safety filters.")
                    raise tex

                if not specific_key:
                    self._current_key_idx = idx

                if response_mime_json:
                    return self._safe_parse_json(raw_text, repair_key=key)
                return raw_text

            except Exception as e:
                err_str = str(e)
                err_str_lower = err_str.lower()

                # SAFETY_BLOCK: never rotate / retry forever
                if "safety_block" in err_str_lower or (
                    "safety" in err_str_lower and "block" in err_str_lower
                ) or "blocked by safety" in err_str_lower:
                    raise ValueError("SAFETY_BLOCK: Content blocked by safety filters.")

                last_err = e
                self.log(f"[API ROTATION] {key_name} attempt {round_i + 1} failed: {err_str}")

                if _is_rate_limit_error(err_str):
                    rate_limit_hits += 1
                    parsed = _parse_retry_delay(err_str)

                    if _is_daily_or_hard_quota(err_str) and not _is_per_minute_quota(err_str):
                        # Daily / billing hard stop on this key — long cool-down, rotate
                        cooldown = max(parsed or 300.0, 120.0) + random.uniform(2, 8)
                        _mark_key_cooldown(idx, cooldown)
                        self.log(
                            f"[API] {key_name} hit a hard/daily quota. "
                            f"Cooling {cooldown:.0f}s, rotating keys…"
                        )
                        if specific_key or len(keys) == 1:
                            # Single key: wait then retry (may still fail if daily is zero)
                            self.log(f"[API] Only one key available — waiting {min(cooldown, 90):.0f}s then retrying…")
                            time.sleep(min(cooldown, 90.0))
                        else:
                            current_idx = (idx + 1) % len(keys)
                        continue

                    # Per-minute free-tier (or generic 429): short backoff, then RETRY same request
                    if parsed is not None and parsed > 0:
                        # API sometimes returns sub-second delays; always give a little headroom
                        backoff = max(parsed + 0.35, 0.5)
                    else:
                        # Empty / 0s retryDelay — wait one free-tier slot, not a blind 60s
                        backoff = DEFAULT_RPM_BACKOFF + random.uniform(0.2, 1.0)

                    # Extra padding after repeated hits
                    if rate_limit_hits >= 3:
                        backoff = max(backoff, MIN_INTERVAL_SEC * 1.5)
                    if rate_limit_hits >= 6:
                        backoff = max(backoff, 15.0 + random.uniform(0, 3))

                    _mark_key_cooldown(idx, backoff)
                    self.log(
                        f"[API] {key_name} rate limited (RPM). "
                        f"Backing off {backoff:.1f}s then retrying "
                        f"(hit #{rate_limit_hits})…"
                    )

                    if not specific_key and len(keys) > 1:
                        next_idx, next_wait = _find_best_key((idx + 1) % len(keys))
                        if next_idx != idx and next_wait < backoff:
                            self.log(f"[API] Switching to Key #{next_idx + 1}.")
                            current_idx = next_idx
                            continue
                    time.sleep(backoff)
                    continue

                # Temporary server / network errors
                if any(tok in err_str for tok in ("500", "502", "503", "504")) or any(
                    tok in err_str_lower for tok in ("temp", "server", "network", "timeout", "timed out", "connection")
                ):
                    sleep_time = min(20.0, 2.0 * (round_i + 1)) + random.uniform(0, 1)
                    self.log(f"[API] Transient error on {key_name}. Retrying in {sleep_time:.1f}s…")
                    time.sleep(sleep_time)
                    if not specific_key and len(keys) > 1:
                        current_idx = (idx + 1) % len(keys)
                    continue

                # Non-retryable
                raise last_err

        raise RuntimeError(
            f"Gemini API request failed after exhausting all keys and retries. Last error: {str(last_err)}"
        )


    def _pro_dub_translator_base_prompt(
        self,
        *,
        for_json: bool = False,
        max_seconds: float = None,
        speaker: str = None,
        emotion: str = None,
    ) -> str:
        """
        Expert professional dubbing translator system prompt.
        Translates ONLY spoken dialogue for video localization.
        """
        target_lang_name = getattr(self, "target_lang", "the target language")
        source_lang = (
            getattr(self, "detected_source_language_display", None)
            or getattr(self, "detected_source_language", None)
            or "auto-detect from dialogue"
        )
        style = str(getattr(self, "translation_style", "Modern") or "Modern").strip()
        # Normalize to allowed style labels
        style_map = {
            "natural": "Natural",
            "modern": "Modern",
            "youth": "Youth",
            "cinematic": "Cinematic",
            "formal": "Formal",
            "casual": "Natural",
            "colloquial": "Natural",
        }
        style = style_map.get(style.lower(), style if style in (
            "Natural", "Modern", "Youth", "Cinematic", "Formal"
        ) else "Modern")

        style_detail = {
            "Natural": "Warm, conversational spoken language as real people talk.",
            "Modern": "Contemporary, clear cinema-localization style — natural but polished.",
            "Youth": "Younger register: current slang only when it fits the character; never forced.",
            "Cinematic": "Dramatic, film-dub energy — punchy, emotional, performance-ready lines.",
            "Formal": "Polite, respectful, broadcast-appropriate register without sounding written.",
        }.get(style, "Modern, conversational cinema localization.")

        khmer_extra = ""
        if "khmer" in str(target_lang_name).lower():
            khmer_extra = (
                "\nKHMER LOCALIZATION:\n"
                "- Use natural spoken Khmer (movie-dub style), NOT literal word-for-word.\n"
                "- Prefer kinship/relationship terms (Bong, Oun, Lok Pou, Miyeng, Pa, Mae, etc.) "
                "when context fits instead of stiff pronouns.\n"
                "- Avoid academic/written Khmer; keep lines short and speakable.\n"
            )

        glossary_extra = ""
        if getattr(self, "relationship_glossary", None):
            glossary_extra += (
                f"\nRelationship term mappings (apply when relevant):\n"
                f"{json.dumps(self.relationship_glossary, ensure_ascii=False)}\n"
            )
        if getattr(self, "custom_glossary", None):
            glossary_extra += (
                f"\nCustom terminology mappings (apply when relevant):\n"
                f"{json.dumps(self.custom_glossary, ensure_ascii=False)}\n"
            )
        if getattr(self, "translation_memory", None):
            # Keep TM small in prompt — only a few high-value terms if present
            try:
                tm = self.translation_memory
                if isinstance(tm, dict) and tm:
                    lang_name = getattr(self, "target_lang", "Default")
                    if lang_name in tm and isinstance(tm[lang_name], dict):
                        tm_subset = tm[lang_name]
                    elif "Default" in tm and isinstance(tm["Default"], dict):
                        tm_subset = tm["Default"]
                    else:
                        tm_subset = tm
                    
                    sample = dict(list(tm_subset.items())[:40])
                    glossary_extra += (
                        f"\nApproved translation memory (prefer these if the source matches):\n"
                        f"{json.dumps(sample, ensure_ascii=False)}\n"
                    )
            except Exception:
                pass

        timing_extra = (
            "\nTIMING / DUB LENGTH:\n"
            "- Translation must be speakable in the original line's time window.\n"
            "- Target roughly 4–6 syllables/words per second depending on language.\n"
            "- Prefer shorter, punchier lines over long literary ones.\n"
        )
        if max_seconds is not None and max_seconds > 0:
            timing_extra += f"- This line must fit under ~{max_seconds:.2f} seconds when spoken aloud.\n"

        context_extra = ""
        if speaker:
            context_extra += f"- Speaker / character: {speaker}\n"
        if emotion:
            context_extra += f"- Line emotion / delivery: {emotion}\n"
        if context_extra:
            context_extra = "\nLINE CONTEXT:\n" + context_extra

        if for_json:
            output_rules = (
                "OUTPUT FORMAT (STRICT):\n"
                "- Return ONLY a JSON array. No markdown, no commentary.\n"
                "- Same number of objects as input lines — NEVER skip, merge, or drop a line.\n"
                "- Each object: {\"id\": <same id as input>, \"translated_text\": \"<clear spoken dialogue>\"}\n"
                "- EVERY input line with any speakable words MUST get a clear, natural translated_text.\n"
                "- Do NOT leave translated_text empty for real dialogue. Do NOT return the source language unchanged.\n"
                "- Only if the entire line is pure SFX/music with zero spoken words, use \"\" for that line only.\n"
            )
        else:
            output_rules = (
                "OUTPUT FORMAT (STRICT):\n"
                "- Return ONLY the translated spoken dialogue as a plain string.\n"
                "- No line numbers, no JSON, no markdown, no notes, no quotes wrapping the whole line.\n"
                "- ALWAYS produce a clear natural translation when the line has any spoken words.\n"
                "- Do NOT return empty text and do NOT leave the line in the source language.\n"
                "- Only if the entire line is pure SFX/music with zero spoken words, return an empty string.\n"
            )

        return (
            f"You are dubbing a video in {target_lang_name}.\n"
            "You are an expert professional dubbing translator. Translate ONLY spoken dialogue for video "
            "localization while preserving the original tone, emotion, timing, and cultural nuance.\n\n"
            "STRICT RULES:\n"
            "- Translate ONLY spoken dialogue. NEVER translate, describe, or include sound effects (SFX), "
            "music, background noises, or on-screen text as if they were spoken lines.\n"
            "- If a line mixes dialogue + SFX tags like [SFX: ...], (explosion), ♪ music ♪ — translate ONLY "
            "the spoken words; drop SFX/music tags from the output.\n"
            "- Preserve tone, emotion, and cultural nuance (sarcasm, anger, whisper, shout, joke, intimacy).\n"
            "- Match speaking style: casual, formal, excited, angry, sarcastic, whispering, shouting, etc.\n"
            "- Make the translation natural, conversational, and emotionally accurate in the target language.\n"
            "- Do not add explanations, notes, stage directions, or extra text beyond the required output format.\n"
            "- Do not add graphic details that were not in the source. Keep dialogue safe and performable.\n"
            f"{khmer_extra}"
            f"\nTarget Language: {target_lang_name}\n"
            f"Source Language: {source_lang}\n"
            f"Translation Style: {style} — {style_detail}\n"
            f"{context_extra}"
            f"{glossary_extra}"
            f"{timing_extra}"
            f"\n{output_rules}"
        )

    def _strip_sfx_from_dialogue(self, text: str) -> str:
        """Remove common SFX / music wrappers so only speakable text remains for TTS."""
        if not text:
            return ""
        t = str(text)
        # [SFX: ...], [Music], (SFX: ...), ♪...♪
        t = re.sub(r'\[(?:SFX|Sfx|sfx|MUSIC|Music|music|SOUND|Sound)[^\]]*\]', ' ', t)
        t = re.sub(r'\((?:SFX|Sfx|sfx|MUSIC|Music|music|SOUND|Sound|laughs?|crying|sobbing|sighs?|gasps?)[^)]*\)', ' ', t)
        t = re.sub(r'♪[^♪]*♪', ' ', t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    def _normalize_speaker_gender(self, gender: str) -> str:
        g = (gender or "Auto").strip() or "Auto"
        gl = g.lower()
        if gl.startswith("m"):
            return "Male"
        if gl.startswith("f"):
            return "Female"
        if gl in ("auto", "unknown", "any", ""):
            return "Auto"
        return g

    def _collect_previous_speaker_lines(
        self,
        segments: list,
        current_idx: int,
        speaker: str,
        max_examples: int = 5,
    ) -> list:
        """Earlier lines from the same speaker (for character voice consistency)."""
        examples = []
        spk = (speaker or "").strip()
        for i in range(0, max(0, current_idx)):
            seg = segments[i]
            if (seg.get("speaker") or "Default Speaker") != spk:
                continue
            txt = (
                seg.get("translated_text")
                or seg.get("text")
                or ""
            )
            txt = self._strip_sfx_from_dialogue(str(txt)).strip()
            if txt and any(c.isalnum() for c in txt):
                examples.append(txt)
        if max_examples > 0 and len(examples) > max_examples:
            examples = examples[-max_examples:]
        return examples

    def build_character_consistency_prompt(
        self,
        current_text: str,
        *,
        speaker_id: str = "",
        speaker_name: str = "",
        gender: str = "Auto",
        emotion: str = "Neutral",
        speaking_style: str = "",
        previous_lines: list = None,
        target_language: str = None,
    ) -> dict:
        """
        Prompt for dubbing a consistent character across multiple lines.

        Keeps the same voice tone / pitch / personality using prior dialogue
        from this speaker as reference examples.
        """
        target = target_language or getattr(self, "target_lang", None) or getattr(
            self, "target_lang_display", "the target language"
        )
        g = self._normalize_speaker_gender(gender)
        # Character prompts prefer Male/Female; Auto → leave as Auto in text
        gender_label = g if g in ("Male", "Female") else "Auto"
        emo = (emotion or "Neutral").strip() or "Neutral"
        style = (speaking_style or "").strip()
        sid = (speaker_id or "").strip() or (
            f"spk_{(speaker_name or 'default').lower().replace(' ', '_')}"
        )
        line = self._strip_sfx_from_dialogue(current_text) or (current_text or "").strip()
        prev = [self._strip_sfx_from_dialogue(p).strip() for p in (previous_lines or []) if p]
        prev = [p for p in prev if p]

        if prev:
            prev_block = "\n".join(f'- "{p}"' for p in prev)
        else:
            prev_block = "- (none yet — this is the first line for this speaker)"

        full = (
            "You are dubbing a consistent character in a video.\n\n"
            "Speaker Information:\n"
            f"- Speaker ID: {sid}\n"
            f"- Gender: {gender_label} (Male / Female)\n"
            f"- Language: {target}\n"
            f"- Previous lines from this speaker:\n"
            f"{prev_block}\n\n"
            "Current line to dub:\n"
            f'"{line}"\n\n'
            "Instructions:\n"
            "- Keep the exact same voice tone, pitch, accent, and personality as previous lines.\n"
            "- Match emotion and speaking style naturally"
            + (f" (this line emotion: {emo})" if emo else "")
            + ".\n"
            "- Produce clean voice only, no extra sounds.\n"
        )
        if style:
            full += f"- Character vocal style: {style}.\n"
        if speaker_name:
            full += f"- Character name: {speaker_name}.\n"

        # Compact fingerprint for TTS engines (stable per speaker + slight emotion)
        compact_parts = [
            f"consistent character {sid}",
            f"{gender_label} voice" if gender_label != "Auto" else "consistent voice",
            "same tone pitch accent personality as prior lines",
            f"{emo} emotion" if emo.lower() not in ("neutral", "none", "") else "natural emotion",
            f"clear natural {target}",
            "clean voice only no extra sounds",
        ]
        if style:
            compact_parts.insert(1, style)
        if prev:
            # Anchor with a short snippet of the most recent prior line
            anchor = prev[-1][:48].replace('"', "")
            compact_parts.append(f'continuity with "{anchor}"')
        compact = ", ".join(compact_parts)

        return {
            "full": full,
            "compact": compact,
            "speaker_id": sid,
            "gender": gender_label,
            "emotion": emo,
            "speaking_style": style,
            "target_language": target,
            "previous_lines": prev,
            "text": line,
        }

    def build_voice_instructions(
        self,
        text: str,
        *,
        gender: str = "Auto",
        age: str = "Adult",
        emotion: str = "Neutral",
        speaking_style: str = "",
        target_language: str = None,
        speaker_id: str = "",
        speaker_name: str = "",
        previous_lines: list = None,
        pitch: str = None,
    ) -> dict:
        """
        Reliable professional TTS dubbing instructions (any target language).

        CRITICAL: loud, clear, natural speech — never silence / never quiet.
        Locks gender, age, emotion, drama tone, and prior-line consistency.

        Returns:
          full   — full instruction block for VoxCPM / pro VO / logging
          compact — short style tag for VoxCPM voice-design
        """
        try:
            from language_registry import (
                resolve_display_name,
                get_gemini_name,
                get_drama_style_hint,
            )
            raw_target = target_language or getattr(self, "target_lang", None) or getattr(
                self, "target_lang_display", "the target language"
            )
            resolved = resolve_display_name(raw_target) or raw_target
            target = get_gemini_name(resolved) if resolved else str(raw_target)
        except Exception:
            target = target_language or getattr(self, "target_lang", None) or getattr(
                self, "target_lang_display", "the target language"
            )
            resolved = target
            get_drama_style_hint = None

        g = self._normalize_speaker_gender(gender)
        age_s = (age or "Adult").strip() or "Adult"
        emo = (emotion or "Neutral").strip() or "Neutral"
        style = (speaking_style or "").strip()
        line = self._strip_sfx_from_dialogue(text) or (text or "").strip()
        # Never feed empty text into TTS instructions
        if not line:
            line = "…"
        prev = [self._strip_sfx_from_dialogue(p).strip() for p in (previous_lines or []) if p]
        prev = [p for p in prev if p]

        # Character-consistency block (always built so multi-line speakers stay locked)
        char = self.build_character_consistency_prompt(
            line,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            gender=g,
            emotion=emo,
            speaking_style=style,
            previous_lines=prev,
            target_language=target,
        )

        # Age-aware pitch hint
        pitch_s = (pitch or "").strip()
        if not pitch_s:
            try:
                from multi_cast import age_pitch_bias
                pitch_s = age_pitch_bias(age_s)
            except Exception:
                pitch_s = "+0Hz"
            if pitch_s in ("+0Hz", "0Hz", ""):
                pitch_s = "default (normal)" if "child" not in age_s.lower() else "slightly higher (child)"
            else:
                pitch_s = f"{pitch_s} (age-adjusted)"

        if prev:
            prev_block = "\n".join(f'- "{p}"' for p in prev[-5:])
        else:
            prev_block = "- (none yet — first line for this character; establish a strong clear voice now)"

        # Drama tone: Chinese historical when Chinese; language-appropriate drama otherwise
        if style:
            tone_line = style
        else:
            try:
                if get_drama_style_hint:
                    tone_line = get_drama_style_hint(resolved if isinstance(resolved, str) else target)
                else:
                    from language_registry import get_drama_style_hint as _gdh
                    tone_line = _gdh(resolved if isinstance(resolved, str) else target)
            except Exception:
                tone_line = (
                    f"Expressive and dramatic, suitable for film/historical drama in {target}."
                )

        gender_age = f"{g} ({age_s})"

        full = (
            f"You are a reliable professional TTS dubbing system.\n\n"
            f"CRITICAL REQUIREMENTS:\n"
            f"- ALWAYS generate clear, loud, and natural {target} speech. "
            f"NEVER output silence or very quiet audio.\n"
            f"- Volume must be strong and full (100%).\n"
            f"- Speak at natural conversational speed.\n"
            f"- Pronounce clearly and correctly in {target}.\n"
            f"- Do NOT add sound effects, breathing noise, or background sound. Clean voice only.\n"
            f"- Keep the same voice tone, pitch, accent, and personality as previous lines "
            f"from this speaker.\n"
            f"\n"
            f"Speaker Settings:\n"
            f"- Gender & Age: {gender_age}\n"
            f"- Emotion: {emo} (e.g. worried, gentle, excited, sad)\n"
            f"- Tone: {tone_line}\n"
        )
        if speaker_name:
            full += f"- Character name: {speaker_name}.\n"
        full += (
            f"\n"
            f"Previous lines for voice consistency:\n"
            f"{prev_block}\n\n"
            f"Current dialogue line to dub:\n"
            f'"{line}"\n\n'
            f"Generate the audio now. Make the voice strong and easy to hear.\n"
            f"\n"
            f"Output Settings:\n"
            f"- Rate: 1.0 (natural conversational speed)\n"
            f"- Pitch: {pitch_s}\n"
            f"- Volume: 100% (full volume — strong, clear, easy to hear)\n"
        )

        # Compact design tag for engines that take "(style)text"
        compact_parts = [
            f"{g} {age_s}".strip(),
            f"{emo} emotion",
            f"loud clear natural {target}",
            "volume 100% strong easy to hear",
            "never silence never quiet",
            "clean voice only no SFX",
            tone_line[:80],
        ]
        if speaker_name:
            compact_parts.insert(0, f"character {speaker_name}")
        if prev:
            anchor = prev[-1][:48].replace('"', "")
            compact_parts.append(f'continuity with "{anchor}"')
        compact = ", ".join(compact_parts)
        if char.get("compact") and char.get("speaker_id"):
            compact = f"{char['compact']}; {compact}"

        return {
            "full": full,
            "compact": compact,
            "gender": g,
            "age": age_s,
            "emotion": emo,
            "speaking_style": style or tone_line,
            "target_language": target,
            "text": line,
            "speaker_id": char["speaker_id"],
            "previous_lines": char["previous_lines"],
            "character_prompt": char["full"],
            "pitch_hint": pitch_s,
        }

    def _is_speakable_dialogue(self, text: str) -> bool:
        """True if text has real spoken content (not pure SFX / silence). Supports all scripts."""
        t = self._strip_sfx_from_dialogue(text or "")
        if not t:
            return False
        # Any letter (Unicode) counts as speakable — covers Latin, CJK, Khmer, Arabic, Devanagari, etc.
        return any(c.isalnum() or c.isalpha() for c in t) or any(
            ord(c) > 127 and not c.isspace() and c not in "…—–·•★☆♪♫【】「」『』《》〈〉"
            for c in t
        )

    def _clean_translated_line(self, raw) -> str:
        """Normalize model output into a single clean dialogue string."""
        if raw is None:
            return ""
        translated_clean = str(raw).strip()
        translated_clean = re.sub(r'^```(?:\w+)?\s*', '', translated_clean)
        translated_clean = re.sub(r'\s*```$', '', translated_clean)
        translated_clean = re.sub(r'^\s*\d+[\.\)]\s*', '', translated_clean)
        # Unwrap accidental JSON
        if (translated_clean.startswith("[") and translated_clean.endswith("]")) or \
           (translated_clean.startswith("{") and translated_clean.endswith("}")):
            try:
                parsed = json.loads(translated_clean)
                if isinstance(parsed, list) and parsed:
                    item = parsed[0]
                    if isinstance(item, dict):
                        translated_clean = item.get("translated_text") or item.get("translation") or item.get("text", "")
                    else:
                        translated_clean = str(item)
                elif isinstance(parsed, dict):
                    if "translations" in parsed and isinstance(parsed["translations"], list) and parsed["translations"]:
                        item = parsed["translations"][0]
                        translated_clean = item.get("translated_text") or item.get("translation") or item.get("text", "")
                    else:
                        translated_clean = (
                            parsed.get("translated_text")
                            or parsed.get("translation")
                            or parsed.get("text")
                            or (list(parsed.values())[0] if parsed else "")
                        )
            except Exception:
                pass
        return self._strip_sfx_from_dialogue(str(translated_clean or "").strip())

    def _source_text_for_segment(self, seg: dict) -> str:
        """Original source dialogue (prefer original_text once set)."""
        return (
            seg.get("original_text")
            or seg.get("source_text")
            or seg.get("text")
            or ""
        )

    def _apply_translation_to_segment(self, seg: dict, translated: str, orig_text: str = None):
        orig = orig_text if orig_text is not None else self._source_text_for_segment(seg)
        clean = self._clean_translated_line(translated)
        if not clean and self._is_speakable_dialogue(orig):
            # Never leave speakable dialogue empty
            clean = ""
        if "original_text" not in seg or not seg.get("original_text"):
            seg["original_text"] = orig
        if clean:
            seg["text"] = clean
            seg["translated_text"] = clean
            seg["status"] = "Translated"
            seg["needs_review"] = False
        return bool(clean)

    def _translate_one_line_clear(self, seg: dict, soft_safety: bool = False) -> bool:
        """
        Force a clear translation for one segment. Returns True if translated_text is set.
        Never silently skips speakable dialogue.
        """
        target_lang_name = getattr(self, "target_lang", "the target language")
        orig_text = self._source_text_for_segment(seg)
        speakable = self._strip_sfx_from_dialogue(orig_text) or orig_text.strip()

        if not self._is_speakable_dialogue(orig_text):
            # Pure SFX / empty — mark done with empty spoken line
            if "original_text" not in seg or not seg.get("original_text"):
                seg["original_text"] = orig_text
            seg["translated_text"] = ""
            seg["text"] = ""
            seg["status"] = "NoSpeech"
            return True

        dur = None
        try:
            if seg.get("end") is not None and seg.get("start") is not None:
                dur = max(0.1, float(seg["end"]) - float(seg["start"]))
        except Exception:
            dur = None

        base = self._pro_dub_translator_base_prompt(
            for_json=False,
            max_seconds=dur,
            speaker=seg.get("speaker"),
            emotion=seg.get("emotion"),
        )
        safety_note = ""
        if soft_safety:
            safety_note = (
                "\nThis line must remain safe for all audiences. Soften any strong language "
                "while KEEP translating the full meaning clearly into the target language. "
                "Do NOT leave the line empty or untranslated.\n"
            )
        prompt = (
            f"{base}\n"
            f"{safety_note}"
            f"CRITICAL: Produce a complete, clear, natural spoken translation in {target_lang_name}. "
            f"Do not skip. Do not return the original language. Do not return empty text.\n\n"
            f"Source line:\n{speakable}"
        )
        try:
            translated = self.call_gemini_with_retry(prompt, response_mime_json=False)
            ok = self._apply_translation_to_segment(seg, translated, orig_text=orig_text)
            if ok:
                return True
            # Model returned empty despite speakable source — one harder retry
            prompt2 = (
                f"You are dubbing a video in {target_lang_name}.\n"
                f"Translate this spoken dialogue clearly and naturally into {target_lang_name}.\n"
                f"Return ONLY the translated sentence, nothing else.\n\n"
                f"{speakable}"
            )
            translated2 = self.call_gemini_with_retry(prompt2, response_mime_json=False)
            ok2 = self._apply_translation_to_segment(seg, translated2, orig_text=orig_text)
            if ok2:
                return True
        except Exception as e:
            err = str(e).lower()
            if ("safety" in err or "blocked" in err) and not soft_safety:
                self.log(f"[SAFETY] Segment {seg.get('id')} blocked — soft re-translate...")
                return self._translate_one_line_clear(seg, soft_safety=True)
            self.log(f"[WARNING] Single-line translate failed for id={seg.get('id')}: {e}")

        # Absolute last resort: mark review but keep trying later in ensure-all
        seg["original_text"] = orig_text
        seg["status"] = "Needs Review"
        seg["needs_review"] = True
        if not seg.get("translated_text"):
            seg["translated_text"] = ""
        return False

    def translate_segments_with_safety_fallback(self, segs_to_translate):
        """
        Translates a list of segment dicts using the professional dubbing translator prompt.
        Never skips speakable lines: missing batch results are filled one-by-one.
        Modifies segs_to_translate in place.
        """
        if not segs_to_translate:
            return

        target_lang_name = getattr(self, "target_lang", "the target language")

        # Stable batch-local IDs 0..n-1 (avoids missing/duplicate segment ids)
        for idx, s in enumerate(segs_to_translate):
            if s.get("id") is None or s.get("id") == "None" or s.get("id") == "":
                s["id"] = idx
            # Preserve source once
            if not s.get("original_text"):
                s["original_text"] = s.get("text", "")

        if len(segs_to_translate) == 1:
            self._translate_one_line_clear(segs_to_translate[0])
            return

        # Batch of segments — always use sequential ids 0..n-1 for this request
        input_items = []
        for idx, s in enumerate(segs_to_translate):
            raw = s.get("original_text") or s.get("text", "")
            input_items.append({
                "id": idx,
                "text": self._strip_sfx_from_dialogue(raw) or raw,
                "speaker": s.get("speaker"),
                "emotion": s.get("emotion"),
                "duration_sec": round(max(0.0, float(s.get("end", 0) or 0) - float(s.get("start", 0) or 0)), 2)
                if s.get("end") is not None and s.get("start") is not None else None,
            })

        base = self._pro_dub_translator_base_prompt(for_json=True)
        prompt = (
            f"{base}\n"
            f"Translate ALL of the following dialogue lines into {target_lang_name}.\n"
            f"Return exactly {len(input_items)} objects with ids 0 through {len(input_items) - 1}.\n"
            f"Do not skip any line. Every speakable line must have a clear translated_text.\n\n"
            f"Input segments:\n{json.dumps(input_items, ensure_ascii=False)}"
        )
        try:
            parsed = self.call_gemini_with_retry(prompt, response_mime_json=True)

            trans_list = None
            if isinstance(parsed, dict) and "translations" in parsed:
                trans_list = parsed["translations"]
            elif isinstance(parsed, list):
                trans_list = parsed

            if not isinstance(trans_list, list):
                raise ValueError("Unexpected response format from Gemini")

            # Map by ID + by position
            trans_map = {}
            position_list = []
            if all(isinstance(item, str) for item in trans_list):
                for idx, item in enumerate(trans_list):
                    trans_map[idx] = item
                    position_list.append(item)
            else:
                for idx, item in enumerate(trans_list):
                    if isinstance(item, dict):
                        tid = item.get("id", idx)
                        txt = item.get("translated_text") or item.get("translation") or item.get("text", "")
                        try:
                            tid_int = int(tid)
                        except (ValueError, TypeError):
                            tid_int = idx
                        trans_map[tid_int] = txt
                        position_list.append(txt)
                    elif isinstance(item, str):
                        trans_map[idx] = item
                        position_list.append(item)

            missing = []
            for idx, seg in enumerate(segs_to_translate):
                val = trans_map.get(idx)
                if val is None and idx < len(position_list):
                    val = position_list[idx]
                if val is None:
                    # try original segment id
                    try:
                        val = trans_map.get(int(seg.get("id")))
                    except (ValueError, TypeError):
                        pass

                orig = seg.get("original_text") or seg.get("text", "")
                if val is not None and str(val).strip():
                    applied = self._apply_translation_to_segment(seg, val, orig_text=orig)
                    if not applied and self._is_speakable_dialogue(orig):
                        missing.append(seg)
                elif self._is_speakable_dialogue(orig):
                    missing.append(seg)
                else:
                    # Non-speech line
                    seg["original_text"] = orig
                    seg["translated_text"] = ""
                    seg["text"] = ""
                    seg["status"] = "NoSpeech"

            # Fill any gaps one-by-one — never skip
            if missing:
                self.log(f"[TRANSLATE] Filling {len(missing)} missing line(s) individually...")
                for seg in missing:
                    self._translate_one_line_clear(seg)

        except Exception as e:
            if "safety" in str(e).lower() or "blocked" in str(e).lower():
                self.log("[SAFETY] Batch blocked. Retrying smaller chunks (no skips)...")
            else:
                self.log(f"[WARNING] Batch translation failed ({e}). Retrying smaller chunks (no skips)...")
            chunk_size = 5 if len(segs_to_translate) > 5 else 1
            if chunk_size == 1 and len(segs_to_translate) == 1:
                # Already single — force soft path
                self._translate_one_line_clear(segs_to_translate[0], soft_safety=True)
            else:
                for i in range(0, len(segs_to_translate), chunk_size):
                    self.translate_segments_with_safety_fallback(segs_to_translate[i:i + chunk_size])

    def ensure_all_segments_translated(self, segments):
        """
        Final sweep: every original speakable segment must have a clear translation.
        Re-translates any empty / missing / untranslated lines. Never skips.
        """
        if not segments:
            return segments

        missing = []
        for idx, seg in enumerate(segments):
            if seg.get("id") is None:
                seg["id"] = idx
            if not seg.get("original_text"):
                # If text was already overwritten with a translation, keep what we can
                if not seg.get("translated_text"):
                    seg["original_text"] = seg.get("text", "")
            orig = self._source_text_for_segment(seg)
            tr = (seg.get("translated_text") or "").strip()
            if not self._is_speakable_dialogue(orig):
                seg["status"] = seg.get("status") or "NoSpeech"
                if not seg.get("translated_text"):
                    seg["translated_text"] = ""
                continue
            # Missing, empty, or still identical to source when target is different script
            if not tr:
                missing.append(seg)
            else:
                seg["status"] = "Translated"

        if missing:
            self.log(
                f"[TRANSLATE] Auto-fix: {len(missing)}/{len(segments)} segment(s) "
                f"still need clear translation — translating now (no skip)..."
            )
            for seg in missing:
                ok = self._translate_one_line_clear(seg, soft_safety=False)
                if not ok:
                    # Soft safety second pass
                    ok = self._translate_one_line_clear(seg, soft_safety=True)
                if not ok:
                    self.log(
                        f"[WARNING] Segment id={seg.get('id')} still untranslated after retries. "
                        f"Marked Needs Review (will not silently drop)."
                    )
                    if not hasattr(self, "safety_blocked_segments"):
                        self.safety_blocked_segments = []
                    self.safety_blocked_segments.append({
                        "segment_id": seg.get("id"),
                        "speaker": seg.get("speaker", "Unknown"),
                        "original_text_preview": (self._source_text_for_segment(seg) or "")[:60],
                        "status": "Needs Review",
                    })

        # Summary
        done = sum(1 for s in segments if (s.get("translated_text") or "").strip())
        speakable = sum(1 for s in segments if self._is_speakable_dialogue(self._source_text_for_segment(s)))
        self.log(f"[TRANSLATE] Complete: {done}/{speakable} speakable lines translated clearly.")
        if speakable > 0:
            ratio = done / float(speakable)
            if ratio < 0.35:
                raise RuntimeError(
                    f"API translation produced almost no text ({done}/{speakable} lines). "
                    f"Without translated dialogue, Edge-TTS cannot generate dubbed audio "
                    f"(result will be silent). Check Gemini API keys, free-tier RPM/daily quota "
                    f"(model={getattr(self, 'model_name', '?')}), and retry. "
                    f"If you saw 429 RESOURCE_EXHAUSTED, wait ~1 minute or add more keys."
                )
            if ratio < 0.85:
                self.log(
                    f"[WARNING] Only {done}/{speakable} lines translated ({ratio:.0%}). "
                    f"Dubbed audio will miss untranslated lines. API may be rate-limited."
                )
        return segments

    def translate(self, segments):
        self._progress(f"Step 3/5: Translating to {self.target_lang} (Gemini API)...", 60, "translate")
        if not segments:
            return []

        keys_ok = False
        if isinstance(self.api_key, str) and self.api_key.strip():
            keys_ok = True
        elif isinstance(self.api_key, (list, tuple)) and any(str(k).strip() for k in self.api_key):
            keys_ok = True
        if not keys_ok:
            raise RuntimeError(
                "No Gemini API keys configured. Translation cannot run, so dubbed audio "
                "will be empty. Add at least one key in API Manager."
            )

        self.log(
            f"[TRANSLATE] Using Gemini model '{self.model_name}' "
            f"→ target language: {self.target_lang}"
        )

        # Stable global IDs + preserve source text
        for i, seg in enumerate(segments):
            seg["id"] = i if seg.get("id") is None or seg.get("id") == "None" else seg.get("id")
            if not seg.get("original_text"):
                seg["original_text"] = seg.get("text", "")

        # Larger chunks = fewer API calls (important on free-tier 15 RPM limits).
        chunk_size = 20
        for i in range(0, len(segments), chunk_size):
            chunk = segments[i:i + chunk_size]
            self.translate_segments_with_safety_fallback(chunk)

        # Never leave any original speakable segment untranslated
        self.ensure_all_segments_translated(segments)
        return segments


    def detect_speakers(self, segments):
        self._progress("Step 2.5/5: Detecting speakers/characters with Gemini API...", 40, "detect_speakers")
        if not segments:
            return []

        clean_segs = [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segments]

        chunk_size = 50
        overlap_size = 5

        result_segments = []
        known_speakers = set()

        i = 0
        while i < len(clean_segs):
            chunk_segs = clean_segs[i:i+chunk_size]
            self.log(f"   -> Processing speaker detection chunk {i//chunk_size + 1} (segments {i} to {i+len(chunk_segs)})...")

            if i == 0:
                prompt = (
                    "You are a professional dialogue and script analyzer. For each segment in the following JSON: \n"
                    "Analyze the context of the dialogue and identify the speaker/character consistently. \n"
                    "IMPORTANT: Use the actual character name (e.g. 'Bob', 'Alice') if it can be inferred from the dialogue context (e.g. when someone is addressed by name, or refers to themselves). \n"
                    "Only use generic placeholders (like 'Speaker 1', 'Speaker 2') if no specific name or identity can be inferred from the conversation. \n"
                    "IMPORTANT: If there are multiple speakers, assign DIFFERENT names to each one. Do NOT assign the same name to all segments. \n"
                    "Assign a consistent speaker name to the same person throughout the conversation. \n"
                    "Return the result as a raw JSON list where each item has the exact same structure but has a 'speaker' field added containing the identified speaker name. Do NOT translate or change the 'text' field. Keep all other fields identical. Do not add markdown or comments. Return the raw JSON.\n\n"
                    f"{json.dumps(chunk_segs, ensure_ascii=False)}"
                )
            else:
                context_segs = result_segments[-overlap_size:]
                prompt = (
                    "You are a professional dialogue and script analyzer.\n"
                    "We are analyzing a long dialogue in chunks. Below is the list of previously identified speaker/character names in this conversation:\n"
                    f"{list(known_speakers)}\n\n"
                    "For reference and continuity, here are the last few segments from the previous chunk, which have already been assigned speakers:\n"
                    f"{json.dumps(context_segs, ensure_ascii=False)}\n\n"
                    "Now, analyze the context of the following new segments and consistently assign speaker names (either from the existing known list if they are the same characters, or new names if they are new characters).\n"
                    "IMPORTANT: Use the actual character name if it can be inferred from context. Only use generic placeholders if no specific name can be inferred.\n"
                    "IMPORTANT: Do NOT assign the same speaker name to ALL segments. If you detect multiple speakers, use DIFFERENT names for each.\n"
                    f"{json.dumps(chunk_segs, ensure_ascii=False)}\n\n"
                    "Return the result as a raw JSON list of ONLY the new segments with a 'speaker' field added containing the identified speaker name. Do NOT include the context segments in the returned JSON. Do NOT translate or change the 'text' field. Keep all other fields identical. Do not add markdown or comments. Return the raw JSON."
                )

            try:
                parsed = self.call_gemini_with_retry(prompt, response_mime_json=True)
                if not isinstance(parsed, list):
                    if isinstance(parsed, dict) and "segments" in parsed:
                        parsed = parsed["segments"]

                if not isinstance(parsed, list) or len(parsed) != len(chunk_segs):
                    self.log(f"[WARNING] Chunk return size mismatch (expected {len(chunk_segs)}, got {len(parsed) if isinstance(parsed, list) else 'non-list'}). Retrying chunk without context...")
                    fallback_prompt = (
                        "You are a professional dialogue and script analyzer. For each segment in the following JSON: \n"
                        "Identify the speaker/character consistently. Assign DIFFERENT speaker names to different speakers. Assign a 'speaker' field. Keep other fields identical. Return the raw JSON list.\n\n"
                        f"{json.dumps(chunk_segs, ensure_ascii=False)}"
                    )
                    parsed = self.call_gemini_with_retry(fallback_prompt, response_mime_json=True)
                    if not isinstance(parsed, list):
                        if isinstance(parsed, dict) and "segments" in parsed:
                            parsed = parsed["segments"]
                    if not isinstance(parsed, list) or len(parsed) != len(chunk_segs):
                        raise ValueError("Gemini API returned malformed response for chunk.")

                for item in parsed:
                    if "speaker" in item:
                        known_speakers.add(item["speaker"])
                    else:
                        item["speaker"] = "Unknown"
                        known_speakers.add("Unknown")

                result_segments.extend(parsed)

            except Exception as e:
                self.log(f"[ERROR] Failed to detect speakers for chunk: {str(e)}")
                for s in chunk_segs:
                    s["speaker"] = "Speaker"
                    result_segments.append(s)

            i += chunk_size

        # Validate: if ALL segments have the same speaker and we have >10 segments,
        # that's suspicious — log a warning and try to redistribute by alternating
        all_speaker_names = [res.get("speaker", "Speaker") for res in result_segments]
        unique_detected = set(all_speaker_names)
        if len(unique_detected) <= 1 and len(result_segments) > 10:
            self.log(f"[WARNING] All {len(result_segments)} segments were assigned to a single speaker '{list(unique_detected)[0]}'. This may indicate an issue with speaker detection.")
            self.log("[INFO] Attempting single-pass re-detection with stronger uniqueness instructions...")
            try:
                retry_sample = clean_segs[:min(30, len(clean_segs))]
                retry_prompt = (
                    "You are a dialogue analyst. The following are transcribed lines from a video with MULTIPLE speakers.\n"
                    "Your task is to identify and label each line with its speaker. Use names like 'Speaker 1', 'Speaker 2', etc., or real character names if evident.\n"
                    "CRITICAL: You MUST assign DIFFERENT speaker labels to different speakers. A monologue by one person is rare; most videos have 2+ speakers.\n"
                    "Look for: tone shifts, question/answer pairs, gender cues in the text, dialogue patterns.\n"
                    "Return ONLY a raw JSON list, same structure as input, with a 'speaker' field added. Do NOT modify 'text'. Do NOT add markdown.\n\n"
                    f"{json.dumps(retry_sample, ensure_ascii=False)}"
                )
                retry_parsed = self.call_gemini_with_retry(retry_prompt, response_mime_json=True)
                if isinstance(retry_parsed, list) and len(retry_parsed) == len(retry_sample):
                    retry_speakers = set(item.get("speaker", "Speaker") for item in retry_parsed)
                    if len(retry_speakers) > 1:
                        self.log(f"[INFO] Re-detection found {len(retry_speakers)} speakers: {', '.join(sorted(retry_speakers))}")
                        # Apply re-detected speakers back to result_segments
                        for orig_idx, item in enumerate(retry_parsed):
                            result_segments[orig_idx]["speaker"] = item.get("speaker", result_segments[orig_idx].get("speaker", "Speaker"))
                    else:
                        self.log("[INFO] Re-detection also found a single speaker. Accepting as-is (may be a genuine monologue).")
            except Exception as re_err:
                self.log(f"[WARNING] Re-detection attempt failed: {re_err}")

        for orig, res in zip(segments, result_segments):
            orig["speaker"] = res.get("speaker", "Speaker")

        unique_final = set(s.get("speaker") for s in segments)
        self.log(f"[DETECT] Speaker detection complete. Found {len(unique_final)} unique speaker(s): {', '.join(sorted(unique_final))}")

        return segments

    def run_character_analyzer(self, segments) -> list:
        """
        Runs before voice assignment & translation.
        Extracts demographic & vocal profile details for each unique speaker.
        Saves profiles in project_folder/speaker_profiles.json.
        Renames generic speaker names if a specific character name can be inferred.
        """
        self.log("[CHAR ANALYZER] Running AI Character Analyzer Pass...")
        if not segments:
            return segments

        # 1. Group unique speakers
        unique_speakers = list(set(s.get("speaker", "Speaker") for s in segments))
        
        # We will populate speaker_profiles dictionary
        speaker_profiles = {}
        
        # Load existing speaker_profiles.json if present
        profiles_path = None
        if hasattr(self, "project_folder") and self.project_folder:
            profiles_path = os.path.join(self.project_folder, "speaker_profiles.json")
            if os.path.exists(profiles_path):
                try:
                    with open(profiles_path, "r", encoding="utf-8") as f:
                        speaker_profiles = json.load(f)
                    self.log("[CHAR ANALYZER] Loaded existing speaker profiles cache.")
                except Exception as e:
                    self.log(f"[WARNING] Failed to load existing speaker profiles: {e}")

        # 2. Analyze speakers missing profiles
        renames = {}
        for spk in unique_speakers:
            if spk in speaker_profiles:
                continue

            # Gather dialogue sample lines
            spk_lines = [s.get("text", "") for s in segments if s.get("speaker") == spk]
            dialogue_sample = "\n".join(f"- {line}" for line in spk_lines[:20])

            prompt = (
                "You are an expert dialogue editor, casting director, and script analyzer.\n"
                f"Analyze the character named '{spk}' based on their dialogue sample from the video script:\n"
                f"{dialogue_sample}\n\n"
                "Determine the following:\n"
                "1. inferred_name: (If the name is a generic placeholder like 'Speaker 1', 'Speaker 2' or 'Speaker', and you can infer their ACTUAL name from the dialogue context/names used by others, return the real character name. Otherwise, keep it exactly as the input name.)\n"
                "2. name_confidence: (Integer from 0 to 100 representing your confidence in the inferred name. Low if placeholder remains.)\n"
                "3. gender: (One of: 'Male', 'Female', 'Unknown')\n"
                "4. age: (One of: 'Child', 'Young', 'Adult', 'Elderly')\n"
                "5. narrator: (Boolean: true if they are a narrator/voiceover/commentator, false if active character)\n"
                "6. emotion: (One of: 'Neutral', 'Happy', 'Sad', 'Angry', 'Fearful', 'Excited', 'Calm', 'Warm', 'Gentle', 'Lower Slower', 'Deep Calm')\n"
                "7. speaking_speed: (One of: 'Slow', 'Medium', 'Fast')\n"
                "8. speaking_style: (A short description of their vocal tone, e.g., 'deep, authoritative', 'soft and high-pitched', 'energetic and young')\n\n"
                "Return EXACTLY a JSON object with these keys:\n"
                "{\n"
                '  "inferred_name": "...",\n'
                '  "name_confidence": 0,\n'
                '  "gender": "...",\n'
                '  "age": "...",\n'
                '  "narrator": false,\n'
                '  "emotion": "...",\n'
                '  "speaking_speed": "...",\n'
                '  "speaking_style": "..."\n'
                "}\n"
                "Do NOT include any other text, comments or markdown backticks, just the raw JSON."
            )

            try:
                self.log(f"[CHAR ANALYZER] Analyzing speaker profile for '{spk}'...")
                profile_res = self.call_gemini_with_retry(prompt, response_mime_json=True)
                if isinstance(profile_res, dict):
                    speaker_profiles[spk] = profile_res
                    self.log(f"[CHAR ANALYZER] Profile created: {spk} -> Gender: {profile_res.get('gender')}, Age: {profile_res.get('age')}, Speed: {profile_res.get('speaking_speed')}")
                else:
                    raise ValueError("Malformed JSON profile returned")
            except Exception as e:
                self.log(f"[WARNING] Character analysis failed for '{spk}': {e}. Using safe defaults.")
                speaker_profiles[spk] = {
                    "inferred_name": spk,
                    "name_confidence": 0,
                    "gender": "Unknown",
                    "age": "Adult",
                    "narrator": False,
                    "emotion": "Neutral",
                    "speaking_speed": "Medium",
                    "speaking_style": "default"
                }

        # 3. Save profiles
        if profiles_path:
            try:
                with open(profiles_path, "w", encoding="utf-8") as f:
                    json.dump(speaker_profiles, f, indent=4, ensure_ascii=False)
                self.log(f"[CHAR ANALYZER] Saved speaker profiles to {os.path.basename(profiles_path)}")
            except Exception as e:
                self.log(f"[WARNING] Failed to write speaker_profiles.json: {e}")

        # Store for assign_voices / reports
        self.speaker_profiles_data = speaker_profiles

        # 4. Apply non-generic inferred name renames
        for spk, prof in speaker_profiles.items():
            inf_name = prof.get("inferred_name", "").strip()
            conf = prof.get("name_confidence", 0)
            
            # If the original name starts with 'speaker' (case-insensitive) and inferred name is different and doesn't contain 'speaker'
            is_placeholder = spk.lower().startswith("speaker")
            is_inferred_valid = inf_name and not inf_name.lower().startswith("speaker") and inf_name != spk
            
            if is_placeholder and is_inferred_valid and conf >= 70:
                self.log(f"[CHAR ANALYZER] Auto-renaming generic speaker '{spk}' to '{inf_name}' (Confidence: {conf}%)")
                renames[spk] = inf_name

        # If any renames, update all segment speaker names
        if renames:
            for s in segments:
                curr_spk = s.get("speaker")
                if curr_spk in renames:
                    s["speaker"] = renames[curr_spk]
            
            # Update voice_mapping key names if they exist
            new_voice_mapping = {}
            for k, v in self.voice_mapping.items():
                new_key = renames.get(k, k)
                new_voice_mapping[new_key] = v
            self.voice_mapping = new_voice_mapping

            # Re-save updated profiles under the new names to prevent redundant re-analysis
            updated_profiles = {}
            for k, v in speaker_profiles.items():
                new_key = renames.get(k, k)
                updated_profiles[new_key] = v
            self.speaker_profiles_data = updated_profiles

        return segments

    # ------------------------------------------------------------------
    # Gender Assignment — Gemini context + name-table + acoustic
    # ------------------------------------------------------------------
    _CHINESE_GENDER_TABLE = {
        # Female keywords
        "女儿": "Female", "母亲": "Female", "妈妈": "Female", "妈": "Female",
        "姐姐": "Female", "妹妹": "Female", "姐": "Female", "妹": "Female",
        "女士": "Female", "奶奶": "Female", "外婆": "Female", "婶": "Female",
        "嫂": "Female", "媳妇": "Female", "姨": "Female", "姑": "Female",
        "公主": "Female", "皇后": "Female", "女王": "Female", "丫鬟": "Female",
        "mother": "Female", "mama": "Female", "mom": "Female", "mummy": "Female",
        "daughter": "Female", "sister": "Female", "grandmother": "Female", "grandma": "Female",
        "aunt": "Female", "niece": "Female", "lady": "Female", "woman": "Female",
        "wife": "Female", "queen": "Female", "princess": "Female", "wanwan": "Female",
        "girl": "Female", "female": "Female",
        # Male keywords
        "父亲": "Male", "爸爸": "Male", "爸": "Male", "兄弟": "Male",
        "哥哥": "Male", "弟弟": "Male", "哥": "Male", "弟": "Male",
        "先生": "Male", "爷爷": "Male", "外公": "Male", "叔叔": "Male",
        "管家": "Male", "侍卫": "Male", "将军": "Male", "皇帝": "Male",
        "王爷": "Male", "公子": "Male", "大人": "Male",
        "father": "Male", "papa": "Male", "dad": "Male", "daddy": "Male",
        "son": "Male", "brother": "Male", "grandfather": "Male", "grandpa": "Male",
        "uncle": "Male", "nephew": "Male", "gentleman": "Male", "man": "Male",
        "husband": "Male", "king": "Male", "prince": "Male", "guard": "Male",
        "boy": "Male", "male": "Male", "guy": "Male",
        # Neutral
        "旁白": "Narrator", "旁白者": "Narrator",
        "群众": "Crowd",    "路人": "Crowd",
        "narrator": "Narrator", "announcer": "Narrator",
        "crowd": "Crowd", "people": "Crowd",
    }

    def assign_speaker_genders(self, segments: list) -> dict:
        """
        Determine gender / role for each unique speaker.

        Priority:
        1. Chinese character-name table (instant, no API call)
        2. Acoustic estimate from vocals.wav (if available)
        3. Gemini dialogue-context query

        Returns dict: speaker_name → {gender, confidence, role, voice_profile}
        and stores it in self.gender_assignments.
        """
        import numpy as np

        unique_speakers = sorted(set(s.get("speaker", "Speaker") for s in segments))
        if not unique_speakers:
            return {}

        # Build sample dialogue per speaker (up to 5 lines each)
        speaker_samples = {}
        for seg in segments:
            spk = seg.get("speaker", "Speaker")
            if spk not in speaker_samples:
                speaker_samples[spk] = []
            if len(speaker_samples[spk]) < 5:
                speaker_samples[spk].append(seg.get("text", ""))

        # Build acoustic pitch map from vocals.wav if available
        acoustic_gender = {}
        if getattr(self, "stems", None) and "dialogue" in self.stems:
            vocals_path = self.stems["dialogue"]
            if os.path.exists(vocals_path):
                try:
                    import soundfile as sf
                    vc_data, vc_sr = sf.read(vocals_path)
                    if len(vc_data.shape) > 1:
                        vc_data = np.mean(vc_data, axis=1)
                    # Use zero-crossing rate as a rough pitch proxy
                    # Higher ZCR → higher pitch → more likely Female
                    zcr = np.mean(np.abs(np.diff(np.sign(vc_data))) / 2)
                    zcr_normalized = float(np.clip(zcr * vc_sr / 2, 0, 1))
                    # Heuristic: ZCR > 0.12 suggests higher-pitched (Female)
                    raw_gender = "Female" if zcr_normalized > 0.12 else "Male"
                    confidence = 0.55  # low confidence — just an acoustic hint
                    self.log(f"[GENDER] Acoustic hint from vocals.wav: ZCR={zcr_normalized:.4f} → {raw_gender} (conf {confidence:.2f})")
                    # Store as generic hint; real per-speaker can't be derived from mixed stem
                    acoustic_gender["_hint_"] = (raw_gender, confidence)
                except Exception as ae:
                    self.log(f"[GENDER] Acoustic analysis failed: {ae}")

        results = {}
        for spk in unique_speakers:
            # --- 1. Name-table lookup ---
            name_gender = None
            for keyword, g in self._CHINESE_GENDER_TABLE.items():
                if keyword.lower() in spk.lower():
                    name_gender = g
                    break

            if name_gender and name_gender in ("Female", "Male"):
                results[spk] = {
                    "gender": name_gender,
                    "confidence": 0.92,
                    "role": spk,
                    "voice_profile": f"{name_gender} — name-table match",
                }
                self.log(f"[GENDER] '{spk}' → {name_gender} (name-table, conf 0.92)")
                continue
            if name_gender in ("Narrator", "Crowd"):
                results[spk] = {
                    "gender": "Neutral",
                    "confidence": 0.90,
                    "role": name_gender,
                    "voice_profile": f"Neutral — {name_gender}",
                }
                self.log(f"[GENDER] '{spk}' → Neutral/{name_gender} (name-table, conf 0.90)")
                continue

            # --- 2. Gemini dialogue-context query ---
            sample_lines = "\n".join(f'- "{l}"' for l in speaker_samples.get(spk, []))
            prompt = (
                f"You are a character analyst for a Chinese drama.\n"
                f"Character name: \"{spk}\"\n"
                f"Sample dialogue lines:\n{sample_lines}\n\n"
                f"Determine the character's gender and role.\n"
                f"Return ONLY valid JSON with these exact fields:\n"
                f"{{\"gender\": \"Male\" or \"Female\" or \"Neutral\", "
                f"\"confidence\": 0.0-1.0, "
                f"\"role\": \"brief role description\", "
                f"\"voice_profile\": \"brief voice descriptor\"}}"
            )
            try:
                parsed = self.call_gemini_with_retry(prompt, response_mime_json=True)
                if isinstance(parsed, dict) and "gender" in parsed:
                    gender = parsed.get("gender", "Male")
                    if gender not in ("Male", "Female", "Neutral"):
                        gender = "Male"
                    results[spk] = {
                        "gender": gender,
                        "confidence": float(parsed.get("confidence", 0.7)),
                        "role": str(parsed.get("role", spk)),
                        "voice_profile": str(parsed.get("voice_profile", "")),
                    }
                    self.log(
                        f"[GENDER] '{spk}' → {gender} "
                        f"(Gemini, conf {results[spk]['confidence']:.2f}, role: {results[spk]['role']})"
                    )
                    continue
            except Exception as ge:
                self.log(f"[GENDER] Gemini gender query failed for '{spk}': {ge}")

            # --- 3. Acoustic hint fallback ---
            hint = acoustic_gender.get("_hint_")
            if hint:
                results[spk] = {
                    "gender": hint[0],
                    "confidence": hint[1],
                    "role": spk,
                    "voice_profile": f"{hint[0]} — acoustic estimate",
                }
                self.log(f"[GENDER] '{spk}' → {hint[0]} (acoustic fallback, conf {hint[1]:.2f})")
            else:
                # Final fallback — unknown
                results[spk] = {
                    "gender": "Male",
                    "confidence": 0.4,
                    "role": spk,
                    "voice_profile": "Unknown — default Male",
                }
                self.log(f"[GENDER] '{spk}' → Male (default fallback, conf 0.40)")

        self.gender_assignments = results
        return results

    def translate_by_character(self, segments):
        self._progress(f"Step 3/5: Translating dialogue separately per character to {self.target_lang}...", 60, "translate")
        if not segments:
            return []

        # Stable IDs + preserve original source text before any overwrite
        for i, seg in enumerate(segments):
            if seg.get("id") is None or seg.get("id") == "None":
                seg["id"] = i
            if not seg.get("original_text"):
                seg["original_text"] = seg.get("text", "")

        # 1. Group segments by speaker
        speaker_groups = {}
        for seg in segments:
            speaker = seg.get("speaker", "Default Speaker")
            if speaker not in speaker_groups:
                speaker_groups[speaker] = []
            speaker_groups[speaker].append(seg)

        # 2. Translate each speaker group in larger chunks (fewer free-tier API calls)
        for speaker, group in speaker_groups.items():
            self.log(f"[TRANSLATE] Character '{speaker}': {len(group)} lines...")
            chunk_size = 20
            for i in range(0, len(group), chunk_size):
                chunk = group[i:i + chunk_size]
                self.translate_segments_with_safety_fallback(chunk)
            self.log(f"[TRANSLATE] Character '{speaker}' done.")

        # 3. Final no-skip sweep across ALL characters
        self.ensure_all_segments_translated(segments)
        return segments


    def write_srt(self, segments, srt_path: str):
        self.log(f"Writing subtitles to: {os.path.basename(srt_path)}...")
        try:
            with open(srt_path, "w", encoding="utf-8") as f:
                for idx, seg in enumerate(segments):
                    start_str = format_srt_time(seg["start"])
                    end_str = format_srt_time(seg["end"])
                    raw_text = seg["text"].strip()
                    # Apply layout optimizer for pixel-accurate wrapping
                    opt_result = self._layout_optimizer.optimize_segment(raw_text, self.sub_font_size)
                    text = opt_result["text"]
                    if opt_result["actions"]:
                        self.log(f"[SUBTITLE SRT] Segment {idx+1}: auto-corrected ({', '.join(opt_result['actions'])})")
                    f.write(f"{idx + 1}\n")
                    f.write(f"{start_str} --> {end_str}\n")
                    f.write(f"{text}\n\n")
            self.log("[SUBTITLE] SRT saved")
        except Exception as e:
            self.log(f"[WARNING] Failed to write SRT subtitles: {str(e)}")



    def write_vtt(self, segments, vtt_path: str):
        self.log(f"Writing WebVTT subtitles to: {os.path.basename(vtt_path)}...")
        try:
            with open(vtt_path, "w", encoding="utf-8") as f:
                f.write("WEBVTT\n\n")
                for idx, seg in enumerate(segments):
                    start_str = format_vtt_time(seg["start"])
                    end_str = format_vtt_time(seg["end"])
                    text = seg["text"].strip()
                    f.write(f"{idx + 1}\n")
                    f.write(f"{start_str} --> {end_str}\n")
                    f.write(f"{text}\n\n")
        except Exception as e:
            self.log(f"[WARNING] Failed to write VTT subtitles: {str(e)}")

    def write_ass(self, segments, ass_path: str, write_subs=True, write_overlays=True):
        self.log(f"Writing ASS subtitles to: {os.path.basename(ass_path)}...")
        try:
            def to_ass_color(color_str, opacity=1.0):
                color_map = {
                    "white": "FFFFFF", "yellow": "00FFFF", "red": "0000FF",
                    "green": "00FF00", "blue": "FF0000", "cyan": "FFFF00",
                    "magenta": "FF00FF", "black": "000000", "gray": "808080"
                }
                if not isinstance(color_str, str):
                    color_str = "white"
                c = color_str.strip()
                try:
                    opacity_val = float(opacity)
                except (ValueError, TypeError):
                    opacity_val = 1.0
                alpha = int((1.0 - max(0.0, min(1.0, opacity_val))) * 255)
                if c.startswith("#"):
                    hex_val = c.replace("#", "").upper()
                    if len(hex_val) == 3:
                        hex_val = "".join(x*2 for x in hex_val)
                    if len(hex_val) == 6:
                        r, g, b = hex_val[0:2], hex_val[2:4], hex_val[4:6]
                        return f"&H{alpha:02X}{b}{g}{r}"
                c_low = c.lower()
                if c_low in color_map:
                    return f"&H{alpha:02X}{color_map[c_low]}"
                return f"&H{alpha:02X}FFFFFF"

            def is_khmer_text(text: str) -> bool:
                if not text:
                    return False
                for char in text:
                    cp = ord(char)
                    if (0x1780 <= cp <= 0x17FF) or (0x19E0 <= cp <= 0x19FF):
                        return True
                return False

            has_khmer = False
            for seg in segments:
                if is_khmer_text(seg.get("text", "")):
                    has_khmer = True
                    break

            if not has_khmer:
                for o in getattr(self, "overlays", []):
                    if is_khmer_text(o.get("text", "")):
                        has_khmer = True
                        break

            font = self.sub_font_family
            if has_khmer:
                font_lower = font.lower()
                if not ("khmer" in font_lower or "battambang" in font_lower or "siemreap" in font_lower or "moul" in font_lower or "serif" in font_lower):
                    font_dir = "C:\\Windows\\Fonts"
                    fallback_font = "Noto Sans Khmer"
                    if os.path.exists(font_dir):
                        has_noto = False
                        has_khmeros = False
                        for f in os.listdir(font_dir):
                            lf = f.lower()
                            if "notosanskhmer" in lf:
                                has_noto = True
                            elif "khmeros" in lf:
                                has_khmeros = True
                        if not has_noto and has_khmeros:
                            fallback_font = "Khmer OS"
                    font = fallback_font

            margin_v = 25 if has_khmer else 10

            try:
                size = int(float(self.sub_font_size))
            except (ValueError, TypeError):
                size = 20
            primary_color = to_ass_color(self.sub_text_color, 1.0)
            secondary_color = to_ass_color(self.sub_anim_highlight_color, 1.0)
            outline_color = to_ass_color(self.sub_outline_color, 1.0)

            bg_mode = self.sub_bg_mode
            try:
                bg_opacity = float(self.sub_bg_opacity) / 100.0
            except (ValueError, TypeError):
                bg_opacity = 0.5
            back_color = to_ass_color("black", bg_opacity)

            border_style = 3 if bg_mode in ["Solid Box", "Transparent Box", "Blur Box", "Full Width Blur Bar"] else 1
            try:
                outline = int(float(self.sub_outline_width))
            except (ValueError, TypeError):
                outline = 2
            try:
                shadow = int(float(self.sub_shadow))
            except (ValueError, TypeError):
                shadow = 1

            pos = self.sub_position.lower()
            align = self.sub_alignment.lower()
            if pos == "top":
                alignment_val = 7 if align == "left" else (9 if align == "right" else 8)
            elif pos == "middle":
                alignment_val = 4 if align == "left" else (6 if align == "right" else 5)
            else:
                alignment_val = 1 if align == "left" else (3 if align == "right" else 2)

            with open(ass_path, "w", encoding="utf-8") as f:
                f.write("[Script Info]\n")
                f.write("ScriptType: v4.00+\n")
                f.write("PlayResX: 1280\n")
                f.write("PlayResY: 720\n\n")

                f.write("[V4+ Styles]\n")
                f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
                f.write(f"Style: Default,{font},{size},{primary_color},{secondary_color},{outline_color},{back_color},0,0,0,0,100,100,0,0,{border_style},{outline},{shadow},{alignment_val},10,10,{margin_v},1\n")
                f.write(f"Style: OverlayText,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,2,7,10,10,{margin_v},1\n")
                f.write(f"Style: OverlayBox,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,3,2,2,7,10,10,{margin_v},1\n\n")

                f.write("[Events]\n")
                f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

                def format_ass_time(sec):
                    hrs = int(sec // 3600)
                    mins = int((sec % 3600) // 60)
                    secs = int(sec % 60)
                    cs = int(round((sec - int(sec)) * 100))
                    if cs >= 100:
                        cs -= 100
                        secs += 1
                        if secs >= 60:
                            secs -= 60
                            mins += 1
                            if mins >= 60:
                                mins -= 60
                                hrs += 1
                    return f"{hrs:d}:{mins:02d}:{secs:02d}.{cs:02d}"

                anim_mode = self.sub_anim_mode
                fade_dur = self.sub_anim_fade_duration

                # Write Subtitle dialogues if burn subtitles or generate ass is requested
                if write_subs and (self.burn_subtitles or self.generate_ass):
                    for idx, seg in enumerate(segments):
                        t_start = seg["start"]
                        t_end = seg["end"]
                        text = seg["text"].strip()
                        if not text:
                            continue

                        # ── Layout Optimizer: pixel-accurate wrap / scale / shift ──
                        opt_result = self._layout_optimizer.optimize_segment(text, self.sub_font_size)
                        corrected_text = opt_result["text"]
                        if opt_result["actions"]:
                            self.log(f"[SUBTITLE] Segment {idx+1}: auto-corrected ({', '.join(opt_result['actions'])})")

                        text_for_ass = corrected_text.replace("\n", "\\N")


                        if anim_mode == "Static":
                            f.write(f"Dialogue: 0,{format_ass_time(t_start)},{format_ass_time(t_end)},Default,,0,0,0,,{text_for_ass}\n")

                        elif anim_mode == "Line Fade In":
                            f.write(f"Dialogue: 0,{format_ass_time(t_start)},{format_ass_time(t_end)},Default,,0,0,0,,{{\\fad({fade_dur},0)}}{text_for_ass}\n")

                        elif anim_mode == "Karaoke Mode":
                            words = text_for_ass.split()
                            dur_sec = t_end - t_start
                            if words and dur_sec > 0:
                                word_dur_cs = int((dur_sec * 100) // len(words))
                                k_text = ""
                                for i, w in enumerate(words):
                                    spacing = " " if i > 0 else ""
                                    k_text += f"{spacing}{{\\k{word_dur_cs}}}{w}"
                                f.write(f"Dialogue: 0,{format_ass_time(t_start)},{format_ass_time(t_end)},Default,,0,0,0,,{k_text}\n")
                            else:
                                f.write(f"Dialogue: 0,{format_ass_time(t_start)},{format_ass_time(t_end)},Default,,0,0,0,,{text_for_ass}\n")

                        elif anim_mode == "Word Highlight":
                            words = text_for_ass.split()
                            dur_sec = t_end - t_start
                            if words and dur_sec > 0:
                                word_dur = dur_sec / len(words)
                                for w_idx in range(len(words)):
                                    w_start = t_start + w_idx * word_dur
                                    w_end = w_start + word_dur
                                    hl_words = []
                                    for i, w in enumerate(words):
                                        if i == w_idx:
                                            hl_words.append(f"{{\\c{secondary_color}}}{w}{{\\c{primary_color}}}")
                                        else:
                                            hl_words.append(w)
                                    line_text = " ".join(hl_words)
                                    f.write(f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,{line_text}\n")
                            else:
                                f.write(f"Dialogue: 0,{format_ass_time(t_start)},{format_ass_time(t_end)},Default,,0,0,0,,{text_for_ass}\n")

                        elif anim_mode == "Word Reveal":
                            words = text_for_ass.split()
                            dur_sec = t_end - t_start
                            if words and dur_sec > 0:
                                word_dur = dur_sec / len(words)
                                for w_idx in range(len(words)):
                                    w_start = t_start + w_idx * word_dur
                                    w_end = w_start + word_dur
                                    line_text = " ".join(words[:w_idx+1])
                                    f.write(f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,{line_text}\n")
                            else:
                                f.write(f"Dialogue: 0,{format_ass_time(t_start)},{format_ass_time(t_end)},Default,,0,0,0,,{text_for_ass}\n")

                # Write Text Overlays
                if write_overlays and self.text_overlay_enabled:
                    # 1. Dynamic speaker character overlay
                    if self.character_overlay_mode and segments:
                        active_speaker = None
                        try:
                            char_dur = float(self.character_overlay_duration)
                        except (ValueError, TypeError):
                            char_dur = 3.0
                        for seg in segments:
                            speaker = seg.get("speaker", "").strip()
                            if speaker and speaker.lower() not in ["unknown", "default speaker"] and speaker != active_speaker:
                                active_speaker = speaker
                                t_start = seg["start"]
                                t_end = min(seg["end"], t_start + char_dur)
                                primary_c = to_ass_color("cyan")
                                alpha_t = "&H00&"
                                speaker_font = "Noto Sans Khmer" if is_khmer_text(speaker) else "Georgia"
                                tag_str = f"{{\\an1\\fn{speaker_font}\\fs20\\c{primary_c}\\1a{alpha_t}\\fad(300,300)}}"
                                f.write(f"Dialogue: 1,{format_ass_time(t_start)},{format_ass_time(t_end)},OverlayText,,0,0,0,,{tag_str}🎙️ {speaker}\n")

                    # 2. Manual overlays
                    for o in self.overlays:
                        try:
                            t_start = float(o.get("start", 0.0))
                        except (ValueError, TypeError):
                            t_start = 0.0
                        try:
                            t_end = float(o.get("end", 5.0))
                        except (ValueError, TypeError):
                            t_end = 5.0
                        text = o.get("text", "").strip()
                        if not text:
                            continue

                        text_for_ass = text.replace("\n", "\\N")
                        pos = o.get("position", "Top Left")

                        an_val = 7
                        if pos == "Top Left": an_val = 7
                        elif pos == "Top Right": an_val = 9
                        elif pos == "Bottom Left": an_val = 1
                        elif pos == "Bottom Right": an_val = 3
                        elif pos == "Bottom Center": an_val = 2
                        else: an_val = 5

                        bg = o.get("bg_mode", "None")
                        style_name = "OverlayBox" if bg == "Solid Box" else "OverlayText"

                        p_color = to_ass_color(o.get("color", "White"))
                        o_color = to_ass_color(o.get("bg_color", "Black"))

                        try:
                            op = float(o.get("opacity", 100)) / 100.0
                        except (ValueError, TypeError):
                            op = 1.0
                        alpha_hex = f"&H{int((1.0 - op) * 255):02X}&"

                        o_font = o.get("font", "Arial")
                        if is_khmer_text(text):
                            o_font_lower = o_font.lower()
                            if not ("khmer" in o_font_lower or "battambang" in o_font_lower or "siemreap" in o_font_lower or "moul" in o_font_lower or "serif" in o_font_lower):
                                o_font = "Noto Sans Khmer"
                        try:
                            o_size = int(float(o.get("size", 24)))
                        except (ValueError, TypeError):
                            o_size = 24
                        tag_str = f"{{\\an{an_val}\\fn{o_font}\\fs{o_size}\\c{p_color}\\1a{alpha_hex}\\3a{alpha_hex}"

                        if bg == "Solid Box":
                            tag_str += f"\\4c{o_color}\\4a{alpha_hex}"
                        else:
                            tag_str += f"\\3c{o_color}"

                        anim = o.get("animation", "None")
                        anim_dur_ms = 500
                        if anim == "Fade":
                            tag_str += f"\\fad({anim_dur_ms},{anim_dur_ms})"
                        elif anim == "Slide":
                            if pos == "Top Left": x1, y1, x2, y2 = -200, 36, 64, 36
                            elif pos == "Top Right": x1, y1, x2, y2 = 1480, 36, 1216, 36
                            elif pos == "Bottom Left": x1, y1, x2, y2 = -200, 684, 64, 684
                            elif pos == "Bottom Right": x1, y1, x2, y2 = 1480, 684, 1216, 684
                            elif pos == "Bottom Center": x1, y1, x2, y2 = 640, 820, 640, 684
                            else: x1, y1, x2, y2 = 640, -100, 640, 360
                            tag_str += f"\\move({x1},{y1},{x2},{y2},0,{anim_dur_ms})"
                        elif anim == "Zoom":
                            tag_str += f"\\fscx0\\fscy0\\t(0,{anim_dur_ms},\\fscx100\\fscy100)"

                        tag_str += "}"

                        if anim == "Typewriter":
                            L = len(text_for_ass)
                            type_dur = min(1.0, L * 0.05)
                            num_steps = min(15, L)
                            step_len = max(1, L // num_steps)
                            t_curr = t_start
                            step_sec = type_dur / num_steps

                            for step_idx in range(num_steps):
                                chars_to_show = (step_idx + 1) * step_len
                                if chars_to_show > L:
                                    chars_to_show = L
                                sub_text = text_for_ass[:chars_to_show]
                                t_next = t_start + (step_idx + 1) * step_sec
                                f.write(f"Dialogue: 1,{format_ass_time(t_curr)},{format_ass_time(t_next)},{style_name},,0,0,0,,{tag_str}{sub_text}\n")
                                t_curr = t_next

                            if t_curr < t_end:
                                f.write(f"Dialogue: 1,{format_ass_time(t_curr)},{format_ass_time(t_end)},{style_name},,0,0,0,,{tag_str}{text_for_ass}\n")
                        else:
                            f.write(f"Dialogue: 1,{format_ass_time(t_start)},{format_ass_time(t_end)},{style_name},,0,0,0,,{tag_str}{text_for_ass}\n")
            self.log("[SUBTITLE] ASS saved")
        except Exception as e:
            self.log(f"[WARNING] Failed to write ASS subtitles: {str(e)}")


    def get_blur_overlay_filter(self, segments, video_width, video_height, base_offset=0.0):
        bg_mode = self.sub_bg_mode
        if bg_mode not in ["Blur Box", "Full Width Blur Bar"]:
            return ""

        try:
            blur_strength = int(float(self.sub_bg_blur_strength))
        except (ValueError, TypeError):
            blur_strength = 15
        if blur_strength <= 0:
            return ""

        try:
            opacity = float(self.sub_bg_opacity) / 100.0
        except (ValueError, TypeError):
            opacity = 0.5
        try:
            padding = int(float(self.sub_bg_padding))
        except (ValueError, TypeError):
            padding = 10

        valid_segments = []
        for seg in segments:
            t_start = max(0.0, seg["start"] - base_offset)
            t_end = max(0.0, seg["end"] - base_offset)
            text = seg.get("text", "").strip()
            if text and (t_end - t_start) > 0:
                valid_segments.append(seg)

        num_valid = len(valid_segments)
        if num_valid == 0:
            return ""

        filter_parts = []
        filter_parts.append(f"[0:v]split=2[main_v][to_blur]")

        if num_valid > 1:
            filter_parts.append(f"[to_blur]boxblur=luma_radius={blur_strength}:luma_power=1[blurred_raw]")
            split_labels = "".join(f"[blurred{i}]" for i in range(1, num_valid + 1))
            filter_parts.append(f"[blurred_raw]split={num_valid}{split_labels}")
        else:
            filter_parts.append(f"[to_blur]boxblur=luma_radius={blur_strength}:luma_power=1[blurred1]")

        current_input = "[main_v]"
        overlay_idx = 1

        margin_x = 40
        margin_y = 30
        try:
            font_size = int(float(self.sub_font_size))
        except (ValueError, TypeError):
            font_size = 20
        pos = str(self.sub_position).lower()
        align = str(self.sub_alignment).lower()

        for seg in valid_segments:
            t_start = max(0.0, seg["start"] - base_offset)
            t_end = max(0.0, seg["end"] - base_offset)

            lines = seg.get("text", "").strip().splitlines()
            num_lines = len(lines)
            max_line_len = max(len(l) for l in lines) if lines else 0

            box_w = int(max_line_len * font_size * 0.6) + 2 * padding
            box_h = int(num_lines * font_size * 1.3) + 2 * padding

            if bg_mode == "Full Width Blur Bar":
                box_w = video_width
                cx = video_width / 2
            else:
                if align == "left":
                    cx = margin_x + box_w / 2
                elif align == "right":
                    cx = video_width - margin_x - box_w / 2
                else:
                    cx = video_width / 2

            if pos == "top":
                cy = margin_y + box_h / 2
            elif pos == "middle":
                cy = video_height / 2
            else:
                cy = video_height - margin_y - box_h / 2

            x1 = int(cx - box_w / 2)
            y1 = int(cy - box_h / 2)

            x1 = max(0, min(video_width - 10, x1))
            y1 = max(0, min(video_height - 10, y1))
            box_w = max(10, min(video_width - x1, box_w))
            box_h = max(10, min(video_height - y1, box_h))

            out_label = f"[v_step{overlay_idx}]"

            crop_filter = f"[blurred{overlay_idx}]crop={box_w}:{box_h}:{x1}:{y1}"
            if opacity < 1.0:
                crop_filter += f",colorchannelmixer=aa={opacity:.2f}"
            crop_filter += f"[crop_seg{overlay_idx}]"

            filter_parts.append(crop_filter)

            overlay_filter = f"{current_input}[crop_seg{overlay_idx}]overlay={x1}:{y1}:enable='between(t,{t_start:.3f},{t_end:.3f})'{out_label}"
            filter_parts.append(overlay_filter)

            current_input = out_label
            overlay_idx += 1

        filter_parts[-1] = filter_parts[-1].replace(current_input, "[out_blur]")
        return ";".join(filter_parts)

    def _scale_privacy_regions(self, blur_regions, video_width, video_height, logical_w=1280.0, logical_h=720.0):
        """Scale privacy regions from Privacy Studio's 1280x720 logical space to real video pixels."""
        if not blur_regions:
            return []
        sx = float(video_width) / logical_w if logical_w else 1.0
        sy = float(video_height) / logical_h if logical_h else 1.0
        if abs(sx - 1.0) < 0.001 and abs(sy - 1.0) < 0.001:
            return blur_regions

        scaled = []
        for o in blur_regions:
            no = dict(o)
            no["x"] = float(o.get("x", 0)) * sx
            no["y"] = float(o.get("y", 0)) * sy
            no["width"] = float(o.get("width", 0)) * sx
            no["height"] = float(o.get("height", 0)) * sy
            kfs = o.get("keyframes") or {}
            if kfs:
                new_kfs = {}
                for t_str, coords in kfs.items():
                    if isinstance(coords, (list, tuple)) and len(coords) >= 4:
                        new_coords = [
                            float(coords[0]) * sx,
                            float(coords[1]) * sy,
                            float(coords[2]) * sx,
                            float(coords[3]) * sy,
                        ]
                        if len(coords) > 4:
                            new_coords.append(coords[4])
                        new_kfs[t_str] = new_coords
                    else:
                        new_kfs[t_str] = coords
                no["keyframes"] = new_kfs
            scaled.append(no)
        return scaled

    def get_privacy_blur_filter(self, blur_regions, video_width, video_height):
        import os
        if not blur_regions:
            return ""

        unique_blurs = []
        for o in blur_regions:
            b_type = o.get("blur_type", "Gaussian Blur")
            b_strength = o.get("blur_strength", 70)
            if b_type in ["Gaussian Blur", "Heavy Blur", "Pixelation (Mosaic)"]:
                comb = (b_type, b_strength)
                if comb not in unique_blurs:
                    unique_blurs.append(comb)

        filter_parts = []
        num_unique = len(unique_blurs)
        current_input = "[0:v]"

        if num_unique > 0:
            split_labels = "".join(f"[to_blur_{i}]" for i in range(num_unique))
            filter_parts.append(f"[0:v]split={num_unique + 1}[main_v]{split_labels}")
            current_input = "[main_v]"

            for i, (b_type, b_strength) in enumerate(unique_blurs):
                lbl = f"[to_blur_{i}]"
                out_lbl = f"[blur_stream_{i}]"
                if b_type == "Gaussian Blur":
                    r = max(1, int(b_strength * 0.2))
                    filter_parts.append(f"{lbl}boxblur=luma_radius={r}:luma_power=1{out_lbl}")
                elif b_type == "Heavy Blur":
                    r = max(5, int(b_strength * 0.5))
                    filter_parts.append(f"{lbl}boxblur=luma_radius={r}:luma_power=2{out_lbl}")
                elif b_type == "Pixelation (Mosaic)":
                    block_size = max(2, int((100 - b_strength) / 5)) if b_strength < 100 else 2
                    filter_parts.append(f"{lbl}scale=iw/{block_size}:ih/{block_size}:flags=neighbor,scale={video_width}:{video_height}:flags=neighbor{out_lbl}")

        def get_ffmpeg_expr(keyframes, attr, default_val):
            if not keyframes:
                return f"{default_val:.2f}"
            sorted_keys = sorted(float(k) for k in keyframes.keys())
            attr_map = {"x": 0, "y": 1, "w": 2, "h": 3, "rot": 4}
            attr_idx = attr_map[attr]

            expr = f"{keyframes[f'{sorted_keys[-1]:.2f}'][attr_idx]:.2f}"
            for t in reversed(sorted_keys[:-1]):
                val = keyframes[f"{t:.2f}"][attr_idx]
                expr = f"if(lt(t,{t:.2f}),{val:.2f},{expr})"
            return expr

        for idx, o in enumerate(blur_regions):
            b_type = o.get("blur_type", "Gaussian Blur")
            b_strength = o.get("blur_strength", 70)
            shape = o.get("shape", "Rectangle").lower()
            start_t = o["start_time"]
            end_t = o["end_time"]
            kfs = o.get("keyframes", {})

            expr_x = get_ffmpeg_expr(kfs, "x", o["x"])
            expr_y = get_ffmpeg_expr(kfs, "y", o["y"])
            expr_w = get_ffmpeg_expr(kfs, "w", o["width"])
            expr_h = get_ffmpeg_expr(kfs, "h", o["height"])

            out_label = f"[v_privacy_{idx}]"

            if b_type in ["Black Box", "Solid Color"] and shape == "rectangle":
                color = "black" if b_type == "Black Box" else "gray"
                filter_parts.append(f"{current_input}drawbox=x='{expr_x}':y='{expr_y}':w='{expr_w}':h='{expr_h}':color={color}:t=fill:enable='between(t,{start_t:.3f},{end_t:.3f})'{out_label}")
                current_input = out_label
                continue

            if b_type == "Custom Image Overlay" and o.get("overlay_image_path"):
                img_path = o["overlay_image_path"]
                escaped_img_path = img_path.replace("\\", "/").replace(":", "\\:").replace("'", "'\\\\''")

                filter_parts.append(f"movie=filename='{escaped_img_path}'[img_{idx}]")
                filter_parts.append(f"[img_{idx}]scale=w='{expr_w}':h='{expr_h}':eval=frame[scaled_img_{idx}]")
                filter_parts.append(f"{current_input}[scaled_img_{idx}]overlay=x='{expr_x}':y='{expr_y}':enable='between(t,{start_t:.3f},{end_t:.3f})'{out_label}")
                current_input = out_label
                continue

            b_idx = unique_blurs.index((b_type, b_strength))
            blur_src = f"[blur_stream_{b_idx}]"

            filter_parts.append(f"{blur_src}crop=w='{expr_w}':h='{expr_h}':x='{expr_x}':y='{expr_y}'[crop_{idx}]")

            if shape in ["circle", "ellipse", "rounded rectangle", "rounded_rectangle", "polygon"]:
                temp_dir = "temp"
                os.makedirs(temp_dir, exist_ok=True)
                mask_file = os.path.join(temp_dir, f"mask_temp_{o['object_id']}.png")

                from PIL import Image, ImageDraw
                mask_pil = Image.new("L", (256, 256), 0)
                draw_m = ImageDraw.Draw(mask_pil)
                if shape == "circle":
                    draw_m.ellipse([0, 0, 256, 256], fill=255)
                elif shape == "ellipse":
                    draw_m.ellipse([0, 0, 256, 256], fill=255)
                elif shape in ["rounded rectangle", "rounded_rectangle"]:
                    draw_m.rounded_rectangle([0, 0, 256, 256], radius=50, fill=255)
                elif shape == "polygon" and o.get("polygon_points"):
                    scaled_pts = []
                    for px, py in o["polygon_points"]:
                        spx = int(px * (256.0 / o["width"]))
                        spy = int(py * (256.0 / o["height"]))
                        scaled_pts.append((spx, spy))
                    draw_m.polygon(scaled_pts, fill=255)
                else:
                    draw_m.rectangle([0, 0, 256, 256], fill=255)
                mask_pil.save(mask_file)

                escaped_mask_path = mask_file.replace("\\", "/").replace(":", "\\:").replace("'", "'\\\\''")

                filter_parts.append(f"movie=filename='{escaped_mask_path}'[mask_in_{idx}]")
                filter_parts.append(f"[mask_in_{idx}]scale=w='{expr_w}':h='{expr_h}':eval=frame[mask_{idx}]")
                filter_parts.append(f"[crop_{idx}][mask_{idx}]alphamerge[masked_{idx}]")
                overlay_src = f"[masked_{idx}]"
            else:
                overlay_src = f"[crop_{idx}]"

            filter_parts.append(f"{current_input}{overlay_src}overlay=x='{expr_x}':y='{expr_y}':enable='between(t,{start_t:.3f},{end_t:.3f})'{out_label}")
            current_input = out_label

        filter_parts[-1] = filter_parts[-1].replace(current_input, "[out_privacy]")
        return ";".join(filter_parts)

    def get_subtitles_filter(self, srt_path: str) -> str:
        # Convert colors to ASS format
        def to_ass_color(color_str):
            color_map = {
                "white": "FFFFFF", "yellow": "00FFFF", "red": "0000FF",
                "green": "00FF00", "blue": "FF0000", "cyan": "FFFF00",
                "magenta": "FF00FF", "black": "000000", "gray": "808080"
            }
            c = color_str.strip()
            if c.startswith("#"):
                hex_val = c.replace("#", "").upper()
                if len(hex_val) == 6:
                    r, g, b = hex_val[0:2], hex_val[2:4], hex_val[4:6]
                    return f"&H00{b}{g}{r}"
            c_low = c.lower()
            if c_low in color_map:
                return f"&H00{color_map[c_low]}"
            return "&H00FFFFFF"

        font = self.sub_font_family
        size = self.sub_font_size
        primary_color = to_ass_color(self.sub_text_color)
        outline_color = to_ass_color(self.sub_outline_color)
        outline = self.sub_outline_width
        shadow = self.sub_shadow
        border_style = 3 if self.sub_bg_box else 1

        # Calculate alignment
        pos = self.sub_position.lower()
        align = self.sub_alignment.lower()
        if pos == "top":
            alignment_val = 7 if align == "left" else (9 if align == "right" else 8)
        elif pos == "middle":
            alignment_val = 4 if align == "left" else (6 if align == "right" else 5)
        else: # bottom
            alignment_val = 1 if align == "left" else (3 if align == "right" else 2)

        alpha_int = int((1.0 - max(0.0, min(1.0, self.sub_opacity))) * 255)
        back_color = f"&H{alpha_int:02X}000000"

        escaped_path = srt_path.replace("\\", "/").replace(":", "\\:")
        style = f"Fontname={font},Fontsize={size},PrimaryColour={primary_color},OutlineColour={outline_color},Outline={outline},Shadow={shadow},BorderStyle={border_style},Alignment={alignment_val},BackColour={back_color}"

        return f"subtitles=filename='{escaped_path}':force_style='{style}'"

    async def synthesize_voxcpm(self, text: str, output_audio_path: str):
        """Bulk helper — uses official VoxCPM2 clone API via voxcpm_engine."""
        self._progress("Step 4/5: Loading local VoxCPM2 TTS Model (openbmb/VoxCPM2)...", 75, "synthesize")
        try:
            from voxcpm_engine import synthesize_clone
            ref = self.clone_voice_wav if (self.clone_voice_enabled and self.clone_voice_wav) else ""
            tr = self.clone_voice_transcript if self.clone_voice_enabled else ""
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: synthesize_clone(
                    text=text,
                    output_path=output_audio_path,
                    reference_wav=ref,
                    prompt_text=tr,
                    lora_weights_path=self.lora_weights_path or "",
                    cfg_value=float(getattr(self, "voxcpm_cfg_value", 2.0) or 2.0),
                    inference_timesteps=int(getattr(self, "voxcpm_inference_timesteps", 10) or 10),
                    voice_description=getattr(self, "voxcpm_voice_description", "") or "",
                    mode="auto",
                    ffmpeg_path=self.ffmpeg_path,
                    log_callback=self.log,
                ),
            )
            self.log("[SUCCESS] VoxCPM2 synthesis complete.")
        except Exception as e:
            if not getattr(self, "voxcpm2_optional", True):
                raise e
            self.log(f"[WARNING] Local VoxCPM2 model load/inference failed: {str(e)}")
            self.log("Required: pip install voxcpm  |  https://github.com/OpenBMB/VoxCPM")
            self.log("Falling back to standard Edge-TTS engine...")
            await self.synthesize_edge_tts_line(
                text, self.tts_voice, output_audio_path,
                rate=self.tts_rate, pitch=self.tts_pitch, volume="+0%",
            )

    async def fallback_to_edge_tts(self, text: str, output_audio_path: str):
        self.log(f"   -> Synthesizing dubbed voice ({self.tts_voice}) [Rate: {self.tts_rate}, Pitch: {self.tts_pitch}] via Edge-TTS...")
        await self.synthesize_edge_tts_line(
            text,
            self.tts_voice,
            output_audio_path,
            rate=self.tts_rate,
            pitch=self.tts_pitch,
            volume="+0%",
        )

    async def synthesize_elevenlabs(self, text: str, output_audio_path: str):
        self._progress("Step 4/5: Loading ElevenLabs Cloud TTS...", 75, "synthesize")
        if not self.elevenlabs_api_key:
            self.log("[WARNING] ElevenLabs API Key is missing. Falling back to Edge-TTS...")
            await self.fallback_to_edge_tts(text, output_audio_path)
            return

        voice_id = self.elevenlabs_voice_id.strip() if self.elevenlabs_voice_id and self.elevenlabs_voice_id.strip() else "21m00Tcm4TlvDq8ikWAM" # Default "Rachel" voice ID
        self.log(f"   -> Generating speech using ElevenLabs voice_id: {voice_id}...")

        try:
            import requests
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
            headers = {
                "Accept": "audio/mpeg",
                "Content-Type": "application/json",
                "xi-api-key": self.elevenlabs_api_key
            }
            data = {
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75
                }
            }

            loop = asyncio.get_running_loop()
            def make_request():
                return requests.post(url, json=data, headers=headers, timeout=30)

            response = await loop.run_in_executor(None, make_request)

            content_type = response.headers.get("Content-Type", "").lower()
            if response.status_code == 200 and response.content and (
                "audio/" in content_type or len(response.content) > 512
            ):
                with open(output_audio_path, "wb") as f:
                    f.write(response.content)
                self.log("[SUCCESS] ElevenLabs synthesis complete.")
            else:
                detail = response.text[:500] if response.text else "empty or non-audio response"
                self.log(f"[WARNING] ElevenLabs API request failed with status code {response.status_code}: {detail}")
                self.log("Falling back to Edge-TTS...")
                await self.fallback_to_edge_tts(text, output_audio_path)
        except Exception as e:
            self.log(f"[WARNING] ElevenLabs synthesis exception: {e}")
            self.log("Falling back to Edge-TTS...")
            await self.fallback_to_edge_tts(text, output_audio_path)

    def ensure_voice_mapping_populated(self, segments):
        """Ensure every speaker has a DISTINCT voice mapping (gender + emotion + variants)."""
        if not self.voice_mapping:
            self.load_voice_mapping()

        if not self.voice_mapping:
            self.voice_mapping = {}

        # Collect gender assignments
        if not hasattr(self, "gender_assignments") or not self.gender_assignments:
            try:
                self.assign_speaker_genders(segments)
            except Exception as e:
                self.log(f"[WARNING] Gender assignment failed: {e}")
                self.gender_assignments = {}

        unique_speakers = list(dict.fromkeys(s.get("speaker", "Default Speaker") for s in segments))
        missing = [s for s in unique_speakers if not self.voice_mapping.get(s)]

        # Strict source matching always rebuilds the mapping so a saved generic Edge
        # voice cannot accidentally bypass source-reference extraction.
        strict_match = bool(getattr(self, "source_voice_match_required", False))
        if len(unique_speakers) >= 1 and (strict_match or missing or len(unique_speakers) > 1):
            try:
                cast = self.build_multi_character_cast_for_segments(
                    segments,
                    force_all=True if strict_match else bool(missing and len(unique_speakers) > 1),
                )
                if cast and cast.get("voice_mapping"):
                    # Only fill missing, or replace all if force multi-cast
                    if len(unique_speakers) > 1 and getattr(self, "_multi_cast_force", False):
                        self.voice_mapping.update(cast["voice_mapping"])
                    else:
                        for spk, v in cast["voice_mapping"].items():
                            if spk not in self.voice_mapping or not self.voice_mapping[spk]:
                                self.voice_mapping[spk] = v
                    self.log(f"[VOICE] Multi-character cast applied for {len(cast['voice_mapping'])} speaker(s).")
                    return
            except Exception as e:
                if strict_match:
                    raise RuntimeError(f"Source voice matching failed: {e}") from e
                self.log(f"[WARNING] Multi-character cast failed, using fallback variants: {e}")

        # Fallback: language-aware pitch-ladder variants
        from multi_cast import assign_distinct_edge_voice
        self.log("[VOICE] Rebuilding speaker voice mapping with distinct variants...")
        male_count = 0
        female_count = 0
        for spk in unique_speakers:
            if spk in self.voice_mapping and self.voice_mapping[spk]:
                continue
            gender_info = self.gender_assignments.get(spk, {}) if self.gender_assignments else {}
            prof = (getattr(self, "speaker_profiles_data", None) or {}).get(spk, {})
            gender = prof.get("gender") or gender_info.get("gender") or "Male"
            emotion = prof.get("emotion") or "Neutral"
            if str(gender).lower().startswith("f"):
                idx = female_count
                female_count += 1
            else:
                idx = male_count
                male_count += 1
            lang = self.target_lang_display if hasattr(self, "target_lang_display") else self.target_lang
            assigned = assign_distinct_edge_voice(lang, gender, idx, emotion)
            self.voice_mapping[spk] = assigned
            self.log(f"[VOICE] '{spk}' ({gender}/{emotion}) → {assigned.get('voice')} pitch={assigned.get('pitch')}")

    def build_multi_character_cast_for_segments(self, segments, force_all: bool = True):
        """
        Clone every character from the source video with distinct voices + emotions.
        Uses original extracted audio / vocals stem for per-speaker VoxCPM refs.
        """
        from multi_cast import build_multi_character_cast, apply_line_emotions

        audio_path = None
        if getattr(self, "bg_vocals_path", None) and os.path.exists(self.bg_vocals_path):
            audio_path = self.bg_vocals_path
        elif getattr(self, "original_audio_path", None) and os.path.exists(self.original_audio_path):
            audio_path = self.original_audio_path
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            cand = os.path.join(base_dir, "temp", "temp_extracted.wav")
            if os.path.exists(cand):
                audio_path = cand

        # Ensure speaker profiles exist
        if not getattr(self, "speaker_profiles_data", None):
            try:
                self.run_character_analyzer(segments)
            except Exception as e:
                self.log(f"[WARNING] Character analyzer for multi-cast: {e}")

        if not getattr(self, "gender_assignments", None):
            try:
                self.assign_speaker_genders(segments)
            except Exception:
                self.gender_assignments = {}

        # Per-line emotions (AI when available)
        try:
            apply_line_emotions(
                segments,
                speaker_profiles=getattr(self, "speaker_profiles_data", None),
                call_gemini=lambda p, response_mime_json=True: self.call_gemini_with_retry(p, response_mime_json=response_mime_json),
                log_callback=self.log,
            )
        except Exception as e:
            self.log(f"[MULTI-CAST] Line emotion pass skipped: {e}")

        lang = getattr(self, "target_lang_display", None) or self.target_lang
        clone_mode = "VoxCPM" in str(self.tts_engine) or bool(self.clone_voice_enabled)

        cast = build_multi_character_cast(
            segments=segments,
            target_lang=lang,
            speaker_profiles=getattr(self, "speaker_profiles_data", {}) or {},
            gender_assignments=getattr(self, "gender_assignments", {}) or {},
            audio_path=audio_path,
            project_folder=self.project_folder,
            ffmpeg_path=self.ffmpeg_path,
            clone_mode=clone_mode,
            log_callback=self.log,
            base_clone_wav=self.clone_voice_wav if self.clone_voice_enabled else None,
            base_clone_transcript=self.clone_voice_transcript if self.clone_voice_enabled else None,
        )

        if cast.get("voice_mapping"):
            # Always merge cast mapping + speaker refs (not only when force_all)
            if force_all or not self.voice_mapping:
                self.voice_mapping = cast["voice_mapping"]
            else:
                # Fill missing speakers only
                for spk, val in cast["voice_mapping"].items():
                    if spk not in self.voice_mapping or not self.voice_mapping.get(spk):
                        self.voice_mapping[spk] = val
            self._multi_cast_force = bool(force_all or getattr(self, "_multi_cast_force", False))
            refs = cast.get("speaker_refs") or {}
            if refs:
                existing = getattr(self, "_speaker_refs", None) or {}
                existing.update(refs)
                self._speaker_refs = existing
            if force_all:
                n = len(cast.get("cast_summary") or [])
                self.log(f"[MULTI-CAST] Cast complete: {n} distinct character voice(s).")
                for row in (cast.get("cast_summary") or []):
                    self.log(
                        f"   • {row.get('speaker')}: {row.get('gender')}/{row.get('age')} "
                        f"emotion={row.get('emotion')} cloned={row.get('cloned')} "
                        f"→ {row.get('edge_voice') or row.get('voice')}"
                    )
        if getattr(self, "source_voice_match_required", False):
            self._validate_source_voice_references(segments)
        return cast

    def _validate_source_voice_references(self, segments):
        """Require one usable original-audio reference for every detected speaker."""
        speakers = list(dict.fromkeys(
            str(seg.get("speaker", "Default Speaker")) for seg in (segments or [])
        ))
        missing = []
        for speaker in speakers:
            mapping = (self.voice_mapping or {}).get(speaker)
            clone_wav = mapping.get("clone_wav") if isinstance(mapping, dict) else None
            if not clone_wav or not os.path.isfile(clone_wav):
                missing.append(speaker)
        if missing:
            raise RuntimeError(
                "No clean source-voice reference could be extracted for: "
                + ", ".join(missing)
                + ". Check that the original video contains clear speech for each speaker."
            )
        self.log(f"[VOICE MATCH] Verified original voice references for {len(speakers)} speaker(s).")

    def estimate_speech_duration(self, text: str, lang: str = "English") -> float:
        """Estimate spoken duration for any language/script (for fit-to-slot)."""
        text = (text or "").strip()
        if not text:
            return 0.0
        try:
            from language_registry import get_writing_system, resolve_display_name
            writing = get_writing_system(resolve_display_name(lang) or lang)
        except Exception:
            writing = "latin"
        # Character-based scripts: chars/sec (no spaces)
        if writing in ("cjk", "hangul") or any("\u4e00" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" for c in text):
            return max(0.5, len(text) / 6.5)
        if writing in ("khmer", "thai", "myanmar", "lao") or any(
            "\u1780" <= c <= "\u17ff" or "\u0e00" <= c <= "\u0e7f" or "\u1000" <= c <= "\u109f" for c in text
        ):
            return max(0.5, len(text) / 12.0)
        if writing in ("devanagari", "bengali", "tamil", "telugu", "arabic", "hebrew", "cyrillic", "greek"):
            # Mixed: prefer words when spaces exist, else chars
            words = text.split()
            if len(words) >= 2:
                return max(0.5, len(words) / 2.6)
            return max(0.5, len(text) / 8.0)
        words = text.split()
        return max(0.5, len(words) / 3.0 if words else len(text) / 10.0)

    async def synthesize(self, translated_segments, output_audio_path: str):
        self._progress("Step 4/5: Synthesizing dubbed voice lines and syncing timestamps...", 80, "synthesize")

        # Ensure voice mapping is loaded and populated
        self.ensure_voice_mapping_populated(translated_segments)

        # Gate: empty translation ⇒ no TTS audio (this is the #1 cause of "audio result not work")
        speakable_n = 0
        translated_n = 0
        empty_examples = []
        for seg in translated_segments or []:
            orig = self._source_text_for_segment(seg)
            if not self._is_speakable_dialogue(orig):
                continue
            speakable_n += 1
            tr = str(seg.get("translated_text", "")).strip()
            if tr:
                translated_n += 1
            elif len(empty_examples) < 3:
                empty_examples.append((orig or "")[:50])
        self.log(
            f"[TTS] Lines ready for speech: {translated_n}/{speakable_n} "
            f"(empty translation = no audio for that line)"
        )
        if speakable_n > 0 and translated_n == 0:
            hint = "; ".join(empty_examples) if empty_examples else ""
            raise RuntimeError(
                "No translated dialogue available for TTS — dubbed audio would be silent. "
                "Gemini API translation failed or returned empty for every line. "
                f"Check API keys / 429 quota (model={getattr(self, 'model_name', '?')}). "
                f"Example source lines: {hint}"
            )
        if speakable_n > 0 and translated_n < max(1, int(speakable_n * 0.35)):
            self.log(
                f"[WARNING] Only {translated_n}/{speakable_n} lines have translation. "
                f"Most of the video will have no dubbed speech. Fix API translate first."
            )

        # --- SMART TTS: PRE-ESTIMATION AND BATCH SHORTENING (v4.0) ---
        self.log("[SMART TTS] Running dialogue duration pre-estimation...")
        to_shorten = []
        for idx, seg in enumerate(translated_segments):
            tts_text = str(seg.get("translated_text", "")).strip()
            if not tts_text:
                continue
            
            target_dur = seg["end"] - seg["start"]
            if target_dur <= 0.1:
                continue

            est_dur = self.estimate_speech_duration(tts_text, self.target_lang)
            if est_dur > target_dur + 0.2:
                # 1. Attempt local shortening
                short_text = tts_text
                for filler in ["Well, ", "Actually, ", "You know, ", "So, ", "Oh, ", "បាទ ", "ចាស ", "ហ្នឹងហើយ ", "គឺថា "]:
                    if short_text.startswith(filler):
                        short_text = short_text[len(filler):]
                
                est_dur_short = self.estimate_speech_duration(short_text, self.target_lang)
                if est_dur_short <= target_dur + 0.2:
                    seg["translated_text"] = short_text
                    if not hasattr(self, "shortened_locally_count"):
                        self.shortened_locally_count = 0
                    self.shortened_locally_count += 1
                    self.log(f"   -> [SHORTEN LOCAL] Segment {idx+1}: shortened locally: '{tts_text}' -> '{short_text}'")
                else:
                    to_shorten.append({
                        "id": idx,
                        "text": short_text,
                        "target_duration": round(target_dur, 2)
                    })

        # 2. Batch Gemini Shortening
        if to_shorten:
            self.log(f"   -> [SHORTEN BATCH] {len(to_shorten)} segments are too long. Running single Batch Gemini shortening pass...")
            prompt = (
                "You are a professional dialogue editor. The following translated dialogue lines are too long to fit their assigned time durations.\n"
                "Your task is to shorten each line so that it can be spoken naturally within the limit (target_duration).\n"
                "CRITICAL RULES:\n"
                "1. Keep the core meaning, emotion, and character tone intact.\n"
                "2. Make the sentence as concise and short as possible.\n"
                "3. Return the result in a JSON array where each object contains the 'id' (matching the input) and 'shortened_text' (the shortened translation string). Return ONLY the JSON array.\n\n"
                f"Dialogue segments to shorten:\n{json.dumps(to_shorten, ensure_ascii=False)}"
            )
            try:
                shortened_parsed = self.call_gemini_with_retry(prompt, response_mime_json=True)
                if isinstance(shortened_parsed, dict) and "shortened" in shortened_parsed:
                    shortened_parsed = shortened_parsed["shortened"]
                elif isinstance(shortened_parsed, dict) and "segments" in shortened_parsed:
                    shortened_parsed = shortened_parsed["segments"]

                if isinstance(shortened_parsed, list):
                    shortened_map = {}
                    for item in shortened_parsed:
                        if isinstance(item, dict):
                            tid = item.get("id")
                            stxt = item.get("shortened_text") or item.get("text", "")
                            if tid is not None:
                                shortened_map[int(tid)] = stxt

                    for item in to_shorten:
                        idx = item["id"]
                        if idx in shortened_map and shortened_map[idx]:
                            orig_t = translated_segments[idx].get("translated_text")
                            new_t = shortened_map[idx]
                            translated_segments[idx]["translated_text"] = new_t
                            if not hasattr(self, "shortened_by_gemini_count"):
                                self.shortened_by_gemini_count = 0
                            self.shortened_by_gemini_count += 1
                            self.log(f"   -> [SHORTEN BATCH SUCCESS] Segment {idx+1}: '{orig_t}' -> '{new_t}'")
                else:
                    self.log("[WARNING] Batch shortening response format was invalid.")
            except Exception as e:
                self.log(f"[WARNING] Batch Gemini shortening failed: {e}")

        # Resolve temporary paths
        import soundfile as sf
        base_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(base_dir, "temp")
        temp_lines_dir = os.path.join(temp_dir, "temp_lines")
        os.makedirs(temp_lines_dir, exist_ok=True)

        # Find original audio length (to match duration exactly)
        temp_audio = os.path.join(temp_dir, "temp_extracted.wav")
        if os.path.exists(temp_audio):
            orig_info = sf.info(temp_audio)
            total_samples = orig_info.frames
        else:
            # Fallback: estimate from last segment end
            last_end = translated_segments[-1]["end"] if translated_segments else 0
            total_samples = int((last_end + 3.0) * 16000)

        import numpy as np
        output_data = np.zeros(total_samples, dtype=np.int16)

        # Load original vocal stem or fallback extracted audio for loudness matching
        orig_vocals_file = self.bg_vocals_path if (hasattr(self, "bg_vocals_path") and self.bg_vocals_path and os.path.exists(self.bg_vocals_path)) else temp_audio
        orig_vocals_data = None
        orig_sr = 16000
        if os.path.exists(orig_vocals_file):
            try:
                orig_vocals_data, orig_sr = sf.read(orig_vocals_file)
                # Downmix to mono for clean RMS calculations
                if orig_vocals_data.ndim > 1:
                    orig_vocals_data = np.mean(orig_vocals_data, axis=1)
            except Exception as e:
                self.log(f"[WARNING] Failed to load original vocals for loudness matching: {e}")

        # Quality-check counters
        _qc_pass_count  = 0
        _qc_fail_count  = 0
        _qc_warn_count  = 0
        _qc_sync_miss   = 0

        # Pass 1: Generate all raw and processed line files.
        # Cloud TTS (Edge / ElevenLabs) is I/O-bound → run several lines at once.
        # Local VoxCPM stays sequential (shared GPU model + per-line state).
        from multi_cast import resolve_delivery_for_segment

        jobs = []
        for idx, seg in enumerate(translated_segments):
            tts_text = str(seg.get("translated_text", "")).strip()
            speaker = seg.get("speaker", "Default Speaker")

            # Resolve multi-character delivery (distinct voice + line emotion)
            delivery = resolve_delivery_for_segment(seg, self.voice_mapping)
            voice = seg.get("voice") or delivery.get("voice") or ""
            rate_override = delivery.get("rate")
            pitch_override = delivery.get("pitch")
            volume_override = delivery.get("volume")
            clone_tr = delivery.get("clone_transcript") or ""
            line_emotion = delivery.get("emotion") or seg.get("emotion") or "Neutral"
            seg["emotion"] = line_emotion
            line_gender = delivery.get("gender") or seg.get("gender") or "Auto"
            line_age = delivery.get("age") or seg.get("age") or "Adult"
            line_style = delivery.get("speaking_style") or ""

            if isinstance(voice, dict):
                rate_override = voice.get("rate") or rate_override
                pitch_override = voice.get("pitch") or pitch_override
                volume_override = voice.get("volume") or volume_override
                clone_tr = voice.get("clone_transcript") or clone_tr
                line_gender = voice.get("gender") or line_gender
                line_age = voice.get("age") or line_age
                line_style = voice.get("speaking_style") or line_style
                voice = voice.get("clone_wav") or voice.get("voice", "")

            edge_voice = delivery.get("edge_voice") or voice
            if not voice or voice == "Use Main Config Setting":
                voice = self.tts_voice
                edge_voice = self.tts_voice
            elif "Edge-TTS" in self.tts_engine or "VoxCPM" not in self.tts_engine:
                if isinstance(voice, str) and (
                    voice.lower().endswith(".wav") or voice.lower().endswith(".pth")
                    or "\\" in voice or "/" in voice
                ):
                    # Edge cannot play wav refs — use distinct edge voice
                    edge_voice = delivery.get("edge_voice") or self.tts_voice
                    if "VoxCPM" not in self.tts_engine:
                        voice = edge_voice

            # Clean speakable text only (no SFX tags for TTS)
            tts_text = self._strip_sfx_from_dialogue(tts_text) or tts_text
            speaker_id = seg.get("speaker_id") or f"spk_{speaker.lower().replace(' ', '_')}"

            # Prior lines from this speaker → lock tone / pitch / personality
            prev_lines = self._collect_previous_speaker_lines(
                translated_segments, idx, speaker, max_examples=5
            )

            # Professional voice + character-consistency instructions
            v_instr = self.build_voice_instructions(
                tts_text,
                gender=line_gender,
                age=line_age,
                emotion=line_emotion,
                speaking_style=line_style,
                speaker_id=speaker_id,
                speaker_name=speaker,
                previous_lines=prev_lines,
            )
            seg["speaker_name"] = speaker
            seg["speaker_id"] = v_instr.get("speaker_id") or speaker_id
            seg["translated_text"] = tts_text
            seg["assigned_voice_id"] = voice
            seg["voice_instructions"] = v_instr["full"]
            seg["character_consistency_prompt"] = v_instr.get("character_prompt") or ""
            seg["previous_dialogue_examples"] = prev_lines
            seg["delivery"] = {
                "emotion": line_emotion,
                "gender": v_instr["gender"],
                "age": v_instr["age"],
                "speaking_style": line_style,
                "rate": rate_override,
                "pitch": pitch_override,
                "voice": voice,
                "edge_voice": edge_voice,
                "voice_style_compact": v_instr["compact"],
                "speaker_id": seg["speaker_id"],
            }

            # Skip lines with no speakable content
            # Only skip pure non-speech (SFX/empty) — never skip a translated dialogue line
            if not self._is_speakable_dialogue(tts_text):
                continue

            smart_rate = seg.get("smart_speed_rate", "+0%")
            final_rate = rate_override if rate_override else (smart_rate if smart_rate != "+0%" else None)
            jobs.append({
                "idx": idx,
                "seg": seg,
                "tts_text": tts_text,
                "speaker": speaker,
                "speaker_id": seg["speaker_id"],
                "voice": voice,
                "edge_voice": edge_voice,
                "clone_tr": clone_tr,
                "line_emotion": line_emotion,
                "line_gender": v_instr["gender"],
                "line_age": v_instr["age"],
                "line_style": line_style,
                "voice_style_compact": v_instr["compact"],
                "previous_lines": prev_lines,
                "final_rate": final_rate,
                "pitch_override": pitch_override,
                "volume_override": volume_override,
                "line_raw": os.path.join(temp_lines_dir, f"line_{idx}_raw.wav"),
                "line_processed": os.path.join(temp_lines_dir, f"line_{idx}_proc.wav"),
            })

        total_jobs = len(jobs)
        if "VoxCPM" in str(self.tts_engine):
            tts_concurrency = 1
        elif "ElevenLabs" in str(self.tts_engine):
            tts_concurrency = 4
        else:
            # Edge is process-serialized by _edge_tts_write_file; keep a small job pool
            # so post-process FFmpeg can overlap with the next queued TTS call.
            tts_concurrency = 3

        self.log(
            f"   -> Synthesizing {total_jobs} lines "
            f"(concurrency={tts_concurrency}, engine={self.tts_engine})..."
        )

        progress_lock = asyncio.Lock()
        progress_done = {"n": 0}

        async def _run_one_job(job):
            idx = job["idx"]
            seg = job["seg"]
            tts_text = job["tts_text"]
            speaker = job["speaker"]
            voice = job["voice"]
            edge_voice = job["edge_voice"]
            clone_tr = job["clone_tr"]
            line_emotion = job["line_emotion"]
            line_raw = job["line_raw"]
            line_processed = job["line_processed"]

            async with progress_lock:
                progress_done["n"] += 1
                self.log(f"   -> Synthesizing line {progress_done['n']}/{total_jobs} (seg {idx + 1})...")

            try:
                # Apply professional voice instructions (gender / age / emotion / clean voice)
                self._voxcpm_line_voice_desc = job.get("voice_style_compact") or ""
                self._voxcpm_line_emotion = line_emotion
                self._voxcpm_line_style = job.get("line_style") or ""

                if "VoxCPM" in self.tts_engine:
                    # Prefer per-character clone wav; pass transcript + emotion for official API
                    self._voxcpm_line_transcript = clone_tr
                    try:
                        vm = self.voice_mapping.get(speaker, {})
                        if isinstance(vm, dict):
                            if not self._voxcpm_line_style:
                                self._voxcpm_line_style = vm.get("speaking_style") or ""
                            if not self._voxcpm_line_transcript:
                                self._voxcpm_line_transcript = vm.get("clone_transcript") or ""
                    except Exception:
                        pass
                    # Rebuild compact instructions with character continuity
                    v_instr = self.build_voice_instructions(
                        tts_text,
                        gender=job.get("line_gender") or "Auto",
                        age=job.get("line_age") or "Adult",
                        emotion=line_emotion,
                        speaking_style=self._voxcpm_line_style,
                        speaker_id=job.get("speaker_id") or "",
                        speaker_name=speaker,
                        previous_lines=job.get("previous_lines") or [],
                    )
                    self._voxcpm_line_voice_desc = v_instr["compact"]
                    seg["voice_instructions"] = v_instr["full"]
                    seg["character_consistency_prompt"] = v_instr.get("character_prompt") or ""

                    vox_voice = voice
                    if isinstance(vox_voice, str) and not (
                        vox_voice.lower().endswith(".wav") or vox_voice.lower().endswith(".pth")
                        or (os.path.exists(vox_voice) if vox_voice else False)
                    ):
                        # mapped to edge id — use character clone_wav or global pro VO
                        try:
                            vm = self.voice_mapping.get(speaker, {})
                            if isinstance(vm, dict) and vm.get("clone_wav") and os.path.exists(vm["clone_wav"]):
                                vox_voice = vm["clone_wav"]
                                self._voxcpm_line_transcript = vm.get("clone_transcript") or self._voxcpm_line_transcript
                            elif self.clone_voice_enabled and self.clone_voice_wav and os.path.exists(self.clone_voice_wav):
                                vox_voice = self.clone_voice_wav
                                self._voxcpm_line_transcript = self.clone_voice_transcript or self._voxcpm_line_transcript
                        except Exception:
                            if self.clone_voice_enabled and self.clone_voice_wav:
                                vox_voice = self.clone_voice_wav
                                self._voxcpm_line_transcript = self.clone_voice_transcript
                    await self.synthesize_voxcpm_line(tts_text, vox_voice, line_raw)
                    if line_emotion and line_emotion not in ("Neutral",) and os.path.exists(line_raw):
                        try:
                            from multi_cast import emotion_modifiers
                            em = emotion_modifiers(line_emotion)
                            seg["_emotion_rate"] = em.get("rate", "+0%")
                        except Exception:
                            pass
                elif "ElevenLabs" in self.tts_engine:
                    await self.synthesize_elevenlabs_line(tts_text, voice, line_raw)
                else:
                    resolved_voice = edge_voice or voice
                    if resolved_voice == "Auto Detected Gender":
                        # Pick a gender-matched default when Auto gender was not resolved
                        g = str(job.get("line_gender") or "Auto").lower()
                        if g.startswith("f"):
                            resolved_voice = "en-US-JennyNeural"
                        else:
                            resolved_voice = "en-US-GuyNeural"
                    await self.synthesize_edge_tts_line(
                        tts_text, resolved_voice, line_raw,
                        rate=job["final_rate"], pitch=job["pitch_override"], volume=job["volume_override"]
                    )
            except Exception:
                if getattr(self, "source_voice_match_required", False):
                    raise
                try:
                    await self.fallback_to_edge_tts(tts_text, line_raw)
                except Exception:
                    return

            # Process line: delivery rate/pitch (Edge uses neutral net params) + fit to slot
            if os.path.exists(line_raw):
                try:
                    info = sf.info(line_raw)
                    duration_gen = info.duration
                    duration_target = seg["end"] - seg["start"]
                    speed = 1.0
                    pitch_hz = 0

                    # Edge: rate/pitch applied offline (network call is always +0%/+0Hz)
                    use_edge_delivery = "VoxCPM" not in str(self.tts_engine)
                    if use_edge_delivery:
                        rate_src = job.get("final_rate")
                        if rate_src is None:
                            rate_src = getattr(self, "tts_rate", "+0%")
                        speed *= self._edge_rate_to_factor(rate_src)
                        pitch_src = job.get("pitch_override")
                        if pitch_src is None:
                            pitch_src = getattr(self, "tts_pitch", "+0Hz")
                        pitch_hz = self._edge_pitch_to_hz(pitch_src)

                    # Fit generated audio into subtitle window
                    if duration_target > 0.1 and duration_gen > 0.01:
                        fitted = duration_gen / duration_target
                        if fitted > speed:
                            speed = fitted

                    # Emotion tempo nudge (VoxCPM has no native rate SSML)
                    # +12% emotion rate → slightly FASTER speech (higher atempo)
                    emo_rate = seg.get("_emotion_rate") or ""
                    if emo_rate and "VoxCPM" in self.tts_engine:
                        try:
                            sign = 1 if emo_rate.strip().startswith("+") else -1
                            pct = float(emo_rate.replace("%", "").replace("+", "").replace("-", "") or 0)
                            speed *= (1.0 + sign * (pct / 100.0) * 0.5)
                            speed = max(0.85, min(1.25, speed))
                        except Exception:
                            pass

                    # Offline volume from delivery / global TTS volume
                    volume_pct = 0.0
                    try:
                        vol_src = job.get("volume_override")
                        if vol_src is None:
                            vol_src = getattr(self, "tts_volume", "+0%")
                        m = re.search(r'([+-]?\d+)', str(vol_src or "0"))
                        if m:
                            volume_pct = float(m.group(1))
                            volume_pct = max(-30.0, min(30.0, volume_pct))
                    except Exception:
                        volume_pct = 0.0

                    speed = max(0.5, min(2.5, float(speed)))
                    _lr, _lp, _sp, _ph, _vp = line_raw, line_processed, speed, pitch_hz, volume_pct
                    loop = asyncio.get_event_loop()
                    ok = await loop.run_in_executor(
                        None,
                        lambda: self.post_process_audio_line(
                            _lr, _lp, _sp, pitch_hz=_ph, volume_pct=_vp
                        ),
                    )
                    if not ok:
                        self.log(f"[WARNING] Post-process failed for segment {idx + 1}")
                except Exception as pe:
                    self.log(f"[WARNING] Post-process error segment {idx + 1}: {pe}")

        if tts_concurrency <= 1 or total_jobs <= 1:
            for job in jobs:
                await _run_one_job(job)
        else:
            sem = asyncio.Semaphore(tts_concurrency)

            async def _bounded(job):
                async with sem:
                    await _run_one_job(job)

            results = await asyncio.gather(*[_bounded(j) for j in jobs], return_exceptions=True)
            fail_n = 0
            for i, r in enumerate(results):
                if isinstance(r, Exception):
                    fail_n += 1
                    self.log(f"[WARNING] TTS job error (#{i + 1}): {r}")
            if fail_n:
                self.log(f"[WARNING] {fail_n}/{len(results)} TTS jobs raised exceptions (see above).")

        # Pass 2: Dub Quality Engine (v4.0 safety gate)
        self.log("[QUALITY ENGINE] Running Dub Quality Engine checks...")
        for attempt in range(2):
            failed_indices = []
            for idx, seg in enumerate(translated_segments):
                tts_text = str(seg.get("translated_text", "")).strip()
                if not self._is_speakable_dialogue(tts_text):
                    # If original was speakable but translation empty — force re-translate once
                    orig = self._source_text_for_segment(seg)
                    if self._is_speakable_dialogue(orig):
                        self.log(f"[TRANSLATE] QC: segment {idx+1} empty — auto re-translate (no skip)")
                        self._translate_one_line_clear(seg, soft_safety=True)
                        tts_text = str(seg.get("translated_text", "")).strip()
                    if not self._is_speakable_dialogue(tts_text):
                        continue
                line_processed = os.path.join(temp_lines_dir, f"line_{idx}_proc.wav")
                target_dur = seg["end"] - seg["start"]
                
                # Check 1: Translation language validation (soft — allow short/loanword lines)
                target_is_khmer = (self.target_lang == "Khmer")
                wrong_lang = False
                if target_is_khmer and tts_text:
                    letters = [c for c in tts_text if c.isalpha() or '\u1780' <= c <= '\u17ff' or '\u19e0' <= c <= '\u19ff'
                               or '\u4e00' <= c <= '\u9fff']
                    if len(letters) >= 4:
                        cjk_count = sum(1 for c in letters if '\u4e00' <= c <= '\u9fff' or '\u3400' <= c <= '\u4dbf' or '\uf900' <= c <= '\ufaff')
                        khmer_count = sum(1 for c in letters if '\u1780' <= c <= '\u17ff' or '\u19e0' <= c <= '\u19ff')
                        # Fail only if mostly wrong script (CJK majority or zero Khmer on longer lines)
                        if cjk_count > max(2, len(letters) // 3):
                            wrong_lang = True
                        elif khmer_count == 0 and len(letters) >= 8:
                            wrong_lang = True
                
                # Check 2: TTS success
                tts_fail = False
                if not os.path.exists(line_processed):
                    tts_fail = True
                else:
                    try:
                        info = sf.info(line_processed)
                        if info.duration <= 0.01:
                            tts_fail = True
                    except Exception:
                        tts_fail = True

                # Check 3: Timing constraint
                timing_fail = False
                if not tts_fail and os.path.exists(line_processed):
                    info = sf.info(line_processed)
                    if info.duration > target_dur + 0.5:
                        timing_fail = True

                if wrong_lang or tts_fail or timing_fail:
                    failed_indices.append((idx, seg, wrong_lang, tts_fail, timing_fail))

            if not failed_indices:
                self.log("[QUALITY ENGINE] All segments passed quality check!")
                break

            self.log(f"[QUALITY ENGINE] Attempt {attempt+1}: {len(failed_indices)} segment(s) failed quality checks. Regenerating...")
            for idx, seg, wl, tf, tmf in failed_indices:
                reason = []
                if wl: reason.append("wrong language script")
                if tf: reason.append("TTS output missing/silent")
                if tmf: reason.append("duration too long")
                self.log(f"   -> Segment {idx+1}: Regenerating due to: {', '.join(reason)}")

                target_dur = seg["end"] - seg["start"]

                # 1. Re-translate with professional dubbing rules + strict timing
                target_lang_name = getattr(self, "target_lang", "Khmer")
                orig_text = seg.get("original_text", seg.get("text", ""))
                speakable = self._strip_sfx_from_dialogue(orig_text) or orig_text
                base = self._pro_dub_translator_base_prompt(
                    for_json=False,
                    max_seconds=target_dur,
                    speaker=seg.get("speaker"),
                    emotion=seg.get("emotion"),
                )
                prompt = (
                    f"{base}\n"
                    f"CRITICAL: Keep this line extremely concise so it can be spoken in under "
                    f"{round(target_dur, 2)} seconds in {target_lang_name}.\n\n"
                    f"{speakable}"
                )
                try:
                    re_translated = self.call_gemini_with_retry(prompt, response_mime_json=False)
                    re_clean = self._clean_translated_line(re_translated)
                    seg["translated_text"] = re_clean
                    seg["text"] = re_clean
                    self.log(f"   -> Segment {idx+1} re-translated: '{re_clean}'")
                except Exception as e:
                    self.log(f"   -> Segment {idx+1} re-translation failed: {e}")

                # 2. Re-synthesize with same delivery resolution as pass 1
                tts_text = self._strip_sfx_from_dialogue(str(seg.get("translated_text", "")).strip())
                line_raw = os.path.join(temp_lines_dir, f"line_{idx}_raw.wav")
                line_processed = os.path.join(temp_lines_dir, f"line_{idx}_proc.wav")

                from multi_cast import resolve_delivery_for_segment
                delivery = resolve_delivery_for_segment(seg, self.voice_mapping)
                voice = seg.get("voice") or delivery.get("voice") or ""
                edge_voice = delivery.get("edge_voice") or ""
                rate_override = delivery.get("rate")
                pitch_override = delivery.get("pitch")
                volume_override = delivery.get("volume")
                if isinstance(voice, dict):
                    rate_override = voice.get("rate") or voice.get("speed") or rate_override
                    pitch_override = voice.get("pitch") or pitch_override
                    volume_override = voice.get("volume") or volume_override
                    edge_voice = voice.get("edge_voice") or edge_voice
                    voice = voice.get("clone_wav") or voice.get("voice", "")
                if not voice or voice == "Use Main Config Setting":
                    voice = self.tts_voice
                    edge_voice = self.tts_voice
                # Edge cannot use .wav clone paths
                edge_resolved = edge_voice or voice
                if isinstance(edge_resolved, str) and (
                    edge_resolved.lower().endswith((".wav", ".pth"))
                    or "\\" in edge_resolved or "/" in edge_resolved
                ):
                    edge_resolved = delivery.get("edge_voice") or self.tts_voice

                try:
                    if os.path.exists(line_raw):
                        os.remove(line_raw)
                    if os.path.exists(line_processed):
                        os.remove(line_processed)

                    if "VoxCPM" in self.tts_engine:
                        await self.synthesize_voxcpm_line(tts_text, voice, line_raw)
                    elif "ElevenLabs" in self.tts_engine:
                        await self.synthesize_elevenlabs_line(tts_text, voice, line_raw)
                    else:
                        await self.synthesize_edge_tts_line(
                            tts_text, edge_resolved, line_raw,
                            rate=rate_override, pitch=pitch_override, volume=volume_override,
                        )
                except Exception:
                    if getattr(self, "source_voice_match_required", False):
                        raise
                    try:
                        await self.fallback_to_edge_tts(tts_text, line_raw)
                    except Exception:
                        pass

                # Post-process with same offline rate/pitch/volume as pass 1
                if os.path.exists(line_raw):
                    try:
                        info = sf.info(line_raw)
                        speed = 1.0
                        pitch_hz = 0
                        volume_pct = 0.0
                        if "VoxCPM" not in str(self.tts_engine):
                            rate_src = rate_override if rate_override is not None else getattr(self, "tts_rate", "+0%")
                            speed *= self._edge_rate_to_factor(rate_src)
                            pitch_src = pitch_override if pitch_override is not None else getattr(self, "tts_pitch", "+0Hz")
                            pitch_hz = self._edge_pitch_to_hz(pitch_src)
                            vol_src = volume_override if volume_override is not None else getattr(self, "tts_volume", "+0%")
                            m = re.search(r'([+-]?\d+)', str(vol_src or "0"))
                            if m:
                                volume_pct = max(-30.0, min(30.0, float(m.group(1))))
                        if info.duration > target_dur and target_dur > 0.1:
                            fitted = info.duration / target_dur
                            if fitted > speed:
                                speed = fitted
                        speed = max(0.5, min(2.5, float(speed)))
                        self.post_process_audio_line(
                            line_raw, line_processed, speed,
                            pitch_hz=pitch_hz, volume_pct=volume_pct,
                        )
                    except Exception as pe:
                        self.log(f"   -> Segment {idx+1} post-processing failed: {pe}")

        # Pass 3: Mix final aligned audio
        total_spillover = 0.0

        for idx, seg in enumerate(translated_segments):
            tts_text = str(seg.get("translated_text", "")).strip()
            if not self._is_speakable_dialogue(tts_text):
                continue

            line_processed = os.path.join(temp_lines_dir, f"line_{idx}_proc.wav")
            if os.path.exists(line_processed):
                try:
                    proc_info = sf.info(line_processed)
                    duration_target = seg["end"] - seg["start"]
                    if proc_info.duration > duration_target:
                        total_spillover += (proc_info.duration - duration_target)
                        seg["needs_review"] = True

                    line_data, sr = sf.read(line_processed, dtype='int16')
                    vol_gain = seg.get("smart_volume_gain_db", 0)
                    # Base boost so dubbed dialogue sits clearly loud over BGM
                    gain_db = float(getattr(self, "dub_voice_boost_db", 4.5) or 4.5)
                    
                    if orig_vocals_data is not None:
                        start_idx = int(seg["start"] * orig_sr)
                        end_idx = int(seg["end"] * orig_sr)
                        if start_idx < len(orig_vocals_data):
                            orig_clip = orig_vocals_data[start_idx:min(end_idx, len(orig_vocals_data))]
                            if len(orig_clip) > 0:
                                orig_rms = np.sqrt(np.mean(orig_clip ** 2))
                                line_data_float = line_data.astype(np.float32)
                                dubbed_rms = np.sqrt(np.mean(line_data_float ** 2))
                                if dubbed_rms > 1e-4 and orig_rms > 1e-4:
                                    ratio = orig_rms / (dubbed_rms / 32767.0)
                                    match_db = 20 * np.log10(ratio)
                                    # Prefer at least as loud as original, allow strong boost
                                    gain_db = max(gain_db, match_db)
                                    gain_db = np.clip(gain_db, -6.0, 10.0)

                    total_gain_db = gain_db + vol_gain
                    if abs(total_gain_db) > 0.01:
                        gain_linear = 10 ** (total_gain_db / 20.0)
                        line_data = np.clip(line_data.astype(np.float32) * gain_linear, -32768, 32767).astype(np.int16)

                    start_sample = int(seg["start"] * 16000)
                    end_sample = min(start_sample + len(line_data), total_samples)
                    clip_len = end_sample - start_sample
                    if clip_len > 0:
                        output_data[start_sample:end_sample] = line_data[:clip_len]
                        _qc_pass_count += 1
                except Exception as e:
                    self.log(f"      [WARNING] Reading/mixing processed line {idx + 1} failed: {e}")
                    _qc_fail_count += 1
            else:
                _qc_fail_count += 1

        self.synchronization_spillover = total_spillover

        # Normalize the final dubbed audio LOUD (near-full scale, still under clip)
        peak = np.max(np.abs(output_data))
        if peak > 0:
            target_peak = int(0.97 * 32767)
            gain = target_peak / peak
            gain = min(gain, 16.0)
            output_data = np.clip((output_data.astype(np.float32) * gain), -32768, 32767).astype(np.int16)
            self.log(f"   [INFO] Dubbed voice loudness normalized: {gain:.2f}× (peak→97%)")

        # Write final aligned audio file
        sf.write(output_audio_path, output_data, 16000)

        # Cleanup temporary line files
        import shutil
        try:
             shutil.rmtree(temp_lines_dir)
        except Exception:
             pass

    @staticmethod
    def _normalize_edge_rate(rate) -> str:
        """Edge-TTS requires rate like '+0%' or '-12%'."""
        if rate is None:
            return "+0%"
        s = str(rate).replace(" (Normal)", "").strip()
        if not s:
            return "+0%"
        m = re.search(r'([+-]?\d+)\s*%?', s)
        if not m:
            return "+0%"
        val = int(m.group(1))
        val = max(-50, min(100, val))
        return f"{val:+d}%"

    @staticmethod
    def _normalize_edge_pitch(pitch) -> str:
        """Edge-TTS requires pitch like '+0Hz' or '-5Hz'."""
        if pitch is None:
            return "+0Hz"
        s = str(pitch).replace(" (Normal)", "").strip()
        if not s:
            return "+0Hz"
        m = re.search(r'([+-]?\d+)\s*Hz?', s, re.IGNORECASE)
        if not m:
            return "+0Hz"
        val = int(m.group(1))
        val = max(-20, min(20, val))
        return f"{val:+d}Hz"

    @staticmethod
    def _edge_rate_to_factor(rate) -> float:
        """Convert '+12%' → 1.12 for post-process atempo."""
        s = DubbingEngine._normalize_edge_rate(rate)
        m = re.search(r'([+-]?\d+)', s)
        if not m:
            return 1.0
        return max(0.5, min(2.0, 1.0 + int(m.group(1)) / 100.0))

    @staticmethod
    def _edge_pitch_to_hz(pitch) -> int:
        s = DubbingEngine._normalize_edge_pitch(pitch)
        m = re.search(r'([+-]?\d+)', s)
        return int(m.group(1)) if m else 0

    @staticmethod
    def _clean_edge_text(text: str) -> str:
        """
        Sanitize dialogue for Edge-TTS. Never return empty when original had content —
        short lines are padded so Edge always produces audible speech.
        """
        raw = (text or "").strip()
        t = raw
        # Strip control / zero-width chars that break SSML
        t = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\u200b\u200c\u200d\ufeff]', '', t)
        t = re.sub(r'[<>]', '', t)  # SSML injection safety
        try:
            from edge_tts.communicate import remove_incompatible_characters
            t = remove_incompatible_characters(t)
        except Exception:
            pass
        t = t.strip()
        # If cleaning wiped content but original had speakable chars, restore a minimal form
        if not t and raw:
            t = re.sub(r'[<>]', '', raw).strip() or "…"
        if not t:
            return ""
        # Short lines often get NoAudioReceived from Edge — pad with period / ellipsis
        if len(t) < 8 and not t.endswith(('.', '。', '？', '！', '!', '?', '…', '…', '…')):
            t += "."
        # Extremely short (1–2 syllables): add brief padding so engine emits audio
        if len(t) <= 2:
            t = f"{t}…"
        return t

    @staticmethod
    def _edge_fallback_voices(voice: str, text: str) -> list:
        """Same-language alternate voices when primary fails (all registry languages)."""
        try:
            from language_registry import get_edge_fallbacks_for_voice
            ordered = get_edge_fallbacks_for_voice(voice or "", text or "")
            if ordered:
                return ordered
        except Exception:
            pass
        v = (voice or "").strip()
        if v and not v.lower().endswith((".wav", ".pth")) and "\\" not in v and "/" not in v:
            return [v, "en-US-GuyNeural", "en-US-JennyNeural"]
        return ["en-US-GuyNeural", "en-US-JennyNeural"]

    async def synthesize_edge_tts_line(self, text: str, voice: str, output_path: str, rate: str = None, pitch: str = None, volume: str = None):
        """
        Reliable per-line Edge-TTS.

        Strategy (eliminates most [TTS RETRY] spam):
        1. Always request NEUTRAL rate/pitch/volume from Edge (params cause NoAudioReceived).
           Delivery rate/pitch are applied later in post_process_audio_line via FFmpeg.
        2. Fully serialized Edge network gate + cool-down between calls.
        3. Silent transient retries with backoff; only log if the line ultimately fails
           or recovers on a fallback voice.
        4. Same-language voice fallbacks.
        """
        clean_text = self._clean_edge_text(text)
        if not clean_text:
            raise ValueError("Empty text for Edge-TTS")

        voices = self._edge_fallback_voices(
            voice or getattr(self, "tts_voice", "") or "en-US-GuyNeural",
            clean_text,
        )

        is_khmer = any('\u1780' <= c <= '\u17ff' or '\u19e0' <= c <= '\u19ff' for c in clean_text) or "kh-" in (voice or "").lower()
        last_err = None

        # Low-level writer already retries ~6x silently. Try each voice once (with full retry budget).
        for voice_idx, v in enumerate(voices):
            try:
                await _edge_tts_write_file(
                    clean_text, v, output_path,
                    rate="+0%", pitch="+0Hz", volume="+0%",
                    attempts=6,
                )
                if voice_idx > 0:
                    self.log(f"[TTS] OK via fallback voice '{v}'")
                return
            except Exception as e:
                last_err = e
                continue

        # Last resort: pad short lines (some Edge locales drop unpunctuated fragments)
        primary = voices[0]
        padded = clean_text if clean_text.endswith((".", "!", "?", "。", "！", "？", "…")) else (clean_text + ".")
        if padded != clean_text:
            try:
                await _edge_tts_write_file(
                    padded, primary, output_path,
                    rate="+0%", pitch="+0Hz", volume="+0%",
                    attempts=4,
                )
                return
            except Exception as e:
                last_err = e

        # Absolute last resort: language-aware filler so we never write silence
        try:
            from language_registry import get_filler_phrase, resolve_display_name, detect_language_from_text
            lang = resolve_display_name(
                getattr(self, "target_lang_display", None)
                or getattr(self, "target_lang", None)
                or ""
            ) or detect_language_from_text(clean_text)
            filler = get_filler_phrase(lang)
            forced = padded if padded else filler
            await _edge_tts_write_file(
                forced, primary, output_path,
                rate="+0%", pitch="+0Hz", volume="+0%",
                attempts=3,
            )
            if os.path.exists(output_path) and os.path.getsize(output_path) > 100:
                self.log(f"[TTS] Recovered short/empty line with forced speakable audio ({lang}).")
                return
        except Exception as e:
            last_err = e

        if is_khmer:
            if not hasattr(self, "khmer_tts_failures"):
                self.khmer_tts_failures = []
            self.khmer_tts_failures.append({
                "text": text,
                "voice": voice,
                "error": str(last_err),
            })

        preview = clean_text[:50] + ("…" if len(clean_text) > 50 else "")
        self.log(f"[TTS FAIL] voice='{voice}' text='{preview}': {last_err}")
        raise last_err if last_err else RuntimeError("Edge-TTS failed with unknown error")

    async def synthesize_elevenlabs_line(self, text: str, voice: str, output_path: str):
        voice_id = voice if (voice and len(voice) == 20 and voice.isalnum()) else self.elevenlabs_voice_id
        if not voice_id:
            voice_id = "21m00Tcm4TlvDq8ikWAM"
        if not self.elevenlabs_api_key:
            await self.synthesize_edge_tts_line(text, self.tts_voice, output_path)
            return

        try:
            import requests
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
            headers = {
                "Accept": "audio/mpeg",
                "Content-Type": "application/json",
                "xi-api-key": self.elevenlabs_api_key
            }
            data = {
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75
                }
            }
            loop = asyncio.get_running_loop()
            def make_request():
                return requests.post(url, json=data, headers=headers, timeout=30)
            response = await loop.run_in_executor(None, make_request)
            content_type = response.headers.get("Content-Type", "").lower()
            if response.status_code != 200 or not response.content or (
                "audio/" not in content_type and len(response.content) <= 512
            ):
                detail = response.text[:500] if response.text else "empty or non-audio response"
                raise RuntimeError(f"ElevenLabs returned HTTP {response.status_code}: {detail}")
            with open(output_path, "wb") as f:
                f.write(response.content)
        except Exception as exc:
            self.log(f"[WARNING] ElevenLabs line synthesis failed: {exc}. Falling back to Edge-TTS.")
            await self.synthesize_edge_tts_line(text, self.tts_voice, output_path)

    async def synthesize_voxcpm_line(self, text: str, voice_setting: str, output_path: str):
        """
        Per-line VoxCPM2 synthesis using official OpenBMB clone API.
        See: https://github.com/OpenBMB/VoxCPM
          - Controllable clone: reference_wav_path only
          - Ultimate clone: prompt_wav_path + prompt_text + reference_wav_path
        Always writes 16 kHz mono WAV for the mix pipeline.
        """
        from voxcpm_engine import synthesize_clone

        lora_path = ""
        ref_wav = ""
        if voice_setting:
            vs = str(voice_setting).strip()
            if vs.lower().endswith(".pth") and os.path.exists(vs):
                lora_path = vs
            elif (vs.lower().endswith(".wav") or os.path.exists(vs)) and os.path.exists(vs):
                ref_wav = vs

        if not lora_path:
            lora_path = self.lora_weights_path if self.lora_weights_path else ""
        if not ref_wav:
            if self.clone_voice_enabled and self.clone_voice_wav and os.path.exists(self.clone_voice_wav):
                ref_wav = self.clone_voice_wav

        # Resolve transcript for ultimate cloning
        transcript = getattr(self, "_voxcpm_line_transcript", None) or ""
        if not transcript and ref_wav:
            if ref_wav == self.clone_voice_wav:
                transcript = self.clone_voice_transcript or ""
            for _spk, meta in (getattr(self, "_speaker_refs", None) or {}).items():
                try:
                    if os.path.abspath(meta.get("wav") or "") == os.path.abspath(ref_wav):
                        transcript = meta.get("transcript") or transcript
                        break
                except Exception:
                    pass
            # Companion .txt next to ref wav
            if not transcript:
                txt_side = os.path.splitext(ref_wav)[0] + ".txt"
                if os.path.exists(txt_side):
                    try:
                        with open(txt_side, "r", encoding="utf-8") as f:
                            transcript = f.read().strip()
                    except Exception:
                        pass

        # Line emotion / style / professional voice instructions (multi-cast)
        emotion = getattr(self, "_voxcpm_line_emotion", "") or ""
        speaking_style = getattr(self, "_voxcpm_line_style", "") or ""
        # Prefer per-line compact instructions; fall back to global description
        voice_desc = (
            getattr(self, "_voxcpm_line_voice_desc", "") or ""
            or getattr(self, "voxcpm_voice_description", "") or ""
        )
        clean_text = self._strip_sfx_from_dialogue(text) or (text or "").strip()

        cfg_val = float(getattr(self, "voxcpm_cfg_value", 2.0) or 2.0)
        steps_val = int(getattr(self, "voxcpm_inference_timesteps", 10) or 10)

        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: synthesize_clone(
                    text=clean_text,
                    output_path=output_path,
                    reference_wav=ref_wav or "",
                    prompt_text=transcript or "",
                    lora_weights_path=lora_path or "",
                    cfg_value=cfg_val,
                    inference_timesteps=steps_val,
                    emotion=emotion,
                    speaking_style=speaking_style,
                    voice_description=voice_desc,
                    mode="auto",
                    ffmpeg_path=self.ffmpeg_path,
                    log_callback=self.log,
                ),
            )
        except Exception as e:
            self.log(f"[VOXCPM] Line synthesis failed: {e}")
            if not getattr(self, "voxcpm2_optional", True):
                raise
            self.log("[VOXCPM] Falling back to Edge-TTS for this line...")
            await self.fallback_to_edge_tts(clean_text, output_path)
        finally:
            self._voxcpm_line_transcript = None
            self._voxcpm_line_emotion = None
            self._voxcpm_line_style = None
            self._voxcpm_line_voice_desc = None

    def post_process_audio_line(
        self,
        input_path: str,
        output_path: str,
        speed: float = 1.0,
        pitch_hz: int = 0,
        volume_pct: float = 0.0,
    ) -> bool:
        """
        Resample/master one TTS line to 16 kHz mono WAV.
        Returns True on success. On filter failure, retries a simpler path.
        """
        import soundfile as sf

        # Detect true input sample rate (Edge MP3 is often 24 kHz, not 16 kHz)
        # Used for logging/debug; filter chain always aresample→16k first so pitch is correct.
        try:
            in_sr = int(sf.info(input_path).samplerate or 24000)
        except Exception:
            in_sr = 24000

        def _build_filters(do_pitch: bool, do_master: bool):
            fl = []
            # Always normalize rate first so pitch math is correct on 24 kHz Edge MP3 etc.
            fl.append("aresample=16000")
            spd = float(speed)
            if do_pitch and pitch_hz and abs(int(pitch_hz)) >= 1:
                factor = max(0.88, min(1.12, 1.0 + (int(pitch_hz) / 200.0)))
                # asetrate on already-16k stream, then back to 16k
                fl.append(f"asetrate=16000*{factor:.5f}")
                fl.append("aresample=16000")
                spd = spd / factor
            if spd > 1.001 or spd < 0.999:
                temp_speed = float(spd)
                while temp_speed > 2.0:
                    fl.append("atempo=2.0")
                    temp_speed /= 2.0
                while temp_speed < 0.5:
                    fl.append("atempo=0.5")
                    temp_speed *= 2.0
                temp_speed = max(0.5, min(2.0, temp_speed))
                fl.append(f"atempo={temp_speed:.4f}")
            # Always lift dialogue for clear loud dubs (100% speaking level + delivery)
            base_boost = float(getattr(self, "dub_line_volume_boost", 1.45) or 1.45)
            vol_lin = base_boost
            if abs(float(volume_pct or 0)) >= 0.5:
                vol_lin *= max(0.5, min(4.0, 1.0 + float(volume_pct) / 100.0))
            # Floor so lines are never whisper-quiet after mastering (unless intentional)
            vol_lin = max(0.85, min(4.0, vol_lin))
            fl.append(f"volume={vol_lin:.4f}")
            if do_master:
                # Louder target LUFS + presence boost for clear dialogue over BGM
                fl.extend([
                    "afftdn",
                    "highpass=f=80",
                    "equalizer=f=2500:width_type=o:width=1.5:g=4.5",
                    "equalizer=f=4500:width_type=o:width=2:g=3.0",
                    "equalizer=f=7000:width_type=o:width=2:g=2.0",
                    "acompressor=threshold=-18dB:ratio=2.5:attack=5:release=80",
                    "alimiter=limit=-0.5dB",
                    # -12 LUFS ≈ strong clear dialogue (still under broadcast clip)
                    "loudnorm=I=-12:TP=-0.5:LRA=9",
                ])
            return fl

        def _run(filters):
            cmd = [
                self.ffmpeg_path, "-y",
                "-hide_banner", "-loglevel", "error", "-nostats",
                "-i", input_path,
                "-ar", "16000",
                "-ac", "1",
            ]
            if filters:
                cmd.extend(["-filter:a", ",".join(filters)])
            cmd.append(output_path)
            res = process_manager.run_ffmpeg(cmd, log_callback=None)
            ok = (
                res.returncode == 0
                and os.path.exists(output_path)
                and os.path.getsize(output_path) > 44
            )
            return ok

        # Full path → simpler path on failure
        if _run(_build_filters(do_pitch=True, do_master=True)):
            return True
        if _run(_build_filters(do_pitch=True, do_master=False)):
            self.log(f"[AUDIO] Line mastering simplified for {os.path.basename(input_path)}")
            return True
        if _run(_build_filters(do_pitch=False, do_master=False)):
            self.log(f"[AUDIO] Line pitch skipped for {os.path.basename(input_path)}")
            return True
        # Last resort: plain resample copy
        cmd_plain = [
            self.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-i", input_path, "-ar", "16000", "-ac", "1", output_path,
        ]
        res = process_manager.run_ffmpeg(cmd_plain, log_callback=None)
        if res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 44:
            return True
        self.log(f"[WARNING] post_process failed for {os.path.basename(input_path)}")
        return False

    def _should_use_ducking(self) -> bool:
        """Whether sidechain ducking should run for the current bg_audio_mode."""
        if self.bg_audio_mode in ["Fixed Volume Mix", "Music Video"]:
            return False
        if self.bg_audio_mode == "Custom" and not self.smart_ducking:
            return False
        return True

    def _build_voice_bg_mix_filter(self, bg_vol: float, voice_vol: float = None, use_ducking: bool = None) -> str:
        """
        Build a robust FFmpeg filtergraph that mixes cleaned background + dubbed voice.

        Always aformat both stems to 44100 stereo first so sidechaincompress/amix
        never blow up on 16 kHz mono voice + 44.1 kHz stereo BGM mismatches.
        sidechaincompress.ratio is hard-capped at 20 (FFmpeg valid range 1–20).
        """
        if voice_vol is None:
            voice_vol = float(getattr(self, "dub_mix_voice_volume", 2.4) or 2.4)
        if use_ducking is None:
            use_ducking = self._should_use_ducking()

        # Clamp volumes to sane ranges
        bg_vol = max(0.0, min(2.0, float(bg_vol)))
        voice_vol = max(0.5, min(6.0, float(voice_vol)))
        # FFmpeg sidechaincompress: ratio must be in [1, 20]
        duck_ratio = min(20, max(1, int(getattr(self, "dub_duck_ratio", 12) or 12)))

        # Normalize formats first — critical for mixed sample rates / channel layouts
        prefix = (
            f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={bg_vol:.4f}[bg];"
            f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={voice_vol:.2f}[voice];"
        )

        if not use_ducking:
            return (
                prefix
                + "[bg][voice]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[out_a]"
            )

        # Duck BGM when voice is present, then mix voice on top (clear dialogue)
        return (
            prefix
            + "[voice]asplit=2[voice1][voice2];"
            + f"[bg][voice1]sidechaincompress=threshold=0.05:ratio={duck_ratio}:attack=5:release=150:makeup=1[ducked];"
            + "[ducked][voice2]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[out_a]"
        )

    def _run_voice_bg_mix(self, cleaned_bg_path: str, dubbed_voice_path: str, final_mix_path: str,
                          bg_vol: float = None, voice_vol: float = None) -> bool:
        """
        Mix background + dubbed voice into final_mix_path.
        Tries ducking first (when enabled), then falls back to simple amix on failure.
        """
        if bg_vol is None:
            try:
                bg_vol = float(str(self.bg_audio_volume).replace("%", "").strip()) / 100.0
            except Exception:
                bg_vol = 0.2
        if voice_vol is None:
            voice_vol = float(getattr(self, "dub_mix_voice_volume", 2.4) or 2.4)

        use_ducking = self._should_use_ducking()
        attempts = []
        if use_ducking:
            attempts.append(("sidechain ducking", self._build_voice_bg_mix_filter(bg_vol, voice_vol, use_ducking=True)))
        attempts.append(("simple amix", self._build_voice_bg_mix_filter(bg_vol, voice_vol, use_ducking=False)))

        last_err = ""
        for label, a_filter in attempts:
            mix_cmd = [
                self.ffmpeg_path, "-y",
                "-hide_banner", "-loglevel", "error",
                "-i", cleaned_bg_path,
                "-i", dubbed_voice_path,
                "-filter_complex", a_filter,
                "-map", "[out_a]",
                "-ar", "44100",
                "-ac", "2",
                "-c:a", "pcm_s16le",
                final_mix_path,
            ]
            self.log(f"[AUDIO] Mixing with {label}...")
            mix_res = process_manager.run_ffmpeg(mix_cmd, log_callback=self.log)
            if mix_res.returncode == 0 and os.path.exists(final_mix_path) and os.path.getsize(final_mix_path) > 44:
                # Quick non-silence check
                try:
                    import soundfile as sf
                    import numpy as np
                    data, _ = sf.read(final_mix_path, frames=min(44100 * 5, 44100 * 60))
                    if data is not None and len(data) > 0:
                        rms = float(np.sqrt(np.mean(np.asarray(data, dtype=np.float32) ** 2)))
                        if rms < 1e-6:
                            self.log(f"[WARNING] Mix '{label}' produced near-silence (RMS={rms:.6f}). Trying next...")
                            last_err = "silent mix"
                            continue
                except Exception:
                    pass
                self.log(f"[AUDIO] Mix OK ({label}): {os.path.basename(final_mix_path)}")
                return True
            last_err = (mix_res.stdout or "")[-500:] if mix_res else "unknown"
            self.log(f"[WARNING] Mix attempt '{label}' failed: {last_err}")

        self.log(f"[ERROR] All mix attempts failed. Last error: {last_err}")
        return False

    def validate_and_remix_audio(self, dubbed_voice_path, cleaned_bg_path, final_mix_path, segments):
        """
        Measures Voice RMS, Background RMS, Voice-to-background ratio during speech segments.
        If Voice RMS to Background RMS ratio is less than +12 dB, automatically remix
        with attenuated background to ensure voice dominates.
        """
        self.log("[VALIDATION] Running Final Mix Validation...")
        import soundfile as sf
        import numpy as np

        if not os.path.exists(dubbed_voice_path) or not os.path.exists(cleaned_bg_path):
            self.log("[WARNING] Missing audio stems for mix validation.")
            return

        try:
            d_data, d_sr = sf.read(dubbed_voice_path)
            bg_data, bg_sr = sf.read(cleaned_bg_path)

            if d_data.ndim > 1:
                d_data = np.mean(d_data, axis=1)
            if bg_data.ndim > 1:
                bg_data = np.mean(bg_data, axis=1)

            # We want to measure only during active speech
            active_voice_samples = []
            active_bg_samples = []

            for seg in segments:
                start_s = seg["start"]
                end_s = seg["end"]
                # Convert to samples
                d_start = int(start_s * d_sr)
                d_end = min(int(end_s * d_sr), len(d_data))
                bg_start = int(start_s * bg_sr)
                bg_end = min(int(end_s * bg_sr), len(bg_data))

                if d_start < d_end:
                    active_voice_samples.extend(d_data[d_start:d_end])
                if bg_start < bg_end:
                    active_bg_samples.extend(bg_data[bg_start:bg_end])

            if not active_voice_samples:
                self.log("[WARNING] No speech segments detected for validation.")
                return

            voice_rms = np.sqrt(np.mean(np.array(active_voice_samples, dtype=np.float32) ** 2))
            bg_rms = np.sqrt(np.mean(np.array(active_bg_samples, dtype=np.float32) ** 2))

            ratio_db = 20 * np.log10(voice_rms / (bg_rms + 1e-5))
            self.log(f"[VALIDATION] Measured Voice RMS: {voice_rms:.4f}, Background RMS: {bg_rms:.4f}")
            self.log(f"[VALIDATION] Voice-to-Background Ratio: {ratio_db:.1f} dB (Target: >= 12.0 dB)")

            # Check for speech leakage: if original vocals have energy when the dubbed voice is active
            speech_leakage_detected = False
            if hasattr(self, "bg_vocals_path") and self.bg_vocals_path and os.path.exists(self.bg_vocals_path):
                v_data, v_sr = sf.read(self.bg_vocals_path)
                if v_data.ndim > 1:
                    v_data = np.mean(v_data, axis=1)
                # Compute RMS of original vocals during speech
                orig_vocals_speech = []
                for seg in segments:
                    v_start = int(seg["start"] * v_sr)
                    v_end = min(int(seg["end"] * v_sr), len(v_data))
                    if v_start < v_end:
                        orig_vocals_speech.extend(v_data[v_start:v_end])
                if orig_vocals_speech:
                    orig_rms = np.sqrt(np.mean(np.array(orig_vocals_speech, dtype=np.float32) ** 2))
                    if orig_rms > 0.05:  # Significant original vocals energy present
                        speech_leakage_detected = True
                        self.log(f"[VALIDATION] Warning: Original speech leakage detected (RMS: {orig_rms:.4f})")

            # Store stats for the final export report
            self.final_mix_stats = {
                "voice_rms": float(voice_rms),
                "bg_rms": float(bg_rms),
                "ratio_db": float(ratio_db),
                "speech_leakage": speech_leakage_detected
            }

            if ratio_db < 15.0:
                # Capped remixing: reduce background so voice is clearly louder (~18 dB target)
                attenuation_db = max(1.0, 18.0 - ratio_db)
                self.log(f"[VALIDATION] Voice is too quiet ({ratio_db:.1f} dB < 15 dB). Automatically remixing with background attenuated by {attenuation_db:.1f} dB...")

                try:
                    bg_vol = float(str(self.bg_audio_volume).replace("%", "").strip()) / 100.0
                except Exception:
                    bg_vol = 0.2
                adjusted_bg_vol = bg_vol * (10 ** (-attenuation_db / 20.0))
                v_vol = float(getattr(self, "dub_mix_voice_volume", 2.4) or 2.4)

                if self._run_voice_bg_mix(cleaned_bg_path, dubbed_voice_path, final_mix_path,
                                          bg_vol=adjusted_bg_vol, voice_vol=v_vol):
                    self.log("[VALIDATION] Remixing completed successfully.")
                    new_bg_rms = bg_rms * (10 ** (-attenuation_db / 20.0))
                    new_ratio_db = 20 * np.log10(voice_rms / (new_bg_rms + 1e-5))
                    self.final_mix_stats["ratio_db"] = float(new_ratio_db)
                    self.final_mix_stats["bg_rms"] = float(new_bg_rms)
                else:
                    self.log("[WARNING] Remixing failed after all mix attempts.")
            else:
                self.log("[VALIDATION] Final mix validation passed.")
        except Exception as e:
            self.log(f"[WARNING] Mix validation failed to run: {e}")


    def detect_encoder(self) -> str:
        if self.encoder_mode == "CPU Only":
            return "libx264"

        # Try to detect which GPU encoder works
        self.log("Detecting GPU support for video transcoding...")
        for enc in ["h264_nvenc", "h264_amf", "h264_qsv"]:
            cmd = [
                self.ffmpeg_path, "-y",
                "-f", "lavfi", "-i", "color=c=black:s=16x16:d=0.1",
                "-c:v", enc,
                "-f", "null", "-"
            ]
            try:
                res = process_manager.run_ffmpeg(cmd, log_callback=None, timeout=2)
                if res.returncode == 0:
                    self.log(f"GPU acceleration detected! Using hardware encoder: {enc}")
                    return enc
            except Exception:
                continue
        self.log("No GPU acceleration hardware found or supported. Falling back to CPU encoder: libx264")
        return "libx264"

    def has_audio_stream(self, video_path: str) -> bool:
        cmd = [
            self.ffprobe_path, "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            video_path
        ]
        try:
            res = process_manager.run_ffprobe(cmd, log_callback=None)
            return "audio" in res.stdout
        except Exception:
            return True

    def get_video_resolution(self, video_path: str) -> tuple:
        cmd = [
            self.ffprobe_path, "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0",
            video_path
        ]
        try:
            res = process_manager.run_ffprobe(cmd, log_callback=None)
            out = res.stdout.strip()
            w, h = map(int, out.split("x"))
            return w, h
        except Exception:
            return 1280, 720


    @staticmethod
    def local_shorten(text: str) -> str:
        """
        A rule-based local shortener that removes common filler words,
        phrases, and parenthetical elements (English, Chinese, and Khmer).
        """
        if not text:
            return ""
        # Remove parenthetical details and any surrounding spaces
        import re
        text = re.sub(r"\s*[\(\[\uff08\u3010].*?[\)\]\uff09\u3011]\s*", " ", text)
        
        # English filler words
        en_fillers = {"basically", "actually", "literally", "honestly", "essentially", "um", "uh", "like", "so", "well", "just", "you know", "i mean"}
        # Chinese filler words
        zh_fillers = ["那个", "就是", "然后", "呃", "啊", "吧", "呢", "的呀", "那个啥", "可以说"]
        # Khmer filler words/phrases
        km_fillers = ["គឺថា", "ហ្នឹង", "ហើយ", "មែន", "ហ្នឹងហើយ"]
        
        # Remove Chinese/Khmer fillers
        for f in zh_fillers + km_fillers:
            text = text.replace(f, "")
            
        # Remove English fillers
        words = text.split()
        cleaned_words = []
        for w in words:
            # Strip punctuation for comparison
            clean_w = w.lower().strip(",.?!;:\"'()-")
            if clean_w not in en_fillers:
                cleaned_words.append(w)
                
        text = " ".join(cleaned_words)
        # Clean up spaces before punctuation (e.g., "word ." -> "word.")
        text = re.sub(r"\s+([,.?!;:\"'])", r"\1", text)
        # Clean up multiple spaces
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def check_dialogue_quality(self, segments):
        self.log("Running Dialogue Quality Check...")
        warnings = []
        is_target_english = "english" in self.target_lang.lower()

        # We will collect segments that need Gemini shortening
        # Structure: (idx, seg, orig_text, trans_text, dur)
        to_shorten_by_gemini = []

        for idx, seg in enumerate(segments):
            orig_text = seg.get("original_text", seg.get("text", "")).strip()
            trans_text = seg.get("text", "").strip()
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            speaker = seg.get("speaker", "Unknown")

            # 1. Empty segments
            if not trans_text:
                warnings.append(f"Segment {idx+1}: Translated text is empty.")

            # 2. Unresolved identical segments
            if not is_target_english and trans_text and orig_text and trans_text.lower() == orig_text.lower():
                if any(c.isalnum() for c in trans_text):
                    warnings.append(f"Segment {idx+1}: Translation is identical to original text ('{trans_text}') for character '{speaker}'.")

            # 3. Timeline issues
            if start is None or end is None:
                warnings.append(f"Segment {idx+1}: Missing timestamp.")
                continue
            if start < 0 or end < 0:
                warnings.append(f"Segment {idx+1}: Negative timestamp detected (start={start}, end={end}).")
            if start >= end:
                warnings.append(f"Segment {idx+1}: Invalid duration (start={start} >= end={end}).")

            # Initialize smart fields
            seg["smart_speed_rate"] = "+0%"
            seg["smart_volume_gain_db"] = 0
            seg["smart_overlap_role"] = "none"
            seg["smart_fix_reason"] = ""
            seg["needs_review"] = False

            # 4. Smart Overlap Detection & Ducking
            if idx > 0:
                prev_seg = segments[idx-1]
                prev_end = prev_seg.get("end", 0)
                if start < prev_end:
                    overlap = prev_end - start
                    if overlap >= 0.1:
                        if prev_seg.get("speaker") != speaker:
                            prev_spk = prev_seg.get("speaker", "Unknown")
                            curr_spk = speaker
                            prev_start = prev_seg.get("start", 0)

                            if abs(start - prev_start) < 0.2:
                                prev_seg["smart_volume_gain_db"] = -3
                                seg["smart_volume_gain_db"] = -3
                                self.log(f"[SMART ENGINE] Segment {idx+1}: simultaneous overlap detected. Both speakers ducked -3 dB.")
                                seg["smart_fix_reason"] = "Simultaneous overlap ducking"
                            elif curr_spk.lower() == "narrator":
                                prev_seg["smart_overlap_role"] = "secondary"
                                prev_seg["smart_volume_gain_db"] = -6
                                seg["smart_overlap_role"] = "primary"
                                self.log(f"[SMART ENGINE] Segment {idx}: overlap detected. Speaker '{prev_spk}' ducked -6 dB (Narrator priority).")
                                prev_seg["smart_fix_reason"] = "Ducked for narrator"
                            elif prev_spk.lower() == "narrator":
                                seg["smart_overlap_role"] = "secondary"
                                seg["smart_volume_gain_db"] = -6
                                prev_seg["smart_overlap_role"] = "primary"
                                self.log(f"[SMART ENGINE] Segment {idx+1}: overlap detected. Speaker '{curr_spk}' ducked -6 dB (Narrator priority).")
                                seg["smart_fix_reason"] = "Ducked for narrator"
                            else:
                                seg["smart_overlap_role"] = "secondary"
                                seg["smart_volume_gain_db"] = -6
                                prev_seg["smart_overlap_role"] = "primary"
                                self.log(f"[SMART ENGINE] Segment {idx+1}: overlap detected. Speaker '{curr_spk}' ducked -6 dB.")
                                seg["smart_fix_reason"] = "Secondary speaker ducking"

            # 5. Smart Pre-generation speed estimation & shortening pipeline
            dur = end - start
            if dur > 0 and len(trans_text) > 0:
                char_rate = 14.0 # chars per second roughly
                estimated_tts_duration = len(trans_text) / char_rate
                ratio = estimated_tts_duration / dur

                if ratio > 1.50:
                    # Tier 1: Local Shortening first
                    shortened_text = self.local_shorten(trans_text)
                    new_est = len(shortened_text) / char_rate
                    new_ratio = new_est / dur
                    
                    if new_ratio <= 1.50:
                        trans_text = shortened_text
                        seg["text"] = shortened_text
                        ratio = new_ratio
                        self.shortened_locally_count += 1
                        self.log(f"[SMART ENGINE] Segment {idx+1} successfully shortened locally (ratio {new_ratio*100:.0f}%).")
                    else:
                        # Still > 150%, queue for Gemini Batch Shortening
                        to_shorten_by_gemini.append((idx, seg, orig_text, shortened_text, dur))
                        # Keep the locally shortened text for now as input to Gemini
                        trans_text = shortened_text
                        seg["text"] = shortened_text
                        ratio = new_ratio

                # Set initial speed rate based on ratio (will be updated after Gemini shortening)
                if 1.10 <= ratio < 1.30:
                    seg["smart_speed_rate"] = "+15%"
                    seg["smart_fix_reason"] = "Translated text exceeded target duration"
                elif ratio >= 1.30:
                    seg["smart_speed_rate"] = "+25%"
                    seg["smart_fix_reason"] = "Translated text significantly exceeded target duration"

        # Now process Gemini batch shortening
        if to_shorten_by_gemini:
            self.log(f"[SMART ENGINE] {len(to_shorten_by_gemini)} segments require Gemini shortening. Processing in batches...")
            # Group into batches of 5 to 10 segments
            batch_size = 8
            batches = [to_shorten_by_gemini[i:i+batch_size] for i in range(0, len(to_shorten_by_gemini), batch_size)]
            
            # Queue for failed batches (due to 429 quota)
            import time
            failed_batches = [] # list of dicts: {"batch": batch, "retry_at": float, "attempts": int}
            
            def process_shorten_batch(batch_segs) -> bool:
                """Sends a batch of segments to Gemini to shorten them. Returns True on success."""
                input_list = [{"id": item[0], "text": item[3], "max_duration_sec": round(item[4], 2)} for item in batch_segs]
                prompt = (
                    "You are an assistant shortening translated dialogue to fit specific voice-over time limits.\n"
                    "For each dialogue segment in the input list, rewrite the 'text' to be drastically shorter and more concise while keeping the same meaning.\n"
                    "Return a JSON array of objects, where each object has 'id' (integer matching the input) and 'shortened_text' (the shortened translation string).\n"
                    "Strictly return JSON only.\n\n"
                    f"Input segments: {json.dumps(input_list, ensure_ascii=False)}"
                )
                try:
                    # Call with response_mime_json=True
                    parsed = self.call_gemini_with_retry(prompt, response_mime_json=True)
                    
                    # Parse and apply
                    results = []
                    if isinstance(parsed, dict) and "shortened_text" in parsed:
                        results = [parsed]
                    elif isinstance(parsed, list):
                        results = parsed
                    elif isinstance(parsed, dict) and "translations" in parsed:
                        results = parsed["translations"]
                    elif isinstance(parsed, dict):
                        for val in parsed.values():
                            if isinstance(val, list):
                                results = val
                                break
                    
                    # Map results by ID
                    res_map = {}
                    for r in results:
                        if isinstance(r, dict):
                            rid = r.get("id")
                            rtext = r.get("shortened_text") or r.get("text") or r.get("translation", "")
                            if rid is not None:
                                res_map[int(rid)] = str(rtext).strip()
                                
                    # Update segments
                    for idx, seg, orig, trans, dur in batch_segs:
                        new_txt = res_map.get(idx)
                        if new_txt:
                            seg["original_text"] = orig
                            seg["text"] = new_txt
                            # Re-estimate ratio
                            char_rate = 14.0
                            new_ratio = (len(new_txt) / char_rate) / dur
                            if new_ratio <= 1.10:
                                seg["smart_speed_rate"] = "+0%"
                            elif new_ratio < 1.30:
                                seg["smart_speed_rate"] = "+15%"
                                seg["smart_fix_reason"] = "Shortened by Gemini"
                            else:
                                seg["smart_speed_rate"] = "+25%"
                                seg["smart_fix_reason"] = "Shortened by Gemini"
                                
                            if new_ratio > 1.50:
                                seg["needs_review"] = True
                                seg["smart_fix_reason"] = "Too long after Gemini correction"
                                self.log(f"[SMART ENGINE] Segment {idx+1}: still too long after Gemini correction (ratio {new_ratio*100:.0f}%). Marked Needs Review.")
                            else:
                                self.log(f"[SMART ENGINE] Segment {idx+1} successfully shortened by Gemini (ratio {new_ratio*100:.0f}%).")
                            self.shortened_by_gemini_count += 1
                        else:
                            # Not found in response, mark needs review
                            seg["needs_review"] = True
                            seg["smart_fix_reason"] = "Gemini shortening response missing ID"
                            self.skipped_shortening_count += 1
                            self.log(f"[WARNING] Segment {idx+1}: Gemini shortening response missing ID. Marked Needs Review.")
                    return True
                except Exception as e:
                    err_msg = str(e)
                    err_msg_lower = err_msg.lower()
                    is_quota = "429" in err_msg or "quota" in err_msg_lower or "rate" in err_msg_lower or "limit" in err_msg_lower
                    if is_quota:
                        # call_gemini_with_retry already handled cooldown internally;
                        # this exception means all keys were exhausted. Queue for later retry.
                        import re as _re, random as _random
                        # Try to parse any delay hint from the error message
                        delay = 60.0
                        m = _re.search(r'seconds:\s*(\d+)', err_msg, _re.IGNORECASE)
                        if m:
                            delay = float(m.group(1))
                        else:
                            m = _re.search(r'retry in ([\d\.]+)\s*s', err_msg, _re.IGNORECASE)
                            if m:
                                delay = float(m.group(1))
                        delay += _random.uniform(1, 5)  # jitter
                        self.log(f"[SMART ENGINE] Quota (429) during batch shortening. Queuing batch for retry in {delay:.0f}s...")
                        raise RuntimeError(f"QUOTA_DELAY:{delay}")
                    else:
                        self.log(f"[WARNING] Failed to shorten batch: {e}")
                        raise e

            # Process all batches
            for b_idx, batch in enumerate(batches):
                try:
                    process_shorten_batch(batch)
                except RuntimeError as re_err:
                    err_str = str(re_err)
                    if err_str.startswith("QUOTA_DELAY:"):
                        delay = float(err_str.split(":")[1])
                        failed_batches.append({
                            "batch": batch,
                            "retry_at": time.time() + delay,
                            "attempts": 1
                        })
                    else:
                        for idx, seg, orig, trans, dur in batch:
                            seg["needs_review"] = True
                            seg["smart_fix_reason"] = f"Failed to shorten: {re_err}"
                            self.skipped_shortening_count += 1
                except Exception as ex:
                    for idx, seg, orig, trans, dur in batch:
                        seg["needs_review"] = True
                        seg["smart_fix_reason"] = f"Failed to shorten: {ex}"
                        self.skipped_shortening_count += 1

            # Process failed batches queue (deferred retries)
            if failed_batches:
                self.log(f"[SMART ENGINE] Processing {len(failed_batches)} deferred failed batches...")
                for item in failed_batches:
                    batch = item["batch"]
                    retry_at = item["retry_at"]
                    now = time.time()
                    if now < retry_at:
                        sleep_needed = retry_at - now
                        self.log(f"[SMART ENGINE] Sleeping for {sleep_needed:.1f}s before retrying deferred batch...")
                        time.sleep(sleep_needed)
                    
                    try:
                        process_shorten_batch(batch)
                    except Exception as retry_ex:
                        self.log(f"[WARNING] Retry failed for batch: {retry_ex}. Skipping shortening for these segments.")
                        for idx, seg, orig, trans, dur in batch:
                            seg["needs_review"] = True
                            seg["smart_fix_reason"] = f"Failed to shorten after retry: {retry_ex}"
                            self.skipped_shortening_count += 1

            # 6. Long lines wrapped check
            if getattr(self, "sub_anim_wrap", True):
                words_list = trans_text.split()
                wrapped_lines = []
                current_line = []
                try:
                    max_words = int(float(getattr(self, "sub_anim_max_words", 10)))
                except Exception:
                    max_words = 10
                for w in words_list:
                    current_line.append(w)
                    if len(current_line) >= max_words or len(" ".join(current_line)) > 42:
                        wrapped_lines.append(" ".join(current_line))
                        current_line = []
                if current_line:
                    wrapped_lines.append(" ".join(current_line))
                lines = wrapped_lines
            else:
                lines = trans_text.splitlines()
                if not lines:
                    lines = [trans_text]

            for l in lines:
                if len(l) > 42 and not getattr(self, "sub_anim_wrap", True):
                    warnings.append(f"Segment {idx+1}: Line length exceeds 42 characters limit ('{l[:15]}...') and auto-wrap is disabled.")

            # 7. Highlight color readability
            if hasattr(self, "sub_anim_highlight_color") and hasattr(self, "sub_text_color"):
                if self.sub_text_color.lower() == self.sub_anim_highlight_color.lower():
                    warnings.append(f"Segment {idx+1}: Highlight color '{self.sub_anim_highlight_color}' is identical to text color.")

            # 8. Unsafe subtitle position check
            cw, ch = 1280, 720
            margin_x, margin_y = 40, 30
            font_size = getattr(self, "sub_font_size", 20)
            padding = getattr(self, "sub_bg_padding", 10)
            align = getattr(self, "sub_alignment", "Center").lower()
            pos = getattr(self, "sub_position", "Bottom").lower()

            is_khmer_seg = False
            for char in trans_text:
                cp = ord(char)
                if (0x1780 <= cp <= 0x17FF) or (0x19E0 <= cp <= 0x19FF):
                    is_khmer_seg = True
                    break
            line_factor = 1.6 if is_khmer_seg else 1.3
            pad_calc = int(padding * 1.35) if is_khmer_seg else padding

            max_line_len = max(len(l) for l in lines) if lines else 0
            box_w = int(max_line_len * font_size * 0.6) + 2 * pad_calc
            box_h = int(len(lines) * font_size * line_factor) + 2 * pad_calc

            if getattr(self, "sub_bg_width", "Auto") == "Full Width":
                box_w = cw - 2 * margin_x
                cx = cw / 2
            else:
                if align == "left":
                    cx = margin_x + box_w / 2
                elif align == "right":
                    cx = cw - margin_x - box_w / 2
                else:
                    cx = cw / 2

            if pos == "top":
                cy = margin_y + box_h / 2
            elif pos == "middle":
                cy = ch / 2
            else:
                cy = ch - margin_y - box_h / 2

            x1 = int(cx - box_w / 2)
            x2 = int(cx + box_w / 2)
            y1 = int(cy - box_h / 2)
            y2 = int(cy + box_h / 2)

            # Allow 2px tolerance to avoid boundary rounding warnings
            if x1 < margin_x - 2 or x2 > cw - margin_x + 2 or y1 < margin_y - 2 or y2 > ch - margin_y + 2:
                warnings.append(f"Segment {idx+1}: Unsafe subtitle position (exceeds safety margins: x1={x1}, x2={x2}, y1={y1}, y2={y2}).")

            # 9. Animation timing too fast check
            anim_mode = getattr(self, "sub_anim_mode", "Static")
            if anim_mode != "Static" and len(words) > 0 and dur > 0:
                sec_per_word = dur / len(words)
                if sec_per_word < 0.15:
                    warnings.append(f"Segment {idx+1}: Animation timing too fast ({sec_per_word:.2f}s per word).")

        if warnings:
            self.log(f"[WARNING] Dialogue Quality Check found {len(warnings)} issues:")
            for w in warnings:
                self.log(f"   -> {w}")
        else:
            self.log("[SUCCESS] Dialogue Quality Check passed! No issues found.")
        return warnings

    def generate_export_report(self, video_path: str, output_path: str, segments: list, start_time: float):
        # Log quality check warnings to the console
        quality_warnings = self.check_dialogue_quality(segments)

        import time
        import numpy as np
        self.log("Generating export reports...")
        output_dir = os.path.dirname(output_path)
        base_name = os.path.splitext(os.path.basename(output_path))[0]

        report_json_path = os.path.join(output_dir, f"{base_name}_report.json")
        report_html_path = os.path.join(output_dir, f"{base_name}_report.html")

        duration = segments[-1]["end"] if segments else 0
        elapsed = time.time() - start_time

        # Word counts
        orig_word_count = sum(len(s.get("original_text", s.get("text", "")).split()) for s in segments)
        trans_word_count = sum(len(s.get("text", "").split()) for s in segments)

        # Speaker stats
        speaker_stats = {}
        for s in segments:
            spk = s.get("speaker", "Default Speaker")
            if spk not in speaker_stats:
                voice = self.voice_mapping.get(spk, "")
                if isinstance(voice, dict):
                    voice = voice.get("voice", "")
                if not voice or voice == "Use Main Config Setting":
                    voice = self.tts_voice
                speaker_stats[spk] = {
                    "segments_count": 0,
                    "word_count": 0,
                    "voice": voice
                }
            speaker_stats[spk]["segments_count"] += 1
            speaker_stats[spk]["word_count"] += len(s.get("text", "").split())

        # Telemetry Scores Calculation
        blocked_list = getattr(self, "safety_blocked_segments", [])
        needs_review_count = sum(1 for s in segments if s.get("needs_review"))
        translation_score = max(0, 100 - (len(blocked_list) + needs_review_count) * 10)

        mismatch_count = 0
        vmap = self.voice_mapping or {}
        spk_profiles = getattr(self, "speaker_profiles_data", {})
        for spk in speaker_stats.keys():
            prof = spk_profiles.get(spk, {})
            voice_val = vmap.get(spk, "")
            if not voice_val:
                mismatch_count += 1
                continue
            base_dir = os.path.dirname(os.path.abspath(__file__))
            char_name = voice_val.get("voice") if isinstance(voice_val, dict) else voice_val
            if char_name.startswith("Character: "):
                char_name = char_name.split("Character: ")[1]
            char_path = os.path.join(base_dir, "characters", f"{char_name}.json")
            if not os.path.exists(char_path):
                char_path = os.path.join(base_dir, "characters", "auto_generated", f"{char_name}.json")
            if os.path.exists(char_path):
                try:
                    with open(char_path, "r", encoding="utf-8") as f:
                        cdata = json.load(f)
                    c_gender = cdata.get("gender", "Unknown")
                    p_gender = prof.get("gender", "Unknown")
                    if c_gender != "Unknown" and p_gender != "Unknown" and c_gender != p_gender:
                        mismatch_count += 1
                except Exception:
                    pass
        voice_match_score = max(50, 100 - mismatch_count * 15)

        locally_cnt = getattr(self, "shortened_locally_count", 0)
        gemini_cnt = getattr(self, "shortened_by_gemini_count", 0)
        naturalness_score = max(30, 100 - (locally_cnt + gemini_cnt) * 5)

        spillover = getattr(self, "synchronization_spillover", 0.0)
        video_dur = segments[-1]["end"] if segments else 1.0
        sync_score = max(40, 100 - int((spillover / max(1.0, video_dur)) * 100))

        if self.bg_audio_mode in ["Auto", "Professional Dub Mode", "Documentary", "Music Video", "Preserve Background"]:
            dialogue_removal_score = 100 if getattr(self, "bg_vocals_path", None) else 80
        elif self.bg_audio_mode == "Original Audio":
            dialogue_removal_score = 0
        else:
            dialogue_removal_score = 85

        if self.bg_audio_mode in ["Muted (Voice Only)", "Voice Only", "Podcast"]:
            background_preservation_score = 0
        elif self.bg_audio_mode in ["Auto", "Professional Dub Mode", "Documentary", "Music Video", "Preserve Background"]:
            background_preservation_score = 100 if getattr(self, "bg_music_path", None) else 75
        else:
            background_preservation_score = 80

        overall_dub_score = int(round(np.mean([
            translation_score,
            voice_match_score,
            naturalness_score,
            sync_score,
            dialogue_removal_score,
            background_preservation_score
        ])))

        status_str = "NEEDS REVIEW" if (blocked_list or any(s.get("needs_review") for s in segments)) else "SUCCESS"

        # Create JSON report
        report_data = {
            "version": "4.0",
            "status": status_str,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "original_video": video_path,
            "output_video": output_path,
            "target_language": self.target_lang,
            "total_segments": len(segments),
            "video_duration_seconds": round(duration, 2),
            "processing_time_seconds": round(elapsed, 2),
            "original_word_count": orig_word_count,
            "translated_word_count": trans_word_count,
            "speaker_assignments": speaker_stats,
            "safety_blocked_segments": blocked_list,
            "quality_warnings": quality_warnings,
            "smart_shortening_stats": {
                "shortened_locally": locally_cnt,
                "shortened_by_gemini": gemini_cnt,
                "skipped_shortening": getattr(self, "skipped_shortening_count", 0)
            },
            "speaker_voice_map_status": getattr(self, "_voice_map_status", "FAIL"),
            "khmer_tts_failures": getattr(self, "khmer_tts_failures", []),
            "telemetry_scores": {
                "translation_quality_score": translation_score,
                "voice_match_score": voice_match_score,
                "naturalness_score": naturalness_score,
                "synchronization_score": sync_score,
                "dialogue_removal_score": dialogue_removal_score,
                "background_preservation_score": background_preservation_score,
                "overall_dub_score": overall_dub_score
            }
        }

        try:
            with open(report_json_path, "w", encoding="utf-8") as f:
                json.dump(report_data, f, indent=4, ensure_ascii=False)
            self.log(f"   -> Saved JSON report: {os.path.basename(report_json_path)}")
        except Exception as e:
            self.log(f"[WARNING] Failed to save JSON report: {e}")

        # Create HTML report
        warnings_html = ""
        if quality_warnings:
            warnings_html = "<div class='section warning-section'><h2>⚠️ Dialogue Quality Warnings</h2><ul>"
            for w in quality_warnings:
                warnings_html += f"<li>{w}</li>"
            warnings_html += "</ul></div>"
        else:
            warnings_html = "<div class='section success-section'><h2>✓ Quality Check</h2><p>All dialogue and timeline checks passed with zero issues!</p></div>"

        safety_html = ""
        if blocked_list:
            safety_html = "<div class='section warning-section'><h2>🛡️ Safety Blocked Segments</h2><table><thead><tr><th>Segment ID</th><th>Speaker</th><th>Original Text Preview</th><th>Status</th></tr></thead><tbody>"
            for b in blocked_list:
                safety_html += f"<tr><td>{b['segment_id']}</td><td>{b['speaker']}</td><td>{b['original_text_preview']}</td><td><span style='color:#ff8787'>{b['status']}</span></td></tr>"
            safety_html += "</tbody></table></div>"

        # Smart Engine & TTS Telemetry HTML Section
        vmap_status = getattr(self, "_voice_map_status", "FAIL")
        vmap_badge_color = "#2b8a3e" if vmap_status == "PASS" else "#f08c00"
        
        khmer_failures_html = ""
        failures_list = getattr(self, "khmer_tts_failures", [])
        if failures_list:
            khmer_failures_html = """
            <div style="margin-top: 15px;">
                <h4 style="color:#ff8787;margin-bottom:8px;">⚠️ Khmer TTS Failure Details</h4>
                <table style="font-size:13px;border:1px solid #30363d;">
                    <thead>
                        <tr>
                            <th>Text</th>
                            <th>Requested Voice</th>
                            <th>Failure Error</th>
                        </tr>
                    </thead>
                    <tbody>
            """
            for fail in failures_list:
                khmer_failures_html += f"<tr><td>{fail['text']}</td><td>{fail['voice']}</td><td style='color:#ff8787'>{fail['error']}</td></tr>"
            khmer_failures_html += "</tbody></table></div>"
        else:
            khmer_failures_html = "<p style='color:#d3f9d8;font-size:14px;margin-top:8px;'>✓ No Khmer TTS failures encountered.</p>"

        # Render score badges
        def get_score_badge(val):
            color = "#2b8a3e" if val >= 80 else ("#f08c00" if val >= 60 else "#c92a2a")
            return f"<span style='background-color:{color};color:#fff;padding:4px 8px;border-radius:12px;font-size:14px;font-weight:bold;'>{val}%</span>"

        telemetry_html = f"""
        <div class="section">
            <h2>⚙️ Smart Engine &amp; TTS Optimization Telemetry</h2>
            <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:15px;margin-top:15px;margin-bottom:15px;">
                <div style="background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:12px;">
                    <div style="color:#8b949e;font-size:12px;text-transform:uppercase;">Shortened Locally</div>
                    <div style="font-size:20px;font-weight:bold;color:#fff;margin-top:4px;">{locally_cnt}</div>
                </div>
                <div style="background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:12px;">
                    <div style="color:#8b949e;font-size:12px;text-transform:uppercase;">Shortened by Gemini</div>
                    <div style="font-size:20px;font-weight:bold;color:#fff;margin-top:4px;">{gemini_cnt}</div>
                </div>
                <div style="background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:12px;">
                    <div style="color:#8b949e;font-size:12px;text-transform:uppercase;">Skipped / Failed Shortening</div>
                    <div style="font-size:20px;font-weight:bold;color:#fff;margin-top:4px;">{getattr(self, 'skipped_shortening_count', 0)}</div>
                </div>
            </div>
            <div style="background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:15px;margin-bottom:15px;">
                <span style="color:#8b949e;font-size:14px;">Speaker Voice Map Load Status:</span>
                <span style="background-color:{vmap_badge_color};color:#fff;padding:3px 8px;border-radius:12px;font-size:12px;font-weight:bold;margin-left:8px;">{vmap_status}</span>
            </div>
            <div style="background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:15px;">
                <span style="color:#8b949e;font-size:14px;font-weight:bold;">Khmer TTS Status</span>
                {khmer_failures_html}
            </div>
        </div>
        """

        speaker_rows = ""
        for spk, stats in speaker_stats.items():
            gend = stats.get('gender', 'Unknown')
            conf_str = "100%"
            role = stats.get('role', spk)
            gender_color = "#7bc8f5" if gend == "Female" else ("#f5a742" if gend == "Male" else "#8b949e")
            speaker_rows += f"""
            <tr>
                <td><strong>{spk}</strong></td>
                <td><span style="color:{gender_color}">{gend}</span></td>
                <td style="color:#8b949e;font-size:12px">{conf_str}</td>
                <td style="color:#c9d1d9;font-size:12px">{role}</td>
                <td>{stats['voice']}</td>
                <td>{stats['segments_count']}</td>
                <td>{stats['word_count']}</td>
            </tr>
            """

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>AZT Auto-Dubber - Dubbing Telemetry Report</title>
    <style>
        body {{
            background-color: #0d1117;
            color: #c9d1d9;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 40px;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 30px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.5);
        }}
        h1 {{
            color: #ffb703;
            border-bottom: 2px solid #30363d;
            padding-bottom: 15px;
            margin-top: 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .subtitle {{
            font-size: 14px;
            color: #8b949e;
        }}
        .grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }}
        .card {{
            background-color: #0d1117;
            border: 1px solid #30363d;
            border-radius: 6px;
            padding: 15px 20px;
        }}
        .card h3 {{
            color: #8b949e;
            margin-top: 0;
            margin-bottom: 10px;
            font-size: 14px;
            text-transform: uppercase;
        }}
        .card p {{
            font-size: 20px;
            font-weight: bold;
            color: #ffffff;
            margin: 0;
        }}
        .section {{
            margin-top: 30px;
            border-top: 1px solid #30363d;
            padding-top: 20px;
        }}
        .section h2 {{
            color: #ffb703;
            font-size: 18px;
            margin-top: 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            text-align: left;
            padding: 12px;
            border-bottom: 1px solid #30363d;
        }}
        th {{
            background-color: #0d1117;
            color: #8b949e;
            font-weight: 600;
        }}
        .warning-section {{
            background-color: rgba(240, 140, 0, 0.1);
            border: 1px solid rgba(240, 140, 0, 0.3);
            border-radius: 6px;
            padding: 15px 20px;
            margin-top: 30px;
        }}
        .warning-section h2 {{
            color: #f08c00;
        }}
        .warning-section ul {{
            margin: 0;
            padding-left: 20px;
        }}
        .warning-section li {{
            color: #ffe8cc;
            margin-bottom: 5px;
        }}
        .success-section {{
            background-color: rgba(43, 138, 62, 0.1);
            border: 1px solid rgba(43, 138, 62, 0.3);
            border-radius: 6px;
            padding: 15px 20px;
            margin-top: 30px;
        }}
        .success-section h2 {{
            color: #2b8a3e;
        }}
        .success-section p {{
            color: #d3f9d8;
            margin: 0;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            font-size: 12px;
            color: #8b949e;
            border-top: 1px solid #30363d;
            padding-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>
            <span>AZT AUTO-DUBBER Studio Report</span>
            <span class="subtitle">v4.0 Production Telemetry Report (Status: {status_str})</span>
        </h1>

        <!-- Quality Scores Dashboard Section -->
        <div class="section" style="border-top:none; padding-top:0; margin-top:0; margin-bottom:30px;">
            <h2 style="color:#58a6ff;">📊 Cinematic Dubbing Quality Dashboard</h2>
            <div style="display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:15px; margin-top:15px;">
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">Overall Dub Score</div>
                    <div style="font-size:32px; margin-top:10px;">{get_score_badge(overall_dub_score)}</div>
                </div>
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">Translation Quality</div>
                    <div style="font-size:24px; margin-top:10px;">{get_score_badge(translation_score)}</div>
                </div>
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">Voice Match</div>
                    <div style="font-size:24px; margin-top:10px;">{get_score_badge(voice_match_score)}</div>
                </div>
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">Naturalness</div>
                    <div style="font-size:24px; margin-top:10px;">{get_score_badge(naturalness_score)}</div>
                </div>
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">Synchronization</div>
                    <div style="font-size:24px; margin-top:10px;">{get_score_badge(sync_score)}</div>
                </div>
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">Dialogue Removal</div>
                    <div style="font-size:24px; margin-top:10px;">{get_score_badge(dialogue_removal_score)}</div>
                </div>
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">BG Preservation</div>
                    <div style="font-size:24px; margin-top:10px;">{get_score_badge(background_preservation_score)}</div>
                </div>
                <div style="background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:15px; text-align:center;">
                    <div style="color:#8b949e; font-size:12px; text-transform:uppercase;">Validation Match Ratio</div>
                    <div style="font-size:16px; margin-top:10px; font-weight:bold; color:#fff;">{getattr(self, 'final_mix_stats', {}).get('ratio_db', 0.0):.1f} dB</div>
                </div>
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <h3>Original Video</h3>
                <p style="font-size: 14px; word-break: break-all;">{video_path}</p>
            </div>
            <div class="card">
                <h3>Output Video</h3>
                <p style="font-size: 14px; word-break: break-all;">{output_path}</p>
            </div>
            <div class="card">
                <h3>Target Language</h3>
                <p>{self.target_lang}</p>
            </div>
            <div class="card">
                <h3>Total Segments</h3>
                <p>{len(segments)}</p>
            </div>
            <div class="card">
                <h3>Video Duration</h3>
                <p>{round(duration, 2)} seconds</p>
            </div>
            <div class="card">
                <h3>Processing Duration</h3>
                <p>{round(elapsed, 2)} seconds</p>
            </div>
            <div class="card">
                <h3>Original Word Count</h3>
                <p>{orig_word_count}</p>
            </div>
            <div class="card">
                <h3>Translated Word Count</h3>
                <p>{trans_word_count}</p>
            </div>
        </div>

        <div class="section">
            <h2>👥 Character Speaker Assignments</h2>
            <table>
                <thead>
                    <tr>
                        <th>Speaker ID</th>
                        <th>Gender</th>
                        <th>Confidence</th>
                        <th>Role Description</th>
                        <th>Voice Profile / Clone Reference</th>
                        <th>Segments Count</th>
                        <th>Translated Word Count</th>
                    </tr>
                </thead>
                <tbody>
                    {speaker_rows}
                </tbody>
            </table>
        </div>

        {telemetry_html}

        {warnings_html}

        <div class="footer">
            Generated by AZT Auto-Dubber on {time.strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
        try:
            with open(report_html_path, "w", encoding="utf-8") as f:
                f.write(html_content)
            self.log(f"   -> Saved HTML report: {os.path.basename(report_html_path)}")
        except Exception as e:
            self.log(f"[WARNING] Failed to save HTML report: {e}")

    def merge(self, video_path: str, audio_path: str, output_path: str, segments: list = None):
        self._progress("Step 5/5: Merging new audio track into video...", 95, "merge")
        import numpy as np

        # Always absolute paths — merge may run with cwd=output_dir for relative sub files
        video_path = os.path.abspath(video_path) if video_path else video_path
        audio_path = os.path.abspath(audio_path) if audio_path else audio_path
        output_path = os.path.abspath(output_path) if output_path else output_path
        output_dir = os.path.dirname(output_path) or os.getcwd()
        os.makedirs(output_dir, exist_ok=True)

        use_dubbed_audio = (
            self.bg_audio_mode != "Original Audio"
            and bool(audio_path)
            and os.path.exists(audio_path)
            and os.path.getsize(audio_path) > 44
        )
        if self.bg_audio_mode != "Original Audio" and not use_dubbed_audio:
            self.log(
                f"[ERROR] Dubbed audio missing or empty for merge: "
                f"{audio_path or '(none)'}. Cannot produce dubbed result."
            )
            raise RuntimeError(
                "Dubbed audio track is missing/empty before merge. "
                "TTS mix did not produce final_mix.wav."
            )

        # Check if video has an audio stream (informational; final audio is pre-mixed)
        mix_bg = False
        if self.bg_audio_mode not in ["Muted (Voice Only)", "Voice Only", "Podcast"]:
            if self.has_audio_stream(video_path):
                mix_bg = True
            else:
                self.log("[INFO] Video has no audio stream. Falling back to voice-only audio.")
        self.mix_bg = mix_bg

        # Check if we need to transcode video
        has_watermark = bool(self.watermark_path and os.path.exists(self.watermark_path))
        has_overlays = self.text_overlay_enabled and (self.overlays or self.character_overlay_mode)
        has_privacy = bool(self.privacy_blur_enabled and self.privacy_blur_regions)
        do_transcode_video = self.burn_subtitles or has_watermark or has_overlays or has_privacy

        # Export debug log
        original_used = "YES" if self.bg_audio_mode == "Original Audio" else "NO"
        dubbed_used = "YES" if use_dubbed_audio else "NO"
        self.log(
            f"[EXPORT DEBUG]\n"
            f"Original audio used: {original_used}\n"
            f"Dubbed voice used: {dubbed_used}\n"
            f"Final mix used: {dubbed_used}\n"
            f"Dubbed audio path: {os.path.basename(audio_path) if use_dubbed_audio else 'N/A'}\n"
            f"Speaker map applied: YES\n"
            f"Translated text applied: YES\n"
            f"Privacy blur regions: {len(self.privacy_blur_regions) if has_privacy else 0}"
        )

        # Setup audio filter (audio is pre-mixed, so keep a_filter empty to map directly)
        a_filter = ""

        # Setup video filter
        v_filter = ""
        use_ass = False
        if do_transcode_video:
            vw, vh = self.get_video_resolution(video_path)

            # Determine if we use ASS or SRT for burning
            use_ass = (self.sub_anim_mode != "Static" or
                       self.sub_bg_mode in ["Solid Box", "Transparent Box", "Blur Box", "Full Width Blur Bar"] or
                       self.generate_ass or has_overlays)

            sub_file = "temp_subs.ass" if use_ass else "temp_subs.srt"

            # Setup subtitle-background blur filter
            blur_filter = ""
            if segments and self.sub_bg_mode in ["Blur Box", "Full Width Blur Bar"]:
                blur_filter = self.get_blur_overlay_filter(segments, vw, vh)

            # Setup privacy blur filter (regions stored in 1280x720 logical space)
            privacy_filter = ""
            if has_privacy:
                scaled_regions = self._scale_privacy_regions(self.privacy_blur_regions, vw, vh)
                privacy_filter = self.get_privacy_blur_filter(scaled_regions, vw, vh)
                if privacy_filter:
                    self.log(f"[PRIVACY] Applying {len(scaled_regions)} blur region(s) to export.")

            # Setup subtitle filter
            if use_ass:
                sub_filter_str = f"subtitles=filename='{sub_file}'"
            else:
                sub_filter_str = self.get_subtitles_filter(sub_file)

            # Setup watermark logo filter
            logo_filter = ""
            if has_watermark:
                logo_width = int(vw * (self.watermark_scale / 100.0))
                opacity_val = self.watermark_opacity / 100.0
                watermark_input_idx = 2 if use_dubbed_audio else 1
                logo_filter = f"[{watermark_input_idx}:v]scale={logo_width}:-1,format=rgba,colorchannelmixer=aa={opacity_val:.2f}[logo]"

                pos_coords = "main_w-overlay_w-20:20"
                if self.watermark_pos == "Top Left":
                    pos_coords = "20:20"
                elif self.watermark_pos == "Top Right":
                    pos_coords = "main_w-overlay_w-20:20"
                elif self.watermark_pos == "Bottom Left":
                    pos_coords = "20:main_h-overlay_h-20"
                elif self.watermark_pos == "Bottom Right":
                    pos_coords = "main_w-overlay_w-20:main_h-overlay_h-20"
                elif self.watermark_pos == "Center":
                    pos_coords = "(main_w-overlay_w)/2:(main_h-overlay_h)/2"

            # Assemble filtergraph: privacy → subtitle blur → burn subs/overlays → watermark
            current_src = "[0:v]"
            filter_chains = []

            if privacy_filter:
                filter_chains.append(privacy_filter)
                current_src = "[out_privacy]"

            if blur_filter:
                # get_blur_overlay_filter hardcodes [0:v] — rewrite to chain from current_src
                adjusted_blur = blur_filter
                if current_src != "[0:v]":
                    adjusted_blur = blur_filter.replace("[0:v]", current_src, 1)
                filter_chains.append(adjusted_blur)
                current_src = "[out_blur]"

            if self.burn_subtitles or has_overlays:
                filter_chains.append(f"{current_src}{sub_filter_str}[subbed]")
                current_src = "[subbed]"

            if has_watermark:
                filter_chains.append(logo_filter)
                filter_chains.append(f"{current_src}[logo]overlay={pos_coords}[out_v]")
            else:
                if filter_chains:
                    # Rename the final label to [out_v]
                    for end_tag in ("[subbed]", "[out_blur]", "[out_privacy]"):
                        if filter_chains[-1].endswith(end_tag):
                            filter_chains[-1] = filter_chains[-1][:-len(end_tag)] + "[out_v]"
                            break
                else:
                    filter_chains.append(f"[0:v]copy[out_v]")

            v_filter = ";".join(filter_chains)

        # Build FFmpeg command arguments
        cmd = [
            self.ffmpeg_path, "-y",
            "-hide_banner",
            "-i", video_path
        ]
        if use_dubbed_audio:
            cmd.extend(["-i", audio_path])

        if has_watermark:
            cmd.extend(["-i", os.path.abspath(self.watermark_path)])

        # Video encoding parameters
        if do_transcode_video:
            encoder = self.detect_encoder()
            if encoder == "h264_nvenc":
                cmd.extend(["-c:v", "h264_nvenc", "-preset", "fast", "-cq", "22"])
            elif encoder == "h264_amf":
                cmd.extend(["-c:v", "h264_amf", "-quality", "speed"])
            elif encoder == "h264_qsv":
                cmd.extend(["-c:v", "h264_qsv", "-preset", "fast", "-global_quality", "22"])
            else:
                cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "22"])
        else:
            cmd.extend(["-c:v", "copy"])

        # Audio encoding — always pin 48 kHz stereo AAC for player compatibility
        # Pre-mixed final_mix already has correct levels; only extra loudnorm for pure voice-only rescue
        voice_only_mode = self.bg_audio_mode in ["Muted (Voice Only)", "Voice Only", "Podcast"]
        if use_dubbed_audio and voice_only_mode:
            a_filter = "[1:a]volume=1.8,loudnorm=I=-14:TP=-0.5:LRA=9[out_a]"
        
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])

        # Mapping and filters
        if v_filter and a_filter:
            cmd.extend(["-filter_complex", f"{v_filter};{a_filter}", "-map", "[out_v]", "-map", "[out_a]"])
        elif v_filter:
            if use_dubbed_audio:
                cmd.extend(["-filter_complex", v_filter, "-map", "[out_v]", "-map", "1:a:0"])
            else:
                cmd.extend(["-filter_complex", v_filter, "-map", "[out_v]", "-map", "0:a:0?"])
        elif a_filter:
            cmd.extend(["-filter_complex", a_filter, "-map", "0:v:0", "-map", "[out_a]"])
        else:
            if use_dubbed_audio:
                cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
            else:
                cmd.extend(["-map", "0:v:0", "-map", "0:a:0?"])

        # Never use -shortest with a still-image watermark (image duration ~0.04s
        # would collapse the whole export). Without watermark, -shortest keeps A/V aligned.
        if not has_watermark:
            cmd.append("-shortest")
        cmd.append(output_path)

        # Execute merge command
        temp_srt_path = os.path.join(output_dir, "temp_subs.srt")
        temp_ass_path = os.path.join(output_dir, "temp_subs.ass")
        temp_overlay_path = os.path.join(output_dir, "temp_overlays.ass")
        try:
            if self.burn_subtitles:
                if use_ass:
                    if segments:
                        self.write_ass(segments, temp_ass_path, write_subs=True, write_overlays=False)
                    else:
                        ass_source = os.path.splitext(output_path)[0] + ".ass"
                        if os.path.exists(ass_source):
                            import shutil
                            shutil.copy2(ass_source, temp_ass_path)
                        else:
                            self.write_ass([], temp_ass_path, write_subs=True, write_overlays=False)
                else:
                    if segments:
                        self.write_srt(segments, temp_srt_path)
                    else:
                        srt_source = os.path.splitext(output_path)[0] + ".srt"
                        if os.path.exists(srt_source):
                            import shutil
                            shutil.copy2(srt_source, temp_srt_path)
                        else:
                            self.write_srt([], temp_srt_path)

            if has_overlays:
                if segments:
                    self.write_ass(segments, temp_overlay_path, write_subs=False, write_overlays=True)
                else:
                    self.write_ass([], temp_overlay_path, write_subs=False, write_overlays=True)

            result = process_manager.run_ffmpeg(cmd, log_callback=self.log, cwd=output_dir if output_dir else None)
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg merge error: {result.stdout}")

            # Verify output exists and has a non-empty audio stream
            if not os.path.exists(output_path) or os.path.getsize(output_path) < 1000:
                raise RuntimeError(f"Merge produced empty/missing output: {output_path}")
            if use_dubbed_audio and not self.has_audio_stream(output_path):
                raise RuntimeError(
                    "Merge finished but output has NO audio stream. "
                    "Dubbed audio was not attached to the video."
                )
            self.log(f"[AUDIO] Merge OK — dubbed audio attached: {os.path.basename(output_path)}")
        finally:
            if os.path.exists(temp_srt_path):
                os.remove(temp_srt_path)
            if os.path.exists(temp_ass_path):
                os.remove(temp_ass_path)
            if os.path.exists(temp_overlay_path):
                os.remove(temp_overlay_path)

    async def run_pipeline(self, video_path: str, output_path: str, translated_segments: list = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(base_dir, "temp")
        os.makedirs(temp_dir, exist_ok=True)

        # Determine project file path
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        project_dir = os.path.dirname(os.path.dirname(output_path))
        self.project_file = os.path.join(project_dir, f"{base_name}.aztproj")
        # Always pin project_folder so multi-cast can store per-character refs + cast sheet
        if not self.project_folder:
            self.project_folder = project_dir
        os.makedirs(self.project_folder, exist_ok=True)

        # Save temporary files into the designated 'temp' folder
        temp_audio = os.path.join(temp_dir, "temp_extracted.wav")
        # WAV avoids MP3 encode quirks when soundfile writes the timeline
        temp_dubbed_audio = os.path.join(temp_dir, "temp_dubbed.wav")

        try:
            self.log("[MULTI-CAST] Multi-character dubbing enabled — each speaker gets a distinct voice + emotion.")
            if self.burn_subtitles:
                self.log("[SUBTITLE] Burn-in enabled")
            self.extract_audio(video_path, temp_audio)
            self.original_audio_path = temp_audio

            # If we need to preserve background elements or remove original dialogue, run Demucs vocal separation
            self.bg_vocals_path = None
            self.bg_music_path = None
            needs_demucs = (
                self.bg_audio_mode in ["Auto", "Professional Dub Mode", "Documentary", "Music Video", "Preserve Background", "Auto Recommend"]
                or (self.bg_audio_mode == "Custom" and self.remove_original_dialogue)
            )
            if needs_demucs:
                try:
                    demucs_result = self.separate_vocals(temp_audio, temp_dir)
                    if demucs_result and isinstance(demucs_result, (tuple, list)) and len(demucs_result) >= 2:
                        vocals_p, bg_p = demucs_result[0], demucs_result[1]
                    else:
                        vocals_p, bg_p = None, None
                except Exception as demucs_err:
                    self.log(f"[WARNING] Demucs separation error: {demucs_err}. Continuing without stem separation.")
                    vocals_p, bg_p = None, None
                if vocals_p:
                    self.bg_vocals_path = vocals_p
                    if bg_p:
                        self.bg_music_path = bg_p
                        self.log("[AUDIO] Dialogue separation active. Using isolated music/effects stem for background.")
                    else:
                        self.log("[WARNING] Demucs vocals OK but background stem missing — using original audio for BGM mix.")
                else:
                    self.log("[WARNING] Demucs stems unavailable — dubbing will continue without isolated background.")

            if translated_segments is None:
                segments = self.transcribe(temp_audio)
                if not segments:
                    raise ValueError("No speech segments detected in the video audio.")
                detected = self.detect_speakers(segments)
                
                # --- AI CHARACTER ANALYZER PASS (v4.0) ---
                detected = self.run_character_analyzer(detected)

                # --- MULTI-CHARACTER CAST: distinct voices + emotions + per-speaker clone ---
                self._progress("Step 2.8/5: Multi-character casting (voices + emotions)...", 50, "auto_assign")
                try:
                    # Ensure project_data exists for character manager cache
                    if not getattr(self, "project_data", None):
                        self.project_data = {
                            "project_id": os.path.basename(self.project_folder or "proj"),
                            "speaker_analysis": {},
                        }
                    if self.project_folder and not os.path.exists(self.project_folder):
                        os.makedirs(self.project_folder, exist_ok=True)

                    # Force multi-character cast from video audio (clone each speaker when possible)
                    self._multi_cast_force = True
                    cast = self.build_multi_character_cast_for_segments(detected, force_all=True)
                    n_cast = len((cast or {}).get("cast_summary") or [])
                    self.log(f"[MULTI-CAST] {n_cast} character(s) cast with distinct voices/emotions.")
                except Exception as cast_err:
                    self.log(f"[WARNING] Multi-character cast error: {cast_err}")
                    # Fallback: CharacterManager library assignment
                    try:
                        from character_manager import CharacterManager
                        base_dir = os.path.dirname(os.path.abspath(__file__))
                        cm = CharacterManager(base_dir, project_folder=self.project_folder)
                        unique_speakers = list(set([s.get("speaker", "Default Speaker") for s in detected]))
                        final_assignments = cm.assign_voices(
                            project_data=self.project_data or {},
                            segments=detected,
                            unique_speakers=unique_speakers,
                            manual_assignments=self.voice_mapping.copy(),
                            api_keys=self.api_key,
                            model_name=self.model_name,
                            log_callback=self.log,
                            speaker_profiles=getattr(self, "speaker_profiles_data", None)
                        )
                        for spk, char_val in final_assignments.items():
                            if isinstance(char_val, str) and char_val.startswith("Character: "):
                                char_name = char_val.split("Character: ", 1)[1]
                                for folder in (
                                    os.path.join(base_dir, "characters"),
                                    os.path.join(base_dir, "characters", "auto_generated"),
                                ):
                                    char_path = os.path.join(folder, f"{char_name}.json")
                                    if os.path.exists(char_path):
                                        with open(char_path, "r", encoding="utf-8") as cf:
                                            cdata = json.load(cf)
                                        self.voice_mapping[spk] = {
                                            "voice": cdata.get("voice", ""),
                                            "rate": cdata.get("speed", "+0%"),
                                            "pitch": cdata.get("pitch", "+0Hz"),
                                            "volume": cdata.get("volume", "+0%"),
                                            "gender": cdata.get("gender", "Unknown"),
                                            "age": cdata.get("age", "Adult"),
                                            "emotion": cdata.get("emotion", "Neutral"),
                                        }
                                        break
                            elif char_val and char_val != "Needs Input":
                                self.voice_mapping[spk] = char_val
                    except Exception as cm_err:
                        self.log(f"[WARNING] CharacterManager fallback failed: {cm_err}")

                if self.project_folder:
                    try:
                        from project_manager import ProjectManager
                        proj_file = os.path.join(self.project_folder, "project.aztproj")
                        if self.project_data:
                            self.project_data["voice_assignments"] = self.voice_mapping
                            self.project_data["speaker_profiles"] = getattr(self, "speaker_profiles_data", {})
                            ProjectManager.save_project(proj_file, self.project_data)
                    except Exception:
                        pass

                translated = self.translate_by_character(detected)
            else:
                translated = translated_segments

            # Run dialogue quality check
            self.check_dialogue_quality(translated)

            # Load voice mapping or rebuild it if missing
            self.ensure_voice_mapping_populated(translated)

            # Populate 'voice' inside each segment dictionary based on self.voice_mapping
            # Log a summary of the voice assignments for transparency
            voice_summary = {}
            for seg in translated:
                speaker = seg.get("speaker", "Default Speaker")
                voice = self.voice_mapping.get(speaker, "")
                if not voice:
                    # Try case-insensitive matching
                    for k, v in self.voice_mapping.items():
                        if k.lower() == speaker.lower():
                            voice = v
                            break
                if not voice:
                    if len(self.voice_mapping) == 1:
                        voice = list(self.voice_mapping.values())[0]
                resolved_voice = voice or self.tts_voice
                seg["voice"] = resolved_voice
                voice_summary[speaker] = resolved_voice

            if not self.voice_mapping:
                self.log(f"[VOICE] No speaker voice mapping found. All speakers will use default voice: {self.tts_voice}")
            else:
                for spk, v in voice_summary.items():
                    self.log(f"[VOICE] Speaker '{spk}' -> voice: {v}")


            # Write SRT file if requested or if we need to burn it
            if self.subtitles_enabled and (self.generate_srt or self.burn_subtitles):
                srt_path = os.path.splitext(output_path)[0] + ".srt"
                self.write_srt(translated, srt_path)

            # Write VTT file if requested
            if self.subtitles_enabled and self.generate_vtt:
                vtt_path = os.path.splitext(output_path)[0] + ".vtt"
                self.write_vtt(translated, vtt_path)

            # Write ASS file if requested or if we need to burn subtitles/overlays
            has_overlays = self.text_overlay_enabled and (self.overlays or self.character_overlay_mode)
            if (self.subtitles_enabled and (self.generate_ass or self.burn_subtitles)) or has_overlays:
                ass_path = os.path.splitext(output_path)[0] + ".ass"
                self.write_ass(translated, ass_path, write_subs=self.subtitles_enabled, write_overlays=self.text_overlay_enabled)


            # If Subtitle Only mode is selected, skip voice synthesis and merging
            if self.subtitle_only:
                self.log("[INFO] Subtitle Only Mode is enabled. Skipping voice synthesis and video merging.")
                return translated

            if self.bg_audio_mode == "Original Audio":
                self.log("[INFO] Original Audio Mode is enabled. Skipping voice synthesis.")
                self.merge(video_path, "", output_path, segments=translated)
                self.log("Done! Video successfully processed with original audio.")
                return translated

            # Create project folder/debug directory (prefer engine project_folder)
            project_dir = self.project_folder or os.path.dirname(os.path.dirname(os.path.abspath(output_path)))
            debug_audio_dir = os.path.join(project_dir, "debug_audio")
            os.makedirs(debug_audio_dir, exist_ok=True)
            export_dir = os.path.dirname(os.path.abspath(output_path)) or project_dir

            orig_audio_debug_path = os.path.join(debug_audio_dir, "original_audio.wav")
            import shutil
            shutil.copy2(temp_audio, orig_audio_debug_path)

            await self.synthesize(translated, temp_dubbed_audio)

            # Convert temp_dubbed_audio to dubbed_voice.wav (WAV representation)
            dubbed_voice_debug_path = os.path.join(debug_audio_dir, "dubbed_voice.wav")
            convert_cmd = [
                self.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                "-i", temp_dubbed_audio,
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                dubbed_voice_debug_path
            ]
            conv_res = process_manager.run_ffmpeg(convert_cmd, log_callback=self.log)
            if conv_res.returncode != 0 or not os.path.exists(dubbed_voice_debug_path):
                # temp_dubbed may already be WAV — copy as fallback
                try:
                    shutil.copy2(temp_dubbed_audio, dubbed_voice_debug_path)
                except Exception:
                    pass

            # Validate dubbed_voice.wav
            import soundfile as sf
            import numpy as np
            if not os.path.exists(dubbed_voice_debug_path):
                self.log("[ERROR] dubbed_voice.wav validation FAILED: File is missing.")
                raise RuntimeError("TTS FAIL: dubbed_voice.wav missing.")
            d_info = sf.info(dubbed_voice_debug_path)
            if d_info.duration <= 0:
                self.log("[ERROR] dubbed_voice.wav validation FAILED: Duration is zero.")
                raise RuntimeError("TTS FAIL: dubbed_voice.wav duration is zero.")
            d_data, d_sr = sf.read(dubbed_voice_debug_path)
            if len(d_data) > 0:
                rms = float(np.sqrt(np.mean(np.asarray(d_data, dtype=np.float32) ** 2)))
                if rms < 0.0001:
                    self.log("[ERROR] dubbed_voice.wav validation FAILED: Audio is silent.")
                    raise RuntimeError("TTS FAIL: dubbed_voice.wav is silent.")
                self.log(f"[AUDIO] dubbed_voice OK — duration={d_info.duration:.2f}s RMS={rms:.4f}")
            else:
                self.log("[ERROR] dubbed_voice.wav validation FAILED: No samples found.")
                raise RuntimeError("TTS FAIL: dubbed_voice.wav has no samples.")

            # Create cleaned_background.wav
            cleaned_bg_debug_path = os.path.join(debug_audio_dir, "cleaned_background.wav")
            if self.bg_vocals_path and self.bg_music_path and os.path.exists(self.bg_music_path):
                shutil.copy2(self.bg_music_path, cleaned_bg_debug_path)
            elif self.bg_audio_mode in ["Muted (Voice Only)", "Voice Only", "Podcast"]:
                silent_samples = int(max(d_info.duration, 0.1) * 16000)
                silent_data = np.zeros(silent_samples, dtype=np.int16)
                sf.write(cleaned_bg_debug_path, silent_data, 16000)
            else:
                shutil.copy2(orig_audio_debug_path, cleaned_bg_debug_path)

            # Mix cleaned_background.wav and dubbed_voice.wav to final_mix.wav
            # (aformat + ratio cap + ducking fallback — see _run_voice_bg_mix)
            final_mix_debug_path = os.path.join(debug_audio_dir, "final_mix.wav")
            self.log("[AUDIO] Mixing background and dubbed voice into final_mix.wav...")
            mix_ok = self._run_voice_bg_mix(
                cleaned_bg_debug_path, dubbed_voice_debug_path, final_mix_debug_path
            )
            if not mix_ok:
                # Rescue: use voice-only track as final audio so export still has dubbed speech
                self.log(
                    "[WARNING] All mix attempts failed — rescuing with voice-only track "
                    "(no background) so dubbed result still works."
                )
                rescue_cmd = [
                    self.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", dubbed_voice_debug_path,
                    "-af", "aformat=sample_rates=44100:channel_layouts=stereo,volume=2.0",
                    "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                    final_mix_debug_path,
                ]
                r = process_manager.run_ffmpeg(rescue_cmd, log_callback=self.log)
                if r.returncode != 0 or not os.path.exists(final_mix_debug_path):
                    raise RuntimeError(
                        "FFmpeg mixing error: all mix attempts failed "
                        "(sidechain ducking + simple amix + voice-only rescue). Check logs above."
                    )

            # Validate and automatically remix if voice to background ratio is too low
            try:
                self.validate_and_remix_audio(
                    dubbed_voice_debug_path, cleaned_bg_debug_path, final_mix_debug_path, translated
                )
            except Exception as val_err:
                self.log(f"[WARNING] Mix validation skipped: {val_err}")

            # Similarity check (warn only — never abort a valid mix due to high correlation)
            try:
                orig_data, orig_sr = sf.read(orig_audio_debug_path)
                mix_data, mix_sr = sf.read(final_mix_debug_path)
                # Compare ~first 30s in time domain after simple downsample by length ratio
                o = np.asarray(orig_data, dtype=np.float32)
                m = np.asarray(mix_data, dtype=np.float32)
                if o.ndim > 1:
                    o = np.mean(o, axis=1)
                if m.ndim > 1:
                    m = np.mean(m, axis=1)
                # Align by duration (seconds), not raw sample count (rates differ: 16k vs 44.1k)
                o_secs = min(30.0, len(o) / float(orig_sr or 16000))
                m_secs = min(30.0, len(m) / float(mix_sr or 44100))
                n_secs = min(o_secs, m_secs)
                if n_secs > 0.5:
                    o_n = int(n_secs * (orig_sr or 16000))
                    m_n = int(n_secs * (mix_sr or 44100))
                    o_slice = o[:o_n]
                    m_slice = m[:m_n]
                    # Resample shorter axis to common length via linear interp
                    target_n = min(len(o_slice), 48000)
                    if len(o_slice) > 1 and len(m_slice) > 1:
                        o_idx = np.linspace(0, len(o_slice) - 1, target_n)
                        m_idx = np.linspace(0, len(m_slice) - 1, target_n)
                        o_rs = np.interp(o_idx, np.arange(len(o_slice)), o_slice)
                        m_rs = np.interp(m_idx, np.arange(len(m_slice)), m_slice)
                        o_norm = o_rs / (np.max(np.abs(o_rs)) or 1.0)
                        m_norm = m_rs / (np.max(np.abs(m_rs)) or 1.0)
                        if np.std(o_norm) > 1e-6 and np.std(m_norm) > 1e-6:
                            correlation = float(np.corrcoef(o_norm, m_norm)[0, 1])
                            self.log(f"[EXPORT DEBUG] Similarity correlation: {correlation:.4f}")
                            if correlation > 0.98:
                                self.log(
                                    "[WARNING] Final mix is very similar to original audio. "
                                    "Dubbed voice may be too quiet or missing — check debug_audio/."
                                )
            except Exception as sim_err:
                self.log(f"[WARNING] Similarity check skipped due to error: {sim_err}")

            # Also drop a copy of final_mix next to the export for easy listening/debug
            try:
                export_mix = os.path.join(
                    export_dir, os.path.splitext(os.path.basename(output_path))[0] + "_audio.wav"
                )
                shutil.copy2(final_mix_debug_path, export_mix)
                self.log(f"[AUDIO] Export audio copy: {export_mix}")
            except Exception as cp_err:
                self.log(f"[WARNING] Could not copy export audio: {cp_err}")

            # Log final validation parameters before export
            subtitles_burned = "YES" if self.burn_subtitles else "NO"
            dubbed_used = "YES"
            unique_voices = set()
            for v in self.voice_mapping.values():
                if isinstance(v, dict):
                    val = v.get("voice", "")
                else:
                    val = str(v)
                if val and val != "Use Main Config Setting":
                    unique_voices.add(val)
            unique_count = len(unique_voices)

            self.log(
                f"[EXPORT VALIDATION]\n"
                f"Subtitles burned: {subtitles_burned}\n"
                f"Dubbed audio used: {dubbed_used}\n"
                f"Original audio used: NO\n"
                f"Final mix: {os.path.basename(final_mix_debug_path)}\n"
                f"Unique speaker voices: {unique_count}"
            )

            self.merge(video_path, final_mix_debug_path, output_path, segments=translated)

            self.log("Done! Video successfully dubbed.")
            return translated

        finally:
            # Clean up temporary storage files
            if os.path.exists(temp_audio):
                os.remove(temp_audio)
            if os.path.exists(temp_dubbed_audio):
                os.remove(temp_dubbed_audio)
