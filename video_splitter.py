"""
Split Videos Studio
Split long source videos into shorter clips for batch dubbing or export.
Modes: Equal Parts, Fixed Duration, Custom Ranges, Silence Gaps, Scene Changes.
"""

from __future__ import annotations

import os
import re
import threading
import subprocess
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import customtkinter as ctk
from tkinter import messagebox, filedialog

try:
    import process_manager
except Exception:
    process_manager = None

try:
    from dubber_core import DEFAULT_FFMPEG, DEFAULT_FFPROBE
except Exception:
    DEFAULT_FFMPEG = "ffmpeg"
    DEFAULT_FFPROBE = "ffprobe"


# ---------------------------------------------------------------------------
# Theme (matches app / Privacy Studio)
# ---------------------------------------------------------------------------
GOLD = "#FFC107"
RED = "#D32F2F"
GREEN = "#388E3C"
DARK_BG = "#0D0D0D"
CARD_BG = "#141414"
BORDER_GRAY = "#2E2E2E"
TEXT_GRAY = "#8E8E8E"
STUDIO_BG = "#0b0f19"
STUDIO_CARD = "#111827"
STUDIO_BORDER = "#1f2937"
STUDIO_TEXT = "#f8fafc"
STUDIO_MUTED = "#9ca3af"
STUDIO_ACCENT = "#38bdf8"
STUDIO_ACCENT_HOVER = "#7dd3fc"
STUDIO_GREEN = "#059669"
STUDIO_GREEN_HOVER = "#10b981"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_tool(preferred: str, fallback: str) -> str:
    if preferred and os.path.exists(preferred):
        return preferred
    return fallback


def format_timecode(seconds: float) -> str:
    """HH:MM:SS.mmm from seconds."""
    if seconds is None or seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def parse_timecode(value: str) -> float:
    """
    Parse 'SS', 'MM:SS', 'HH:MM:SS', or 'HH:MM:SS.mmm' into seconds.
    Raises ValueError on bad input.
    """
    text = (value or "").strip()
    if not text:
        raise ValueError("Empty timecode")
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    raise ValueError(f"Invalid timecode: {value}")


def format_duration_short(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


@dataclass
class SplitSegment:
    index: int
    start: float
    end: float
    label: str = ""
    selected: bool = True

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def display_name(self, base_name: str, zero_pad: int = 2) -> str:
        if self.label:
            return self.label
        return f"{base_name}_part{self.index:0{zero_pad}d}"


@dataclass
class SplitResult:
    ok: bool
    output_paths: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class VideoSplitterEngine:
    """Compute cut points and run FFmpeg splits."""

    def __init__(
        self,
        ffmpeg_path: Optional[str] = None,
        ffprobe_path: Optional[str] = None,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.ffmpeg_path = _resolve_tool(ffmpeg_path or DEFAULT_FFMPEG, "ffmpeg")
        self.ffprobe_path = _resolve_tool(ffprobe_path or DEFAULT_FFPROBE, "ffprobe")
        self.log_callback = log_callback

    def log(self, msg: str):
        if self.log_callback:
            try:
                self.log_callback(msg)
            except Exception:
                pass

    def get_duration(self, video_path: str) -> float:
        cmd = [
            self.ffprobe_path, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        try:
            if process_manager:
                result = process_manager.run_ffprobe(cmd, log_callback=None)
            else:
                result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            return float((result.stdout or "").strip())
        except Exception as e:
            self.log(f"[SPLIT] Failed to probe duration: {e}")
            return 0.0

    # ---- segment planners -------------------------------------------------

    def plan_equal_parts(self, duration: float, parts: int) -> List[SplitSegment]:
        parts = max(1, int(parts))
        if duration <= 0:
            return []
        if parts == 1:
            return [SplitSegment(1, 0.0, duration)]
        step = duration / parts
        segs: List[SplitSegment] = []
        for i in range(parts):
            start = i * step
            end = duration if i == parts - 1 else (i + 1) * step
            segs.append(SplitSegment(i + 1, start, end))
        return segs

    def plan_fixed_duration(self, duration: float, segment_seconds: float) -> List[SplitSegment]:
        segment_seconds = max(1.0, float(segment_seconds))
        if duration <= 0:
            return []
        segs: List[SplitSegment] = []
        start = 0.0
        idx = 1
        while start < duration - 0.05:
            end = min(duration, start + segment_seconds)
            segs.append(SplitSegment(idx, start, end))
            start = end
            idx += 1
        return segs

    def plan_custom_ranges(self, ranges: List[Tuple[float, float]], duration: float) -> List[SplitSegment]:
        segs: List[SplitSegment] = []
        idx = 1
        for start, end in ranges:
            start = max(0.0, float(start))
            end = min(duration, float(end)) if duration > 0 else float(end)
            if end <= start:
                continue
            segs.append(SplitSegment(idx, start, end))
            idx += 1
        return segs

    def plan_from_cut_points(self, duration: float, cut_points: List[float]) -> List[SplitSegment]:
        """cut_points are interior split times (seconds)."""
        if duration <= 0:
            return []
        points = sorted({0.0} | {max(0.0, min(duration, float(p))) for p in cut_points} | {duration})
        segs: List[SplitSegment] = []
        for i in range(len(points) - 1):
            start, end = points[i], points[i + 1]
            if end - start < 0.05:
                continue
            segs.append(SplitSegment(len(segs) + 1, start, end))
        return segs

    def detect_silence_cuts(
        self,
        video_path: str,
        noise_db: float = -35.0,
        min_silence: float = 0.8,
        min_segment: float = 5.0,
        cancel_flag: Optional[Callable[[], bool]] = None,
    ) -> List[float]:
        """
        Return interior cut points at the middle of long silence gaps.
        Uses FFmpeg silencedetect.
        """
        duration = self.get_duration(video_path)
        if duration <= 0:
            return []

        cmd = [
            self.ffmpeg_path, "-hide_banner", "-i", video_path,
            "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
            "-f", "null", "-",
        ]
        self.log("[SPLIT] Scanning for silence gaps...")
        try:
            if process_manager:
                result = process_manager.run_ffmpeg(cmd, log_callback=None)
                text = (result.stdout or "") + "\n" + (result.stderr or "")
            else:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
                )
                text = (result.stdout or "") + "\n" + (result.stderr or "")
        except Exception as e:
            self.log(f"[SPLIT] Silence detect failed: {e}")
            return []

        if cancel_flag and cancel_flag():
            return []

        starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", text)]
        ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", text)]
        cuts: List[float] = []
        # Pair start/end
        pairs = []
        si = ei = 0
        while si < len(starts) and ei < len(ends):
            if ends[ei] >= starts[si]:
                pairs.append((starts[si], ends[ei]))
                si += 1
                ei += 1
            else:
                ei += 1

        last_cut = 0.0
        for s, e in pairs:
            mid = (s + e) / 2.0
            if mid - last_cut < min_segment:
                continue
            if duration - mid < min_segment:
                continue
            cuts.append(mid)
            last_cut = mid

        self.log(f"[SPLIT] Silence scan found {len(cuts)} cut point(s).")
        return cuts

    def detect_scene_cuts(
        self,
        video_path: str,
        threshold: float = 0.35,
        min_segment: float = 5.0,
        cancel_flag: Optional[Callable[[], bool]] = None,
    ) -> List[float]:
        """
        Return interior cut points at scene changes via FFmpeg select+showinfo.
        """
        duration = self.get_duration(video_path)
        if duration <= 0:
            return []

        # scdet is simpler when available; fall back to select+showinfo
        cmd = [
            self.ffmpeg_path, "-hide_banner", "-i", video_path,
            "-filter:v", f"select='gt(scene,{threshold})',showinfo",
            "-f", "null", "-",
        ]
        self.log(f"[SPLIT] Scanning for scene changes (threshold={threshold})...")
        try:
            if process_manager:
                result = process_manager.run_ffmpeg(cmd, log_callback=None)
                text = (result.stdout or "") + "\n" + (result.stderr or "")
            else:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
                )
                text = (result.stdout or "") + "\n" + (result.stderr or "")
        except Exception as e:
            self.log(f"[SPLIT] Scene detect failed: {e}")
            return []

        if cancel_flag and cancel_flag():
            return []

        # pts_time:N.NN or pts_time: N.NN
        times = [float(x) for x in re.findall(r"pts_time[:\s]+([0-9.]+)", text)]
        cuts: List[float] = []
        last_cut = 0.0
        for t in times:
            if t <= 0.5 or t >= duration - 0.5:
                continue
            if t - last_cut < min_segment:
                continue
            if duration - t < min_segment:
                continue
            cuts.append(t)
            last_cut = t

        self.log(f"[SPLIT] Scene scan found {len(cuts)} cut point(s).")
        return cuts

    # ---- export -----------------------------------------------------------

    def split_video(
        self,
        video_path: str,
        segments: List[SplitSegment],
        output_dir: str,
        copy_streams: bool = True,
        naming_prefix: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        cancel_flag: Optional[Callable[[], bool]] = None,
    ) -> SplitResult:
        if not os.path.isfile(video_path):
            return SplitResult(False, errors=[f"Video not found: {video_path}"])

        os.makedirs(output_dir, exist_ok=True)
        base = naming_prefix or os.path.splitext(os.path.basename(video_path))[0]
        # Sanitize for filesystem
        base = re.sub(r'[<>:"/\\|?*]', "_", base).strip() or "clip"
        selected = [s for s in segments if s.selected and s.duration > 0.05]
        if not selected:
            return SplitResult(False, errors=["No segments selected to export."])

        zero_pad = max(2, len(str(len(selected))))
        outputs: List[str] = []
        errors: List[str] = []
        total = len(selected)

        for i, seg in enumerate(selected):
            if cancel_flag and cancel_flag():
                errors.append("Cancelled by user.")
                break

            name = seg.display_name(base, zero_pad)
            name = re.sub(r'[<>:"/\\|?*]', "_", name)
            out_path = os.path.join(output_dir, f"{name}.mp4")
            # Avoid overwrite of unrelated files by uniquifying if needed
            if os.path.exists(out_path):
                stem = name
                n = 2
                while os.path.exists(out_path):
                    out_path = os.path.join(output_dir, f"{stem}_{n}.mp4")
                    n += 1

            if progress_callback:
                progress_callback(i, total, f"Exporting part {i + 1}/{total}...")

            ok, err = self._export_one(video_path, seg.start, seg.duration, out_path, copy_streams)
            if ok:
                outputs.append(out_path)
                self.log(f"[SPLIT] Saved: {os.path.basename(out_path)} ({format_duration_short(seg.duration)})")
            else:
                errors.append(f"Part {seg.index}: {err}")
                self.log(f"[SPLIT] Failed part {seg.index}: {err}")

        if progress_callback:
            progress_callback(total, total, "Done" if outputs else "Failed")

        return SplitResult(ok=bool(outputs) and not (cancel_flag and cancel_flag() and not outputs),
                           output_paths=outputs, errors=errors)

    def _export_one(
        self,
        video_path: str,
        start: float,
        duration: float,
        out_path: str,
        copy_streams: bool,
    ) -> Tuple[bool, str]:
        # Accurate seek: -ss after -i; for speed with copy, -ss before -i
        if copy_streams:
            cmd = [
                self.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start:.3f}",
                "-i", video_path,
                "-t", f"{duration:.3f}",
                "-c", "copy",
                "-avoid_negative_ts", "make_zero",
                "-movflags", "+faststart",
                out_path,
            ]
        else:
            cmd = [
                self.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start:.3f}",
                "-i", video_path,
                "-t", f"{duration:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                out_path,
            ]

        try:
            if process_manager:
                result = process_manager.run_ffmpeg(cmd, log_callback=None)
            else:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
                )
            if result.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
                err = (getattr(result, "stderr", None) or getattr(result, "stdout", None) or "FFmpeg failed")
                # Retry with re-encode if copy failed
                if copy_streams:
                    self.log("[SPLIT] Stream copy failed — retrying with re-encode...")
                    return self._export_one(video_path, start, duration, out_path, copy_streams=False)
                return False, str(err)[:300]
            return True, ""
        except Exception as e:
            if copy_streams:
                try:
                    return self._export_one(video_path, start, duration, out_path, copy_streams=False)
                except Exception as e2:
                    return False, str(e2)
            return False, str(e)


# ---------------------------------------------------------------------------
# UI Window
# ---------------------------------------------------------------------------

class SplitVideosWindow(ctk.CTkToplevel):
    """Interactive video splitter with preview list and export options."""

    MODES = [
        "Equal_parts",
        "fixed_duration",
        "custom_ranges",
        "silence",
        "scenes",
    ]
    MODE_LABELS = {
        "equal_parts": "Equal Parts",
        "fixed_duration": "Fixed Duration",
        "custom_ranges": "Custom Ranges",
        "silence": "Silence Gaps",
        "scenes": "Scene Changes",
    }

    def __init__(self, parent, video_path: str):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path

        self.title("✂️ Split Videos")
        self.geometry("980x680")
        self.minsize(860, 560)
        self.configure(fg_color=STUDIO_BG)
        self.transient(parent)
        try:
            self.grab_set()
        except Exception:
            pass

        self.engine = VideoSplitterEngine(
            log_callback=lambda m: self._ui_log(m)
        )
        self.base_name = os.path.splitext(os.path.basename(video_path))[0]
        parent_dir = os.path.dirname(video_path)
        default_out = os.path.join(parent_dir, f"{self.base_name}_split")
        self.output_dir = default_out

        self.duration = 0.0
        self.segments: List[SplitSegment] = []
        self.custom_rows: List[dict] = []
        self.is_busy = False
        self.cancel_requested = False
        self.segment_vars: List[ctk.BooleanVar] = []

        self._build_ui()
        self.after(50, self._load_duration)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        # Top bar
        top = ctk.CTkFrame(self, fg_color=STUDIO_CARD, border_color=STUDIO_BORDER, border_width=1, height=52)
        top.pack(fill="x", padx=10, pady=(10, 6))
        top.pack_propagate(False)

        ctk.CTkLabel(
            top, text="✂️  SPLIT VIDEOS",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=GOLD
        ).pack(side="left", padx=14)

        self.lbl_source = ctk.CTkLabel(
            top, text=os.path.basename(self.video_path),
            font=ctk.CTkFont(size=11), text_color=STUDIO_MUTED
        )
        self.lbl_source.pack(side="left", padx=8)

        self.lbl_duration = ctk.CTkLabel(
            top, text="Duration: …",
            font=ctk.CTkFont(size=11, weight="bold"), text_color=STUDIO_ACCENT
        )
        self.lbl_duration.pack(side="right", padx=14)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=10, pady=4)

        # Left: settings
        left = ctk.CTkFrame(body, fg_color=STUDIO_CARD, border_color=STUDIO_BORDER, border_width=1, width=340)
        left.pack(side="left", fill="y", padx=(0, 6))
        left.pack_propagate(False)

        ctk.CTkLabel(
            left, text="⚙ SPLIT SETTINGS",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=STUDIO_TEXT
        ).pack(anchor="w", padx=12, pady=(12, 6))

        # Mode selector
        mode_row = ctk.CTkFrame(left, fg_color="transparent")
        mode_row.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(mode_row, text="Mode:", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT, width=90, anchor="w").pack(side="left")
        self.mode_var = ctk.StringVar(value=self.MODE_LABELS["equal_parts"])
        self.mode_menu = ctk.CTkOptionMenu(
            mode_row,
            values=list(self.MODE_LABELS.values()),
            variable=self.mode_var,
            width=200,
            command=self._on_mode_changed,
        )
        self.mode_menu.pack(side="left", fill="x", expand=True)

        # Mode-specific params container
        self.params_frame = ctk.CTkFrame(left, fg_color="#181d2a", corner_radius=8)
        self.params_frame.pack(fill="x", padx=12, pady=8)

        # Equal parts
        self.frame_equal = ctk.CTkFrame(self.params_frame, fg_color="transparent")
        ctk.CTkLabel(self.frame_equal, text="Number of parts:", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(10, 2))
        self.entry_parts = ctk.CTkEntry(self.frame_equal, height=28, placeholder_text="e.g. 4")
        self.entry_parts.pack(fill="x", padx=10, pady=(0, 10))
        self.entry_parts.insert(0, "4")

        # Fixed duration
        self.frame_fixed = ctk.CTkFrame(self.params_frame, fg_color="transparent")
        ctk.CTkLabel(self.frame_fixed, text="Segment length:", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(10, 2))
        fixed_row = ctk.CTkFrame(self.frame_fixed, fg_color="transparent")
        fixed_row.pack(fill="x", padx=10, pady=(0, 4))
        self.entry_seg_len = ctk.CTkEntry(fixed_row, height=28, width=100, placeholder_text="10")
        self.entry_seg_len.pack(side="left")
        self.entry_seg_len.insert(0, "10")
        self.unit_menu = ctk.CTkOptionMenu(fixed_row, values=["Minutes", "Seconds"], width=110)
        self.unit_menu.pack(side="left", padx=8)
        self.unit_menu.set("Minutes")
        ctk.CTkLabel(
            self.frame_fixed, text="Each clip will be this long (last may be shorter).",
            font=ctk.CTkFont(size=10), text_color=STUDIO_MUTED
        ).pack(anchor="w", padx=10, pady=(0, 10))

        # Custom ranges
        self.frame_custom = ctk.CTkFrame(self.params_frame, fg_color="transparent")
        ctk.CTkLabel(
            self.frame_custom, text="Start → End ranges (timecode or seconds):",
            font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT
        ).pack(anchor="w", padx=10, pady=(10, 4))
        self.custom_list = ctk.CTkScrollableFrame(self.frame_custom, fg_color=DARK_BG, height=140)
        self.custom_list.pack(fill="x", padx=10, pady=2)
        btn_custom_row = ctk.CTkFrame(self.frame_custom, fg_color="transparent")
        btn_custom_row.pack(fill="x", padx=10, pady=(4, 10))
        ctk.CTkButton(
            btn_custom_row, text="+ Add Range", height=26, width=100,
            fg_color=STUDIO_GREEN, hover_color=STUDIO_GREEN_HOVER, text_color="white",
            font=ctk.CTkFont(size=11), command=self._add_custom_range
        ).pack(side="left")
        ctk.CTkButton(
            btn_custom_row, text="Clear", height=26, width=70,
            fg_color="transparent", border_width=1, border_color=BORDER_GRAY,
            text_color=STUDIO_MUTED, font=ctk.CTkFont(size=11),
            command=self._clear_custom_ranges
        ).pack(side="left", padx=6)

        # Silence
        self.frame_silence = ctk.CTkFrame(self.params_frame, fg_color="transparent")
        ctk.CTkLabel(self.frame_silence, text="Min silence (sec):", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(10, 2))
        self.entry_silence_dur = ctk.CTkEntry(self.frame_silence, height=28)
        self.entry_silence_dur.pack(fill="x", padx=10, pady=(0, 6))
        self.entry_silence_dur.insert(0, "0.8")
        ctk.CTkLabel(self.frame_silence, text="Noise threshold (dB):", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(2, 2))
        self.entry_noise_db = ctk.CTkEntry(self.frame_silence, height=28)
        self.entry_noise_db.pack(fill="x", padx=10, pady=(0, 6))
        self.entry_noise_db.insert(0, "-35")
        ctk.CTkLabel(self.frame_silence, text="Min segment (sec):", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(2, 2))
        self.entry_min_seg_silence = ctk.CTkEntry(self.frame_silence, height=28)
        self.entry_min_seg_silence.pack(fill="x", padx=10, pady=(0, 10))
        self.entry_min_seg_silence.insert(0, "15")

        # Scenes
        self.frame_scenes = ctk.CTkFrame(self.params_frame, fg_color="transparent")
        ctk.CTkLabel(self.frame_scenes, text="Scene sensitivity (0.1–0.9):", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(10, 2))
        self.entry_scene_thr = ctk.CTkEntry(self.frame_scenes, height=28)
        self.entry_scene_thr.pack(fill="x", padx=10, pady=(0, 6))
        self.entry_scene_thr.insert(0, "0.35")
        ctk.CTkLabel(self.frame_scenes, text="Min segment (sec):", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(2, 2))
        self.entry_min_seg_scene = ctk.CTkEntry(self.frame_scenes, height=28)
        self.entry_min_seg_scene.pack(fill="x", padx=10, pady=(0, 10))
        self.entry_min_seg_scene.insert(0, "10")

        # Show default mode frame
        self.frame_equal.pack(fill="x")

        # Output options
        out_card = ctk.CTkFrame(left, fg_color="#181d2a", corner_radius=8)
        out_card.pack(fill="x", padx=12, pady=6)
        ctk.CTkLabel(out_card, text="Output folder:", font=ctk.CTkFont(size=11), text_color=STUDIO_TEXT).pack(anchor="w", padx=10, pady=(10, 2))
        out_row = ctk.CTkFrame(out_card, fg_color="transparent")
        out_row.pack(fill="x", padx=10, pady=(0, 4))
        self.entry_outdir = ctk.CTkEntry(out_row, height=28)
        self.entry_outdir.pack(side="left", fill="x", expand=True)
        self.entry_outdir.insert(0, self.output_dir)
        ctk.CTkButton(
            out_row, text="…", width=36, height=28,
            command=self._browse_outdir
        ).pack(side="left", padx=(6, 0))

        self.copy_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            out_card, text="Fast split (stream copy, no re-encode)",
            variable=self.copy_var, font=ctk.CTkFont(size=11),
            text_color=STUDIO_TEXT
        ).pack(anchor="w", padx=10, pady=4)

        self.add_queue_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            out_card, text="Add split clips to dubbing queue",
            variable=self.add_queue_var, font=ctk.CTkFont(size=11),
            text_color=STUDIO_TEXT
        ).pack(anchor="w", padx=10, pady=(0, 10))

        # Action buttons
        act = ctk.CTkFrame(left, fg_color="transparent")
        act.pack(fill="x", padx=12, pady=10)
        self.btn_preview = ctk.CTkButton(
            act, text="🔍 Preview Segments", height=34,
            fg_color="transparent", border_width=1, border_color=GOLD,
            text_color=GOLD, font=ctk.CTkFont(size=12, weight="bold"),
            command=self.preview_segments
        )
        self.btn_preview.pack(fill="x", pady=3)
        self.btn_split = ctk.CTkButton(
            act, text="✂️ Split Video", height=38,
            fg_color=GOLD, hover_color="#ffd54f", text_color="black",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.start_split
        )
        self.btn_split.pack(fill="x", pady=3)
        self.btn_cancel = ctk.CTkButton(
            act, text="Cancel", height=28,
            fg_color="transparent", border_width=1, border_color=RED,
            text_color=RED, font=ctk.CTkFont(size=11),
            command=self.request_cancel, state="disabled"
        )
        self.btn_cancel.pack(fill="x", pady=3)

        self.progress = ctk.CTkProgressBar(left, height=8, progress_color=GOLD)
        self.progress.pack(fill="x", padx=12, pady=(4, 2))
        self.progress.set(0)
        self.lbl_status = ctk.CTkLabel(left, text="Ready", font=ctk.CTkFont(size=10), text_color=STUDIO_MUTED)
        self.lbl_status.pack(anchor="w", padx=12, pady=(0, 10))

        # Right: segment list + log
        right = ctk.CTkFrame(body, fg_color=STUDIO_CARD, border_color=STUDIO_BORDER, border_width=1)
        right.pack(side="left", fill="both", expand=True)

        hdr = ctk.CTkFrame(right, fg_color="transparent")
        hdr.pack(fill="x", padx=12, pady=(12, 4))
        ctk.CTkLabel(
            hdr, text="📋 SEGMENT PREVIEW",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=STUDIO_TEXT
        ).pack(side="left")
        self.lbl_seg_count = ctk.CTkLabel(hdr, text="0 parts", font=ctk.CTkFont(size=11), text_color=STUDIO_ACCENT)
        self.lbl_seg_count.pack(side="right")

        sel_row = ctk.CTkFrame(right, fg_color="transparent")
        sel_row.pack(fill="x", padx=12, pady=2)
        ctk.CTkButton(
            sel_row, text="Select All", width=90, height=24, font=ctk.CTkFont(size=10),
            fg_color="transparent", border_width=1, border_color=BORDER_GRAY,
            command=lambda: self._set_all_selected(True)
        ).pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            sel_row, text="Select None", width=90, height=24, font=ctk.CTkFont(size=10),
            fg_color="transparent", border_width=1, border_color=BORDER_GRAY,
            command=lambda: self._set_all_selected(False)
        ).pack(side="left")

        self.seg_list = ctk.CTkScrollableFrame(right, fg_color=DARK_BG)
        self.seg_list.pack(fill="both", expand=True, padx=12, pady=6)

        ctk.CTkLabel(
            right, text="LOG",
            font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD
        ).pack(anchor="w", padx=12, pady=(4, 2))
        self.log_box = ctk.CTkTextbox(
            right, height=120, fg_color=DARK_BG, text_color="#00FF00",
            font=ctk.CTkFont(family="Consolas", size=11)
        )
        self.log_box.pack(fill="x", padx=12, pady=(0, 12))
        self.log_box.insert("end", "[SPLIT] Ready. Choose a mode and preview segments.\n")
        self.log_box.configure(state="disabled")

        # Bottom close
        bot = ctk.CTkFrame(self, fg_color="transparent")
        bot.pack(fill="x", padx=10, pady=(0, 10))
        ctk.CTkButton(
            bot, text="Close", width=100, height=30,
            fg_color="transparent", border_width=1, border_color=BORDER_GRAY,
            text_color="white", command=self.destroy
        ).pack(side="right")
        ctk.CTkButton(
            bot, text="Browse Other Video…", width=150, height=30,
            fg_color="transparent", border_width=1, border_color=GOLD,
            text_color=GOLD, command=self._browse_video
        ).pack(side="left")

        self._add_custom_range()

    def _load_duration(self):
        try:
            if hasattr(self.parent, "get_video_duration"):
                self.duration = float(self.parent.get_video_duration(self.video_path) or 0)
            if self.duration <= 0:
                self.duration = self.engine.get_duration(self.video_path)
        except Exception:
            self.duration = self.engine.get_duration(self.video_path)

        self.lbl_duration.configure(text=f"Duration: {format_duration_short(self.duration)}")
        self._ui_log(f"[SPLIT] Loaded: {os.path.basename(self.video_path)} ({format_duration_short(self.duration)})")
        # Auto-preview equal parts
        self.preview_segments()

    def _mode_key(self) -> str:
        label = self.mode_var.get()
        for k, v in self.MODE_LABELS.items():
            if v == label:
                return k
        return "equal_parts"

    def _on_mode_changed(self, _=None):
        for f in (self.frame_equal, self.frame_fixed, self.frame_custom, self.frame_silence, self.frame_scenes):
            f.pack_forget()
        key = self._mode_key()
        mapping = {
            "equal_parts": self.frame_equal,
            "fixed_duration": self.frame_fixed,
            "custom_ranges": self.frame_custom,
            "silence": self.frame_silence,
            "scenes": self.frame_scenes,
        }
        mapping.get(key, self.frame_equal).pack(fill="x")

    def _browse_outdir(self):
        path = filedialog.askdirectory(title="Select Output Folder", initialdir=self.entry_outdir.get() or os.path.dirname(self.video_path))
        if path:
            self.entry_outdir.delete(0, "end")
            self.entry_outdir.insert(0, path)
            self.output_dir = path

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select Video to Split",
            filetypes=[("Video Files", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"), ("All Files", "*.*")],
        )
        if not path:
            return
        self.video_path = path
        self.base_name = os.path.splitext(os.path.basename(path))[0]
        parent_dir = os.path.dirname(path)
        self.entry_outdir.delete(0, "end")
        self.entry_outdir.insert(0, os.path.join(parent_dir, f"{self.base_name}_split"))
        self.lbl_source.configure(text=os.path.basename(path))
        self._load_duration()

    def _add_custom_range(self):
        row = ctk.CTkFrame(self.custom_list, fg_color="transparent")
        row.pack(fill="x", pady=2)
        e_start = ctk.CTkEntry(row, width=90, height=24, placeholder_text="0:00")
        e_start.pack(side="left", padx=2)
        ctk.CTkLabel(row, text="→", text_color=STUDIO_MUTED).pack(side="left")
        e_end = ctk.CTkEntry(row, width=90, height=24, placeholder_text="1:00")
        e_end.pack(side="left", padx=2)
        btn = ctk.CTkButton(
            row, text="✕", width=28, height=24,
            fg_color="transparent", text_color=RED,
            command=lambda r=row: self._remove_custom_row(r)
        )
        btn.pack(side="left", padx=4)
        self.custom_rows.append({"frame": row, "start": e_start, "end": e_end})

    def _remove_custom_row(self, frame):
        self.custom_rows = [r for r in self.custom_rows if r["frame"] is not frame]
        frame.destroy()

    def _clear_custom_ranges(self):
        for r in list(self.custom_rows):
            r["frame"].destroy()
        self.custom_rows.clear()
        self._add_custom_range()

    def _ui_log(self, msg: str):
        def _do():
            try:
                self.log_box.configure(state="normal")
                self.log_box.insert("end", msg.rstrip() + "\n")
                self.log_box.see("end")
                self.log_box.configure(state="disabled")
            except Exception:
                pass
        try:
            self.after(0, _do)
        except Exception:
            pass

    def _set_status(self, text: str, pct: Optional[float] = None):
        def _do():
            try:
                self.lbl_status.configure(text=text)
                if pct is not None:
                    self.progress.set(max(0.0, min(1.0, pct)))
            except Exception:
                pass
        try:
            self.after(0, _do)
        except Exception:
            pass

    def _set_busy(self, busy: bool):
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        cancel_state = "normal" if busy else "disabled"
        try:
            self.btn_preview.configure(state=state)
            self.btn_split.configure(state=state)
            self.btn_cancel.configure(state=cancel_state)
        except Exception:
            pass

    def request_cancel(self):
        self.cancel_requested = True
        self._ui_log("[SPLIT] Cancel requested…")
        self._set_status("Cancelling…")

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------
    def _compute_segments_sync(self) -> List[SplitSegment]:
        key = self._mode_key()
        duration = self.duration
        if duration <= 0:
            duration = self.engine.get_duration(self.video_path)
            self.duration = duration

        if key == "equal_parts":
            try:
                parts = max(1, int(float(self.entry_parts.get().strip() or "2")))
            except ValueError:
                parts = 2
            return self.engine.plan_equal_parts(duration, parts)

        if key == "fixed_duration":
            try:
                val = float(self.entry_seg_len.get().strip() or "10")
            except ValueError:
                val = 10.0
            unit = self.unit_menu.get()
            seconds = val * 60.0 if unit == "Minutes" else val
            return self.engine.plan_fixed_duration(duration, seconds)

        if key == "custom_ranges":
            ranges = []
            for r in self.custom_rows:
                try:
                    start = parse_timecode(r["start"].get())
                    end = parse_timecode(r["end"].get())
                    ranges.append((start, end))
                except ValueError:
                    continue
            return self.engine.plan_custom_ranges(ranges, duration)

        if key == "silence":
            try:
                min_sil = float(self.entry_silence_dur.get().strip() or "0.8")
                noise = float(self.entry_noise_db.get().strip() or "-35")
                min_seg = float(self.entry_min_seg_silence.get().strip() or "15")
            except ValueError:
                min_sil, noise, min_seg = 0.8, -35.0, 15.0
            cuts = self.engine.detect_silence_cuts(
                self.video_path,
                noise_db=noise,
                min_silence=min_sil,
                min_segment=min_seg,
                cancel_flag=lambda: self.cancel_requested,
            )
            return self.engine.plan_from_cut_points(duration, cuts)

        if key == "scenes":
            try:
                thr = float(self.entry_scene_thr.get().strip() or "0.35")
                min_seg = float(self.entry_min_seg_scene.get().strip() or "10")
            except ValueError:
                thr, min_seg = 0.35, 10.0
            thr = max(0.05, min(0.95, thr))
            cuts = self.engine.detect_scene_cuts(
                self.video_path,
                threshold=thr,
                min_segment=min_seg,
                cancel_flag=lambda: self.cancel_requested,
            )
            return self.engine.plan_from_cut_points(duration, cuts)

        return []

    def preview_segments(self):
        if self.is_busy:
            return
        key = self._mode_key()
        needs_scan = key in ("silence", "scenes")
        self.cancel_requested = False

        def work():
            self.after(0, lambda: self._set_busy(True))
            self._set_status("Analyzing…" if needs_scan else "Building preview…", 0.15)
            try:
                segs = self._compute_segments_sync()
            except Exception as e:
                segs = []
                self._ui_log(f"[SPLIT] Preview error: {e}")
            self.segments = segs
            self.after(0, self._render_segments)
            self.after(0, lambda: self._set_busy(False))
            self._set_status(f"Preview: {len(segs)} part(s)", 1.0 if segs else 0.0)

        if needs_scan:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()

    def _render_segments(self):
        for w in self.seg_list.winfo_children():
            w.destroy()
        self.segment_vars = []

        if not self.segments:
            ctk.CTkLabel(
                self.seg_list, text="No segments. Adjust settings and preview again.",
                text_color=STUDIO_MUTED, font=ctk.CTkFont(size=12)
            ).pack(pady=20)
            self.lbl_seg_count.configure(text="0 parts")
            return

        total_sel = sum(s.duration for s in self.segments)
        self.lbl_seg_count.configure(text=f"{len(self.segments)} parts · {format_duration_short(total_sel)}")

        for seg in self.segments:
            row = ctk.CTkFrame(self.seg_list, fg_color="#1a1f2e", corner_radius=6)
            row.pack(fill="x", pady=3, padx=2)
            var = ctk.BooleanVar(value=seg.selected)

            def _toggle(v=var, s=seg):
                s.selected = bool(v.get())

            cb = ctk.CTkCheckBox(
                row, text="", width=22, variable=var,
                command=_toggle, fg_color=GOLD, border_color=GOLD
            )
            cb.pack(side="left", padx=8, pady=8)
            self.segment_vars.append(var)

            info = (
                f"Part {seg.index:02d}   "
                f"{format_timecode(seg.start)}  →  {format_timecode(seg.end)}   "
                f"({format_duration_short(seg.duration)})"
            )
            ctk.CTkLabel(
                row, text=info, font=ctk.CTkFont(family="Consolas", size=12),
                text_color=STUDIO_TEXT, anchor="w"
            ).pack(side="left", fill="x", expand=True, padx=4)

        self._ui_log(f"[SPLIT] Preview ready: {len(self.segments)} segment(s).")

    def _set_all_selected(self, value: bool):
        for seg, var in zip(self.segments, self.segment_vars):
            seg.selected = value
            var.set(value)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def start_split(self):
        if self.is_busy:
            return
        if not self.segments:
            self.preview_segments()
            # wait a tick if async
            if self._mode_key() in ("silence", "scenes"):
                messagebox.showinfo("Split Videos", "Run Preview first for silence/scene modes, then Split.")
                return
            if not self.segments:
                messagebox.showwarning("Split Videos", "No segments to export. Check your settings.")
                return

        selected = [s for s in self.segments if s.selected]
        if not selected:
            messagebox.showwarning("Split Videos", "Select at least one segment.")
            return

        out_dir = self.entry_outdir.get().strip()
        if not out_dir:
            messagebox.showwarning("Split Videos", "Choose an output folder.")
            return

        self.output_dir = out_dir
        self.cancel_requested = False
        copy_streams = bool(self.copy_var.get())
        add_queue = bool(self.add_queue_var.get())

        def work():
            self.after(0, lambda: self._set_busy(True))
            self._set_status("Splitting…", 0.0)
            self._ui_log(f"[SPLIT] Exporting {len(selected)} clip(s) → {out_dir}")

            def on_prog(done, total, msg):
                pct = (done / total) if total else 0
                self._set_status(msg, pct)

            result = self.engine.split_video(
                self.video_path,
                self.segments,
                out_dir,
                copy_streams=copy_streams,
                naming_prefix=self.base_name,
                progress_callback=on_prog,
                cancel_flag=lambda: self.cancel_requested,
            )

            def finish():
                self._set_busy(False)
                if result.output_paths:
                    self._set_status(f"Done — {len(result.output_paths)} file(s)", 1.0)
                    self._ui_log(f"[SPLIT] Success: {len(result.output_paths)} clip(s) saved.")
                    if result.errors:
                        for e in result.errors:
                            self._ui_log(f"[SPLIT] Warning: {e}")
                    if add_queue and hasattr(self.parent, "add_paths_to_queue"):
                        self.parent.add_paths_to_queue(result.output_paths)
                        self._ui_log(f"[SPLIT] Added {len(result.output_paths)} clip(s) to queue.")
                    elif add_queue:
                        # Fallback: push into parent.queue manually
                        self._add_to_parent_queue(result.output_paths)
                    messagebox.showinfo(
                        "Split Complete",
                        f"Saved {len(result.output_paths)} clip(s) to:\n{out_dir}"
                    )
                else:
                    self._set_status("Failed", 0.0)
                    err = "\n".join(result.errors) if result.errors else "Unknown error"
                    self._ui_log(f"[SPLIT] Failed: {err}")
                    messagebox.showerror("Split Failed", err)

            self.after(0, finish)

        threading.Thread(target=work, daemon=True).start()

    def _add_to_parent_queue(self, paths: List[str]):
        try:
            queue = getattr(self.parent, "queue", None)
            if queue is None:
                return
            existing = {item.get("path") for item in queue}
            for p in paths:
                if p in existing or not os.path.exists(p):
                    continue
                queue.append({
                    "name": os.path.basename(p),
                    "path": p,
                    "progress": 0.0,
                    "status": "Queued",
                    "type": "file",
                    "widgets": {},
                })
            if hasattr(self.parent, "render_queue"):
                self.parent.render_queue()
            if hasattr(self.parent, "write_log"):
                self.parent.write_log(f"[SPLIT] Added {len(paths)} clip(s) to queue.")
        except Exception as e:
            self._ui_log(f"[SPLIT] Could not add to queue: {e}")
