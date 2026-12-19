import os
import time
import subprocess
import process_manager
import json
from typing import Dict, Any


class VideoAnalyzer:
    """
    Three-stage Video Analyzer to intelligently pre-configure the dubbing pipeline.
    Stage 1: FFprobe metadata
    Stage 2: Smart audio (language, rough speaker estimate, BGM heuristic)
    Stage 3: AI semantic analysis (frame samples + Gemini)
    """

    def __init__(self, ffprobe_path: str = "ffprobe", ffmpeg_path: str = "ffmpeg"):
        self.ffprobe_path = ffprobe_path
        self.ffmpeg_path = ffmpeg_path

    def analyze(
        self,
        video_path: str,
        project_data: Dict[str, Any],
        api_key: str = None,
        model_name: str = "gemini-3.5-flash-lite",
        force_semantic: bool = False,
        log_callback=None,
    ) -> Dict[str, Any]:
        """
        Executes the three-stage analysis pipeline and updates the project_data.
        Returns a Video Report dictionary.
        """
        report = {
            "Content": "Unknown",
            "Source Language": "Unknown",
            "Duration": "Unknown",
            "Resolution": "Unknown",
            "Frame Rate": "Unknown",
            "Speakers": "Unknown",
            "Background Music": "Unknown",
            "Hardcoded Subtitles": "Unknown",
            "Recommended Workflow": [],
            "Timings": {},
        }

        def _log(msg):
            if log_callback:
                log_callback(msg)

        # ==========================================
        # STAGE 1: FAST ANALYSIS (FFprobe)
        # ==========================================
        _log("[ANALYSIS] Starting Stage 1: Fast Analysis...")
        t0 = time.time()
        fast_stats = self._run_stage1_fast(video_path, _log)
        t1 = time.time()

        report["Duration"] = fast_stats.get("duration", "Unknown")
        report["Resolution"] = fast_stats.get("resolution", "Unknown")
        report["Frame Rate"] = fast_stats.get("fps", "Unknown")
        report["Timings"]["Stage 1"] = round(t1 - t0, 2)
        if fast_stats.get("duration_raw") is not None:
            project_data["source_video_duration"] = fast_stats["duration_raw"]

        _log(f"   -> Stage 1 completed in {report['Timings']['Stage 1']}s")

        # ==========================================
        # STAGE 2: SMART AUDIO ANALYSIS
        # ==========================================
        _log("[ANALYSIS] Starting Stage 2: Smart Audio Analysis (First 30s)...")
        t2 = time.time()
        audio_stats = self._run_stage2_smart_audio(video_path, _log)
        t3 = time.time()

        if audio_stats.get("language"):
            report["Source Language"] = audio_stats["language"]
            project_data["source_language"] = audio_stats["language"]
        if audio_stats.get("speakers") is not None:
            report["Speakers"] = str(audio_stats["speakers"])
        if audio_stats.get("bgm") is not None:
            report["Background Music"] = "Detected" if audio_stats["bgm"] else "None Detected"
        report["Timings"]["Stage 2"] = round(t3 - t2, 2)

        _log(f"   -> Stage 2 completed in {report['Timings']['Stage 2']}s")

        # ==========================================
        # STAGE 3: AI SEMANTIC ANALYSIS
        # ==========================================
        if force_semantic and api_key:
            _log("[ANALYSIS] Starting Stage 3: AI Semantic Analysis...")
            t4 = time.time()
            semantic_stats = self._run_stage3_semantic(video_path, api_key, model_name, _log)
            t5 = time.time()

            if semantic_stats.get("content"):
                report["Content"] = semantic_stats["content"]
            if semantic_stats.get("hardcoded_subs") is not None:
                report["Hardcoded Subtitles"] = "Yes" if semantic_stats["hardcoded_subs"] else "No"
            if semantic_stats.get("genre"):
                report["Genre"] = semantic_stats["genre"]
            if semantic_stats.get("recommended_mode"):
                report["AI Recommended Mode"] = semantic_stats["recommended_mode"]

            report["Timings"]["Stage 3"] = round(t5 - t4, 2)
            _log(f"   -> Stage 3 completed in {report['Timings']['Stage 3']}s")
        else:
            report["Timings"]["Stage 3"] = 0.0
            report["Content"] = "Generic Video"
            report["Hardcoded Subtitles"] = "Unknown"

        # Build recommendations based on findings
        workflow = []
        if report["Background Music"] == "Detected":
            workflow.append("Professional Dub Mode")
        if report["Speakers"] not in ["Unknown", "1", "0"]:
            workflow.append("Multi-Voice")
        if report.get("AI Recommended Mode"):
            workflow.append(report["AI Recommended Mode"])
        if (
            report["Source Language"] != "Unknown"
            and project_data.get("target_language")
            and str(project_data.get("target_language")).lower()
            == str(report["Source Language"]).lower()
        ):
            workflow.append("Same Language Detected (Warning)")
        if report.get("Hardcoded Subtitles") == "Yes":
            workflow.append("Hardcoded Subtitles Present")

        report["Recommended Workflow"] = workflow

        # Save into project
        project_data["video_report"] = report
        project_data["updated_at"] = time.time()

        return report

    def _run_stage1_fast(self, video_path: str, log_callback=None) -> Dict[str, Any]:
        stats = {}
        try:
            cmd = [
                self.ffprobe_path,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,codec_name",
                "-show_entries",
                "format=duration,bit_rate",
                "-of",
                "json",
                video_path,
            ]
            result = process_manager.run_ffprobe(cmd, log_callback=log_callback, check=True)
            data = json.loads(result.stdout)

            if "format" in data and "duration" in data["format"]:
                secs = float(data["format"]["duration"])
                mins = int(secs // 60)
                s = int(secs % 60)
                stats["duration"] = f"{mins}m {s}s"
                stats["duration_raw"] = secs

            if "streams" in data and len(data["streams"]) > 0:
                v = data["streams"][0]
                stats["resolution"] = f"{v.get('width', '?')}x{v.get('height', '?')}"
                if "r_frame_rate" in v:
                    num, den = v["r_frame_rate"].split("/")
                    fps = float(num) / float(den) if den != "0" else 0
                    stats["fps"] = f"{round(fps, 2)} fps"
                stats["codec"] = v.get("codec_name", "Unknown")

        except Exception:
            pass

        return stats

    def _run_stage2_smart_audio(self, video_path: str, log_callback=None) -> Dict[str, Any]:
        stats = {"language": None, "speakers": 1, "bgm": False}

        temp_audio = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "temp", "temp_analyzer_30s.wav"
        )
        os.makedirs(os.path.dirname(temp_audio), exist_ok=True)

        try:
            # 1. Extract first 30s of audio
            process_manager.run_ffmpeg(
                [
                    self.ffmpeg_path,
                    "-y",
                    "-i",
                    video_path,
                    "-t",
                    "30",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    temp_audio,
                ],
                log_callback=log_callback,
                check=True,
            )

            # 2. Whisper language detect
            try:
                from faster_whisper import WhisperModel

                model = WhisperModel("tiny", device="cpu", compute_type="int8")
                segments, info = model.transcribe(temp_audio, beam_size=1)
                stats["language"] = info.language
                segs = list(segments)
                # Rough multi-speaker heuristic: many short bursts with gaps
                if len(segs) > 8:
                    stats["speakers"] = "2+"
                elif len(segs) > 3:
                    stats["speakers"] = "1+"
                else:
                    stats["speakers"] = 1
            except Exception:
                pass

            # 3. BGM heuristic via ffmpeg silence / highpass energy ratio
            stats["bgm"] = self._detect_bgm_heuristic(temp_audio, log_callback)

        except Exception:
            stats["bgm"] = True  # safe default for dubbing
        finally:
            if os.path.exists(temp_audio):
                try:
                    os.remove(temp_audio)
                except Exception:
                    pass

        return stats

    def _detect_bgm_heuristic(self, audio_path: str, log_callback=None) -> bool:
        """
        Lightweight BGM detection:
        - Measure mean volume of full signal vs high-pass filtered residual.
        - If residual energy is significant relative to speech band, assume BGM.
        Falls back to True (safer for Professional Dub Mode).
        """
        try:
            # Overall mean volume
            r1 = process_manager.run_ffmpeg(
                [
                    self.ffmpeg_path,
                    "-i",
                    audio_path,
                    "-af",
                    "volumedetect",
                    "-f",
                    "null",
                    "-",
                ],
                log_callback=log_callback,
            )
            # High-pass residual (music/noise above speech fundamentals)
            r2 = process_manager.run_ffmpeg(
                [
                    self.ffmpeg_path,
                    "-i",
                    audio_path,
                    "-af",
                    "highpass=f=4000,volumedetect",
                    "-f",
                    "null",
                    "-",
                ],
                log_callback=log_callback,
            )

            def _mean_vol(stderr_text: str):
                for line in (stderr_text or "").splitlines():
                    if "mean_volume:" in line:
                        try:
                            return float(line.split("mean_volume:")[1].split("dB")[0].strip())
                        except Exception:
                            return None
                return None

            full = _mean_vol(getattr(r1, "stderr", "") or getattr(r1, "stdout", ""))
            high = _mean_vol(getattr(r2, "stderr", "") or getattr(r2, "stdout", ""))

            if full is None:
                return True
            if high is None:
                return True

            # high is less negative when more HF energy exists (music/FX)
            # e.g. full=-20dB, high=-35dB → likely music; high=-55dB → speech-only
            if high > full - 22:
                return True
            return False
        except Exception:
            return True

    def _run_stage3_semantic(
        self, video_path: str, api_key: str, model_name: str, log_callback=None
    ) -> Dict[str, Any]:
        """
        Sample 3 frames (start / mid / end), send to Gemini for content type,
        hardcoded-subtitle likelihood, and workflow recommendations.
        """
        stats = {
            "content": None,
            "hardcoded_subs": None,
            "genre": None,
            "recommended_mode": None,
        }

        def _log(msg):
            if log_callback:
                log_callback(msg)

        frame_paths = []
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
        os.makedirs(temp_dir, exist_ok=True)

        try:
            # Duration for sampling points
            duration = 30.0
            try:
                probe = process_manager.run_ffprobe(
                    [
                        self.ffprobe_path,
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        video_path,
                    ],
                    check=True,
                )
                duration = max(3.0, float(probe.stdout.strip()))
            except Exception:
                pass

            sample_times = [0.5, duration * 0.5, max(0.5, duration - 1.0)]
            for i, t in enumerate(sample_times):
                out_path = os.path.join(temp_dir, f"analyzer_frame_{i}.jpg")
                try:
                    process_manager.run_ffmpeg(
                        [
                            self.ffmpeg_path,
                            "-y",
                            "-ss",
                            f"{t:.2f}",
                            "-i",
                            video_path,
                            "-frames:v",
                            "1",
                            "-q:v",
                            "3",
                            out_path,
                        ],
                        check=True,
                    )
                    if os.path.exists(out_path):
                        frame_paths.append(out_path)
                except Exception:
                    pass

            if not frame_paths:
                _log("   -> Stage 3: no frames extracted; skipping semantic analysis.")
                return stats

            # Prefer new google.genai client if available; fall back to generativeai
            response_text = None
            prompt = (
                "You are analyzing frames from a video that will be auto-dubbed.\n"
                "Based on the attached screenshot(s), answer in pure JSON only:\n"
                "{\n"
                '  "content": "short label e.g. Interview, Drama, Gaming, Tutorial, News, Vlog, Music Video, Animation, Other",\n'
                '  "genre": "optional finer genre",\n'
                '  "hardcoded_subs": true/false (visible burned-in subtitle text on frames),\n'
                '  "recommended_mode": "one of: Professional Dub Mode, Documentary, Music Video, Podcast, Preserve Background",\n'
                '  "notes": "one short sentence"\n'
                "}\n"
            )

            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=api_key)
                parts = [prompt]
                for fp in frame_paths[:3]:
                    with open(fp, "rb") as f:
                        parts.append(
                            types.Part.from_bytes(data=f.read(), mime_type="image/jpeg")
                        )
                # The caller passes an API model ID resolved by dubber_core.
                # Do not downgrade Gemini 3.x to the retired 2.0 endpoint.
                mname = (model_name or "gemini-3.5-flash-lite").lower().replace(" ", "-")
                resp = client.models.generate_content(
                    model=mname,
                    contents=parts,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                response_text = getattr(resp, "text", None) or str(resp)
            except Exception as e1:
                _log(f"   -> Stage 3 genai client failed ({e1}); trying generativeai...")
                try:
                    import google.generativeai as genai_old

                    genai_old.configure(api_key=api_key)
                    mname = (model_name or "gemini-3.5-flash-lite").lower().replace(" ", "-")
                    model = genai_old.GenerativeModel(mname)
                    content_parts = [prompt]
                    for fp in frame_paths[:3]:
                        with open(fp, "rb") as f:
                            content_parts.append(
                                {"mime_type": "image/jpeg", "data": f.read()}
                            )
                    resp = model.generate_content(content_parts)
                    response_text = resp.text
                except Exception as e2:
                    _log(f"   -> Stage 3 semantic analysis failed: {e2}")
                    return stats

            if response_text:
                # Extract JSON
                text = response_text.strip()
                if "```" in text:
                    import re

                    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
                    if m:
                        text = m.group(1).strip()
                try:
                    data = json.loads(text)
                except Exception:
                    # Best-effort brace extract
                    start = text.find("{")
                    end = text.rfind("}")
                    if start >= 0 and end > start:
                        data = json.loads(text[start : end + 1])
                    else:
                        data = {}

                stats["content"] = data.get("content") or "Generic Video"
                stats["hardcoded_subs"] = bool(data.get("hardcoded_subs", False))
                stats["genre"] = data.get("genre")
                stats["recommended_mode"] = data.get("recommended_mode")
                if data.get("notes"):
                    _log(f"   -> AI notes: {data.get('notes')}")

        except Exception as e:
            if log_callback:
                log_callback(f"   -> Stage 3 error: {e}")
        finally:
            for fp in frame_paths:
                try:
                    if os.path.exists(fp):
                        os.remove(fp)
                except Exception:
                    pass

        return stats
