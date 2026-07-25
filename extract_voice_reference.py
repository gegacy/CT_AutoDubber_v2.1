"""
Extract a clean VoxCPM voice-clone reference from a movie/video clip.

Usage examples:
  python extract_voice_reference.py --video "D:\\Movies\\khmer_film.mp4" --start 12.5 --end 22.0
  python extract_voice_reference.py --video "clip.mp4" --start 60 --duration 8 --transcribe

Output:
  characters/voice_refs/<name>_ref.wav
  characters/voice_refs/<name>_ref.txt   (transcript, auto or placeholder)
"""

from __future__ import annotations

import argparse
import os
import sys
import json

import process_manager
from dubber_core import DEFAULT_FFMPEG, DEFAULT_FFPROBE


def get_ffmpeg() -> str:
    return DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"


def get_ffprobe() -> str:
    return DEFAULT_FFPROBE if os.path.exists(DEFAULT_FFPROBE) else "ffprobe"


def extract_segment(
    video_path: str,
    out_wav: str,
    start: float,
    duration: float,
    denoise: bool = True,
) -> None:
    """Extract mono 16 kHz WAV suitable for VoxCPM cloning."""
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    ffmpeg = get_ffmpeg()

    af_parts = ["highpass=f=80", "lowpass=f=8000"]
    if denoise:
        af_parts.append("afftdn=nf=-25")
    af_parts.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    af = ",".join(af_parts)

    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-af", af,
        out_wav,
    ]
    result = process_manager.run_ffmpeg(cmd)
    if result.returncode != 0 or not os.path.exists(out_wav):
        err = (result.stderr or result.stdout or "unknown error").strip()
        raise RuntimeError(f"FFmpeg extract failed:\n{err}")


def transcribe_khmer(wav_path: str) -> str:
    """Transcribe reference audio with faster-whisper (language=km)."""
    from faster_whisper import WhisperModel

    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, info = model.transcribe(wav_path, language="km", beam_size=5)
    text = " ".join(s.text.strip() for s in segments if s.text).strip()
    print(f"[WHISPER] Detected language: {info.language} (prob={info.language_probability:.2f})")
    return text


def main():
    parser = argparse.ArgumentParser(description="Extract VoxCPM clone reference from a video")
    parser.add_argument("--video", required=True, help="Path to movie / video file")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="End time in seconds")
    parser.add_argument("--duration", type=float, default=8.0, help="Duration if --end not set (default 8s)")
    parser.add_argument("--name", type=str, default="khmer_speaker", help="Output base name")
    parser.add_argument("--transcribe", action="store_true", help="Auto-transcribe Khmer with Whisper")
    parser.add_argument("--transcript", type=str, default="", help="Manual transcript (Khmer text spoken in clip)")
    parser.add_argument("--no-denoise", action="store_true", help="Skip denoise filter")
    args = parser.parse_args()

    video = os.path.abspath(args.video)
    if not os.path.exists(video):
        print(f"ERROR: video not found: {video}")
        sys.exit(1)

    if args.end is not None:
        duration = max(0.5, args.end - args.start)
    else:
        duration = max(0.5, args.duration)

    # Ideal clone window: ~5–15 seconds of clean single-speaker speech
    if duration < 3:
        print("[WARN] Clip shorter than 3s — clone quality may be weak. Prefer 5–12s.")
    if duration > 20:
        print("[WARN] Clip longer than 20s — usually worse for cloning. Prefer 5–12s clean speech.")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "characters", "voice_refs")
    os.makedirs(out_dir, exist_ok=True)

    out_wav = os.path.join(out_dir, f"{args.name}_ref.wav")
    out_txt = os.path.join(out_dir, f"{args.name}_ref.txt")
    out_meta = os.path.join(out_dir, f"{args.name}_ref.json")

    print(f"[EXTRACT] {video}")
    print(f"          start={args.start:.2f}s  duration={duration:.2f}s")
    extract_segment(video, out_wav, args.start, duration, denoise=not args.no_denoise)
    print(f"[OK] WAV → {out_wav}")

    transcript = (args.transcript or "").strip()
    if args.transcribe and not transcript:
        print("[TRANSCRIBE] Running Whisper (Khmer)...")
        try:
            transcript = transcribe_khmer(out_wav)
        except Exception as e:
            print(f"[WARN] Auto-transcribe failed: {e}")
            transcript = ""

    if not transcript:
        transcript = ""
        print("[NOTE] No transcript yet. Open the .txt and paste exact Khmer words spoken in the clip.")
        print("       Accurate transcript greatly improves VoxCPM clone quality.")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(transcript)

    meta = {
        "source_video": video,
        "start": args.start,
        "duration": duration,
        "wav": out_wav,
        "transcript": transcript,
        "language": "km",
        "usage": {
            "tts_engine": "VoxCPM2 Local",
            "clone_voice_enabled": True,
            "clone_voice_wav": out_wav,
            "clone_voice_transcript": transcript,
            "target_language": "Khmer",
        },
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[OK] TXT → {out_txt}")
    print(f"[OK] META → {out_meta}")
    print()
    print("=== Load in CT AutoDubber v2.1 ===")
    print("1. TTS Engine → VoxCPM2 Local")
    print("2. Enable Voice Cloning (VoxCPM2 Only)")
    print(f"3. Select Ref Audio → {out_wav}")
    print(f"4. Transcript → paste from {out_txt}")
    print("5. Target Language → Khmer")
    print("6. Start dubbing")
    if not transcript:
        print()
        print("IMPORTANT: Fill the transcript with the exact spoken Khmer before dubbing.")


if __name__ == "__main__":
    main()
