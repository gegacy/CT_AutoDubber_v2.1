"""
Professional Voice-Over profile manager for VoxCPM cloning.

Stores clone-ready profiles under characters/voice_refs/:
  - profiles.json          catalog
  - <id>.wav               mono 16 kHz reference
  - <id>.txt               transcript
  - <id>.json              full profile metadata
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional


class VoiceProfileManager:
    """CRUD for professional VO clone profiles."""

    def __init__(self, base_dir: str = None):
        self.base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
        self.refs_dir = os.path.join(self.base_dir, "characters", "voice_refs")
        os.makedirs(self.refs_dir, exist_ok=True)
        self.catalog_path = os.path.join(self.refs_dir, "profiles.json")
        self._profiles: List[Dict[str, Any]] = []
        self.load()

    # ------------------------------------------------------------------
    def load(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.catalog_path):
            try:
                with open(self.catalog_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._profiles = data.get("profiles", []) if isinstance(data, dict) else data
            except Exception:
                self._profiles = []
        else:
            self._profiles = []
        # Drop entries whose wav is missing
        self._profiles = [p for p in self._profiles if os.path.exists(p.get("wav_path", ""))]
        return self._profiles

    def save_catalog(self):
        with open(self.catalog_path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "profiles": self._profiles}, f, indent=2, ensure_ascii=False)

    def list_profiles(self) -> List[Dict[str, Any]]:
        return list(self._profiles)

    def list_names(self) -> List[str]:
        return [p.get("name", p.get("id", "?")) for p in self._profiles]

    def get_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        for p in self._profiles:
            if p.get("name") == name or p.get("id") == name:
                return p
        return None

    def get_by_id(self, profile_id: str) -> Optional[Dict[str, Any]]:
        for p in self._profiles:
            if p.get("id") == profile_id:
                return p
        return None

    @staticmethod
    def _slug(name: str) -> str:
        s = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE).strip().lower()
        s = re.sub(r"[-\s]+", "_", s)
        return s[:40] or "vo_profile"

    def create_profile(
        self,
        name: str,
        source_path: str,
        transcript: str = "",
        language: str = "English",
        gender: str = "Unknown",
        description: str = "",
        start: float = 0.0,
        duration: float = 0.0,
        denoise: bool = True,
        quality: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Extract/normalize audio into a clone profile and register it.
        source_path may be wav/mp3/mp4/mkv etc.
        """
        from extract_voice_reference import extract_segment

        profile_id = f"{self._slug(name)}_{uuid.uuid4().hex[:6]}"
        wav_path = os.path.join(self.refs_dir, f"{profile_id}.wav")
        txt_path = os.path.join(self.refs_dir, f"{profile_id}.txt")
        meta_path = os.path.join(self.refs_dir, f"{profile_id}.json")

        # Determine duration if not provided
        if duration <= 0:
            duration = self._probe_duration(source_path)
            if duration <= 0:
                duration = 10.0
            # Cap long files to a good clone window from the start
            if duration > 15:
                duration = 12.0

        extract_segment(
            source_path,
            wav_path,
            start=max(0.0, float(start)),
            duration=max(0.5, float(duration)),
            denoise=denoise,
        )

        transcript = (transcript or "").strip()
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(transcript)

        profile = {
            "id": profile_id,
            "name": name.strip() or profile_id,
            "wav_path": wav_path,
            "txt_path": txt_path,
            "language": language,
            "gender": gender,
            "description": description,
            "transcript": transcript,
            "source_path": os.path.abspath(source_path),
            "start": float(start),
            "duration": float(duration),
            "created_at": time.time(),
            "quality": quality or {},
            "type": "pro_vo_clone",
            "engine": "VoxCPM2",
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2, ensure_ascii=False)

        # Replace same name if exists
        self._profiles = [p for p in self._profiles if p.get("name") != profile["name"]]
        self._profiles.insert(0, profile)
        self.save_catalog()
        return profile

    def update_transcript(self, profile_id: str, transcript: str) -> Optional[Dict[str, Any]]:
        p = self.get_by_id(profile_id)
        if not p:
            return None
        p["transcript"] = (transcript or "").strip()
        txt = p.get("txt_path") or os.path.join(self.refs_dir, f"{profile_id}.txt")
        with open(txt, "w", encoding="utf-8") as f:
            f.write(p["transcript"])
        p["txt_path"] = txt
        meta = os.path.join(self.refs_dir, f"{profile_id}.json")
        with open(meta, "w", encoding="utf-8") as f:
            json.dump(p, f, indent=2, ensure_ascii=False)
        self.save_catalog()
        return p

    def delete_profile(self, profile_id: str) -> bool:
        p = self.get_by_id(profile_id)
        if not p:
            return False
        for key in ("wav_path", "txt_path"):
            path = p.get(key)
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
        meta = os.path.join(self.refs_dir, f"{profile_id}.json")
        if os.path.exists(meta):
            try:
                os.remove(meta)
            except Exception:
                pass
        self._profiles = [x for x in self._profiles if x.get("id") != profile_id]
        self.save_catalog()
        return True

    def to_clone_config(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        """Map a profile into dubbing engine / app config fields."""
        return {
            "clone_voice_enabled": True,
            "clone_voice_wav": profile.get("wav_path", ""),
            "clone_voice_transcript": profile.get("transcript", ""),
            "voxcpm_voice_description": profile.get("description", ""),
            "active_voice_profile_id": profile.get("id", ""),
            "active_voice_profile_name": profile.get("name", ""),
            "tts_engine": "VoxCPM2 Local",
        }

    def _probe_duration(self, path: str) -> float:
        try:
            import process_manager
            from dubber_core import DEFAULT_FFPROBE

            ffprobe = DEFAULT_FFPROBE if os.path.exists(DEFAULT_FFPROBE) else "ffprobe"
            r = process_manager.run_ffprobe(
                [
                    ffprobe, "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    path,
                ]
            )
            return float((r.stdout or "0").strip() or 0)
        except Exception:
            try:
                import soundfile as sf
                return float(sf.info(path).duration)
            except Exception:
                return 0.0


def auto_transcribe(wav_path: str, language_hint: str = None) -> str:
    """Transcribe a reference wav with faster-whisper."""
    from faster_whisper import WhisperModel
    from language_registry import get_whisper_code

    lang = None
    if language_hint:
        code = get_whisper_code(language_hint)
        if code and code != language_hint:
            lang = code
        elif len(language_hint) == 2:
            lang = language_hint.lower()

    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, info = model.transcribe(wav_path, language=lang, beam_size=5)
    text = " ".join(s.text.strip() for s in segments if s.text).strip()
    return text
