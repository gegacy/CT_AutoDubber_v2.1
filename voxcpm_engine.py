"""
Official OpenBMB VoxCPM2 integration for AZT Auto Dubber.

API reference: https://github.com/OpenBMB/VoxCPM

Clone modes (VoxCPM2):
  1) Controllable cloning  — reference_wav_path only
  2) Ultimate cloning      — prompt_wav_path + prompt_text + reference_wav_path
  3) Voice design          — text = "(style description)spoken text"
  4) Plain TTS             — text only

Output is resampled to 16 kHz mono for the dubbing mix pipeline.
Native model rate is 48 kHz.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Optional, Tuple

import numpy as np

_MODEL = None
_MODEL_LOCK = threading.Lock()
_MODEL_KEY = None  # (lora_path or None,)


def _log(msg: str, log_callback=None):
    if log_callback:
        log_callback(msg)
    else:
        print(msg)


def get_model(
    lora_weights_path: str = "",
    load_denoiser: bool = False,
    log_callback=None,
):
    """Load or reuse a process-wide VoxCPM2 model."""
    global _MODEL, _MODEL_KEY
    lora = lora_weights_path if lora_weights_path and os.path.exists(lora_weights_path) else ""
    # VoxCPM's automatic CUDA selection can terminate the whole Windows process
    # when a system cuDNN DLL is incompatible with Torch. CPU is slower but keeps
    # source-voice cloning reliable. Advanced users can explicitly opt into CUDA
    # with AZT_VOXCPM_DEVICE=cuda after validating their CUDA/cuDNN installation.
    device = os.environ.get("AZT_VOXCPM_DEVICE", "").strip() or (
        "cpu" if os.name == "nt" else "auto"
    )
    key = (lora or None, device)

    with _MODEL_LOCK:
        if _MODEL is not None and _MODEL_KEY == key:
            return _MODEL

        from voxcpm import VoxCPM

        _log(f"[VOXCPM] Loading openbmb/VoxCPM2 on {device} (official API)...", log_callback)
        if lora:
            try:
                from voxcpm.model.voxcpm import LoRAConfig
                lora_cfg = LoRAConfig(
                    enable_lm=True, enable_dit=True, enable_proj=False, r=16, alpha=32
                )
                _MODEL = VoxCPM.from_pretrained(
                    "openbmb/VoxCPM2",
                    load_denoiser=load_denoiser,
                    device=device,
                    lora_config=lora_cfg,
                    lora_weights_path=lora,
                )
                _log(f"[VOXCPM] LoRA loaded: {os.path.basename(lora)}", log_callback)
            except Exception as e:
                _log(f"[VOXCPM] LoRA load failed ({e}); loading base model.", log_callback)
                _MODEL = VoxCPM.from_pretrained(
                    "openbmb/VoxCPM2", load_denoiser=load_denoiser, device=device
                )
        else:
            _MODEL = VoxCPM.from_pretrained(
                "openbmb/VoxCPM2", load_denoiser=load_denoiser, device=device
            )

        _MODEL_KEY = key
        sr = getattr(getattr(_MODEL, "tts_model", None), "sample_rate", 48000)
        _log(f"[VOXCPM] Ready. Native sample rate: {sr} Hz", log_callback)
        return _MODEL


def prepare_reference_wav(
    src_path: str,
    out_path: str = None,
    ffmpeg_path: str = "ffmpeg",
    log_callback=None,
) -> str:
    """
    Ensure reference audio is a clean mono 16 kHz WAV (official accepts 16 kHz refs).
    Returns absolute path to prepared file.
    """
    import soundfile as sf

    src_path = os.path.abspath(src_path)
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Reference audio not found: {src_path}")

    try:
        info = sf.info(src_path)
        if (
            info.samplerate == 16000
            and info.channels == 1
            and src_path.lower().endswith(".wav")
            and info.duration >= 1.0
        ):
            return src_path
    except Exception:
        pass

    if out_path is None:
        base = os.path.splitext(src_path)[0]
        out_path = base + "_voxcpm_ref16k.wav"
    out_path = os.path.abspath(out_path)

    try:
        import process_manager
        cmd = [
            ffmpeg_path, "-y",
            "-i", src_path,
            "-ac", "1", "-ar", "16000",
            "-af", "highpass=f=60,lowpass=f=8000,loudnorm=I=-16:TP=-1.5:LRA=11",
            out_path,
        ]
        r = process_manager.run_ffmpeg(cmd, log_callback=log_callback)
        if r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
            return out_path
    except Exception as e:
        _log(f"[VOXCPM] ffmpeg prepare ref failed: {e}", log_callback)

    # Fallback: soundfile resample
    data, sr = sf.read(src_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        # linear resample
        n = int(len(data) * 16000 / sr)
        x_old = np.linspace(0, 1, len(data), endpoint=False)
        x_new = np.linspace(0, 1, n, endpoint=False)
        data = np.interp(x_new, x_old, data.astype(np.float64)).astype(np.float32)
    sf.write(out_path, data, 16000)
    return out_path


def resample_to_16k(wav: np.ndarray, src_sr: int) -> np.ndarray:
    """Resample float waveform to 16 kHz mono for the dub mix pipeline."""
    if wav is None:
        raise ValueError("empty waveform")
    wav = np.asarray(wav)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    wav = wav.astype(np.float32)
    if src_sr == 16000:
        return wav
    n = max(1, int(round(len(wav) * 16000 / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def style_prefix_for_emotion(emotion: str, speaking_style: str = "") -> str:
    """Build optional VoxCPM2 voice-design / controllable style prefix."""
    parts = []
    if speaking_style and speaking_style.strip():
        parts.append(speaking_style.strip())
    emo = (emotion or "").strip()
    if emo and emo.lower() not in ("neutral", "", "none"):
        mapping = {
            "happy": "cheerful happy tone",
            "excited": "excited energetic tone",
            "sad": "sad soft tone",
            "angry": "angry intense tone",
            "fearful": "fearful nervous tone",
            "calm": "calm steady tone",
            "warm": "warm gentle tone",
            "gentle": "gentle soft tone",
            "deep calm": "deep calm low tone",
            "lower slower": "slow deep tone",
            "sarcastic": "sarcastic dry tone",
        }
        parts.append(mapping.get(emo.lower(), f"{emo} tone"))
    # Always reinforce clean dubbing delivery when we have any style signal
    if parts:
        parts.append("natural dubbing pace")
        parts.append("clean voice only no sound effects")
    if not parts:
        return ""
    return "(" + ", ".join(parts) + ")"


def synthesize_clone(
    text: str,
    output_path: str,
    reference_wav: str = "",
    prompt_text: str = "",
    lora_weights_path: str = "",
    cfg_value: float = 2.0,
    inference_timesteps: int = 10,
    emotion: str = "",
    speaking_style: str = "",
    voice_description: str = "",
    mode: str = "auto",  # auto | controllable | ultimate | design | plain
    ffmpeg_path: str = "ffmpeg",
    log_callback=None,
) -> str:
    """
    Synthesize one line with official VoxCPM2 clone API and write 16 kHz WAV.

    Returns output_path on success.
    """
    import soundfile as sf

    text = (text or "").strip()
    if not text:
        raise ValueError("VoxCPM text is empty")

    # Style / emotion prefix (controllable + design)
    prefix = ""
    if voice_description and voice_description.strip():
        prefix = f"({voice_description.strip()})"
    else:
        prefix = style_prefix_for_emotion(emotion, speaking_style)
    gen_text = f"{prefix}{text}" if prefix else text
    # Official voice-design uses "(desc)text" with no space required; keep compact
    gen_text = re.sub(r"\s+", " ", gen_text.replace("\n", " ")).strip()

    model = get_model(lora_weights_path=lora_weights_path, log_callback=log_callback)
    native_sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000) or 48000)

    ref_abs = ""
    if reference_wav and os.path.exists(reference_wav):
        ref_abs = prepare_reference_wav(
            reference_wav, ffmpeg_path=ffmpeg_path, log_callback=log_callback
        )

    prompt_text = (prompt_text or "").strip()
    cfg_value = float(cfg_value or 2.0)
    inference_timesteps = int(inference_timesteps or 10)

    # Resolve mode
    use_mode = mode
    if use_mode == "auto":
        if ref_abs and prompt_text:
            use_mode = "ultimate"
        elif ref_abs:
            use_mode = "controllable"
        elif prefix:
            use_mode = "design"
        else:
            use_mode = "plain"

    wav = None
    last_err = None

    def _gen(**kwargs):
        # Never pass unsupported kwargs (e.g. seed) — installed API rejects them
        return model.generate(
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            **kwargs,
        )

    # Try modes with fallbacks
    attempts = []
    if use_mode == "ultimate":
        attempts = ["ultimate", "controllable", "plain"]
    elif use_mode == "controllable":
        attempts = ["controllable", "plain"]
    elif use_mode == "design":
        attempts = ["design", "plain"]
    else:
        attempts = ["plain"]

    for attempt in attempts:
        try:
            if attempt == "ultimate":
                if not ref_abs or not prompt_text:
                    continue
                _log(
                    f"[VOXCPM] Ultimate clone (prompt+ref) ← {os.path.basename(ref_abs)}",
                    log_callback,
                )
                wav = _gen(
                    text=gen_text,
                    prompt_wav_path=ref_abs,
                    prompt_text=prompt_text,
                    reference_wav_path=ref_abs,
                )
            elif attempt == "controllable":
                if not ref_abs:
                    continue
                _log(
                    f"[VOXCPM] Controllable clone (ref only) ← {os.path.basename(ref_abs)}",
                    log_callback,
                )
                # Controllable: reference only; style already in gen_text prefix
                wav = _gen(
                    text=gen_text,
                    reference_wav_path=ref_abs,
                )
            elif attempt == "design":
                _log("[VOXCPM] Voice design (description only)", log_callback)
                wav = _gen(text=gen_text)
            else:
                _log("[VOXCPM] Plain TTS (no clone)", log_callback)
                # Plain TTS without style paren if design failed
                plain = text if attempt == "plain" and use_mode != "plain" else gen_text
                wav = _gen(text=plain)
            if wav is not None and len(wav) > 0:
                break
        except Exception as e:
            last_err = e
            _log(f"[VOXCPM] {attempt} failed: {e}", log_callback)
            wav = None

    if wav is None or len(wav) == 0:
        raise RuntimeError(f"VoxCPM synthesis failed: {last_err}")

    # Resample to 16 kHz for dubbing engine mix
    wav16 = resample_to_16k(np.asarray(wav), native_sr)
    # Peak normalize lightly
    peak = float(np.max(np.abs(wav16))) if len(wav16) else 0.0
    if peak > 1e-6:
        wav16 = (wav16 / peak * 0.95).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    sf.write(output_path, wav16, 16000)
    _log(
        f"[VOXCPM] Wrote {os.path.basename(output_path)} "
        f"({len(wav16)/16000:.2f}s @16k from {native_sr}Hz)",
        log_callback,
    )
    return output_path


def test_clone(reference_wav: str, out_dir: str = "temp", log_callback=None) -> dict:
    """Quick self-test used by diagnostics."""
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    abs_ref = os.path.abspath(reference_wav)
    out1 = os.path.join(out_dir, "voxcpm_test_controllable.wav")
    out2 = os.path.join(out_dir, "voxcpm_test_ultimate.wav")
    try:
        synthesize_clone(
            text="Hello, this is a controllable voice clone test.",
            output_path=out1,
            reference_wav=abs_ref,
            mode="controllable",
            log_callback=log_callback,
        )
        results["controllable"] = out1
    except Exception as e:
        results["controllable_error"] = str(e)
    try:
        synthesize_clone(
            text="Hello, this is an ultimate voice clone test.",
            output_path=out2,
            reference_wav=abs_ref,
            prompt_text="reference speech sample",
            mode="ultimate",
            log_callback=log_callback,
        )
        results["ultimate"] = out2
    except Exception as e:
        results["ultimate_error"] = str(e)
    return results
