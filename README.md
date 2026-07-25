<div align="center">

<img src="assets/logo.png?raw=1" alt="CT AutoDubber v2.1 logo" width="128" height="128" />

# CT AutoDubber v2.1

### AI-Powered Video Auto-Dubbing & Subtitle Studio

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey?style=for-the-badge&logo=windows)](https://www.microsoft.com/windows)
[![Gemini](https://img.shields.io/badge/Powered%20by-Gemini%20AI-orange?style=for-the-badge&logo=google)](https://aistudio.google.com/)
[![License](https://img.shields.io/badge/License-Source%20Available-green?style=for-the-badge)](#-license)
[![GitHub](https://img.shields.io/badge/GitHub-gegacy-181717?style=for-the-badge&logo=github)](https://github.com/gegacy)

**Transcribe → Translate → Dub → Mix → Subtitle — one desktop app.**

[Features](#-features) · [Download](#-download-windows) · [Quick Start](#-quick-start) · [Project Structure](#-project-structure) · [About](#-about)

</div>

---

## 📥 Download (Windows)

**Latest release:** [**v2.1.0**](https://github.com/gegacy/CT_AutoDubber_v2.1/releases/tag/v2.1.0)

| Asset | Size | Description |
|-------|------|-------------|
| [**CT_AutoDubber_v2.1.exe**](https://github.com/gegacy/CT_AutoDubber_v2.1/releases/download/v2.1.0/CT_AutoDubber_v2.1.exe) | ~78 MB | Main launcher |
| [ffmpeg.exe](https://github.com/gegacy/CT_AutoDubber_v2.1/releases/download/v2.1.0/ffmpeg.exe) | ~97 MB | Required for media processing |
| [ffprobe.exe](https://github.com/gegacy/CT_AutoDubber_v2.1/releases/download/v2.1.0/ffprobe.exe) | ~97 MB | Required for media probing |
| [icon.ico](https://github.com/gegacy/CT_AutoDubber_v2.1/releases/download/v2.1.0/icon.ico) | — | App icon |

> **Note:** The complete GPU runtime (`_internal` with PyTorch/CUDA + Whisper models) is ~**8.7 GB**, which exceeds GitHub’s **2 GB** release file limit.  
> For full offline GPU builds, keep your local `_internal` next to the launcher, **or** run from source with `pip install -r requirements.txt`.

---

## 📖 About

**CT AutoDubber v2.1** is an open desktop studio for **AI video localization**.  
It turns a source video into a **fully dubbed, subtitled** deliverable with minimal manual editing.

Built for creators, localization teams, and power users who need:

- High-quality **speech transcription** (Whisper / faster-whisper)
- Natural **AI translation** (Google Gemini)
- Neural **TTS** (Edge-TTS, ElevenLabs, or local voice clone)
- **Background stem mix** with ducking so dialogue stays clear
- A full **Subtitle Studio** for style, karaoke, blur bars, and quality checks

> Maintained by **[gegacy](https://github.com/gegacy)** — evolved from the AZT / CT AutoDubber line into a polished v2.1 open-source release.

---

## ✨ Features

### 🎙️ Dubbing pipeline

| Feature | Details |
|--------|---------|
| **Speech transcription** | `faster-whisper` (Whisper Large-class models) |
| **AI translation** | Google Gemini API (Flash / Pro family) |
| **Text-to-speech** | Edge-TTS (free neural), ElevenLabs, cloned voice |
| **Voice cloning** | Reference `.wav` + local / VoxCPM-style engines |
| **Background audio** | Stem separation + dynamic sidechain ducking |
| **GPU encoding** | Auto-detect NVIDIA NVENC / AMD AMF / CPU fallback |
| **Queue** | Multi-file batch with live progress |
| **Watermark** | Optional image overlay |
| **Output modes** | Auto sub-folder, source folder, or custom path |

### 🎨 Subtitle Studio

| Feature | Details |
|--------|---------|
| **Live preview** | Real-time style canvas |
| **Animations** | Static, karaoke, fade-in, slide-in |
| **Backgrounds** | None, solid box, blur box, full-width bar |
| **Typography** | Font, size, fill, outline, shadow (incl. Khmer fonts) |
| **Safe area** | Guide overlay for 16:9 delivery |
| **Quality checks** | CPS, overlaps, long lines, missing text |
| **Export** | SRT, VTT, ASS + optional burn-in |

### 🧩 Extra modules (v2.1)

| Module | Purpose |
|--------|---------|
| `privacy_studio.py` | Face / plate / sensitive-region blur workflows |
| `video_splitter.py` | Timeline split helpers |
| `video_analyzer.py` | Scene / content analysis hooks |
| `multi_cast.py` | Multi-character cast & voice assignment |
| `character_manager.py` | Character / voice profile management |
| `language_registry.py` | 70+ Edge-TTS locales & drama style hints |

---

## 🛠️ Requirements

### System

- **OS:** Windows 10/11 (64-bit recommended)
- **Python:** 3.10+
- **FFmpeg:** `ffmpeg` + `ffprobe` on `PATH` or next to the app
- **GPU (optional):** NVIDIA CUDA for faster Whisper / encoding

### Python packages

```bash
pip install -r requirements.txt
```

See `requirements.txt` for optional voice-clone and vision extras.

### FFmpeg

Download from [ffmpeg.org](https://ffmpeg.org/download.html) and either:

1. Add `ffmpeg.exe` / `ffprobe.exe` to your system `PATH`, or  
2. Place them next to the app / update paths in `dubber_core.py`.

---

## ⚡ Quick start

### 1. Clone

```bash
git clone https://github.com/gegacy/CT_AutoDubber_v2.1.git
cd CT_AutoDubber_v2.1
```

### 2. Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Gemini API key

Create a free key at [Google AI Studio](https://aistudio.google.com/).

### 4. Run

```bash
python main.py
```

### 5. Dub a video

1. Paste your Gemini API key  
2. Pick **target language** and **TTS voice**  
3. Add / drop video file(s)  
4. Click **Start Dubbing**  
5. Find output as `*_dubbed.mp4` (+ optional SRT/ASS)

---

## 🏗️ Project structure

```text
CT_AutoDubber_v2.1/
├── assets/
│   ├── logo.png              # README / branding logo
│   └── logo.ico              # Windows icon
├── fonts/                    # Bundled Khmer / Noto fonts
├── main.py                   # CustomTkinter UI + Subtitle Studio
├── dubber_core.py            # Transcribe → translate → TTS → mix → encode
├── language_registry.py      # Languages, Edge voices, style hints
├── process_manager.py        # Silent subprocess helpers (Windows)
├── project_manager.py        # Project save / load
├── font_manager.py           # Font resolution (incl. Khmer)
├── character_manager.py      # Characters & casting
├── multi_cast.py             # Multi-speaker cast assignment
├── voice_profile_manager.py  # Voice profile I/O
├── voxcpm_engine.py          # Local voice engine hooks
├── extract_voice_reference.py
├── train_voxcpm.py           # Dataset / train utilities
├── privacy_studio.py         # Privacy blur studio
├── video_analyzer.py
├── video_splitter.py
├── download_fonts.py
├── migrate_genai.py          # Gemini client migration helper
├── sitecustomize.py
├── haarcascade_frontalface_default.xml
├── CT_AutoDubber_v2.1_OpenSource.spec  # PyInstaller recipe
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔧 Configuration

Settings save automatically to a local JSON config (e.g. `azt_dubbing_config.json` / `ct_dubbing_config.json`).  
**These files are gitignored** so API keys never leave your machine.

| Setting | Example | Meaning |
|---------|---------|---------|
| `model` | Gemini Flash Lite | Translation model |
| `target_language` | Spanish / Khmer / … | Dub language |
| `tts_engine` | Edge-TTS | TTS provider |
| `encoder` | Auto GPU Detect | Video encoder |
| `bg_audio_mode` | Dynamic Sidechain Ducking | BGM mix |
| `burn_subtitles` | false | Burn ASS/SRT into MP4 |

---

## 🎛️ TTS engines

| Engine | Quality | Cost | Notes |
|--------|---------|------|-------|
| **Edge-TTS** | ★★★★ | Free | Microsoft neural voices |
| **ElevenLabs** | ★★★★★ | Paid | Needs API key |
| **Voice clone** | ★★★★★ | Free (local) | Reference WAV + GPU recommended |

---

## 📦 Build standalone (Windows)

```bash
pip install pyinstaller
pyinstaller CT_AutoDubber_v2.1_OpenSource.spec
```

Or:

```bash
pyinstaller --noconfirm --windowed --icon=icon.ico --name "CT_AutoDubber_v2.1" main.py
```

Bundle `ffmpeg.exe` / `ffprobe.exe` and fonts with your release as needed.

---

## 🤝 Contributing

1. Fork the repo  
2. Create a branch: `git checkout -b feature/your-idea`  
3. Commit: `git commit -m "Describe your change"`  
4. Push and open a Pull Request  

Please open an issue first for large features.

---

## 📜 License

Source is published for learning, collaboration, and personal use under the repository terms set by the author.  
Third-party libraries keep their own licenses (Whisper, Gemini API ToS, Edge-TTS, FFmpeg, etc.).

---

## 🙏 Acknowledgements

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)  
- [Google Gemini](https://aistudio.google.com/)  
- [edge-tts](https://github.com/rany2/edge-tts)  
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter)  
- [FFmpeg](https://ffmpeg.org/)  
- [Coqui / XTTS](https://github.com/coqui-ai/TTS) (optional voice clone)

---

## 👤 About the author

**gegacy** — builder of **CT AutoDubber v2.1**: desktop AI dubbing, subtitle craft, and localization pipelines for real production workflows.

- GitHub: [github.com/gegacy](https://github.com/gegacy)  
- Releases: [CT_AutoDubber_v2.1 v2.1.0](https://github.com/gegacy/CT_AutoDubber_v2.1/releases/tag/v2.1.0)

---

<div align="center">

<img src="assets/logo.png?raw=1" alt="CT AutoDubber v2.1" width="64" />

**CT AutoDubber v2.1** · Made with ❤️ by [gegacy](https://github.com/gegacy)

⭐ If this project helps you, please star the repository!

</div>
