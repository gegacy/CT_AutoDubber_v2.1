import os
import sys
import json
import time
import threading
import asyncio
import subprocess
import process_manager
import customtkinter as ctk
from customtkinter import filedialog
from tkinter import messagebox
from dubber_core import DubbingEngine, DEFAULT_FFMPEG, DEFAULT_FFPROBE, resolve_gemini_model_id
from language_registry import (
    LANGUAGE_REGISTRY,
    get_all_display_names,
    get_tts_voices,
    resolve_display_name,
)
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.generativeai")
from google import genai
from license_manager import activate_license, validate_installed_license

# Helper functions for UI styling
def truncate_path(path: str, max_len=45) -> str:
    if len(path) <= max_len:
        return path
    drive_part = path[:22]
    end_part = path[-20:]
    return f"{drive_part}...{end_part}"

def make_text_progress_bar(pct: float, frame: int = 0, status: str = "Queued") -> str:
    total_blocks = 10
    filled_blocks = int(pct * total_blocks)
    
    if status != "Processing":
        empty_blocks = total_blocks - filled_blocks
        return f"[{'█' * filled_blocks}{'░' * empty_blocks}] {int(pct * 100)}%"
        
    empty_len = total_blocks - filled_blocks
    if empty_len > 0:
        empty_chars = []
        for i in range(empty_len):
            pulse_center = (frame % (empty_len + 3)) - 1
            dist = abs(i - pulse_center)
            if dist == 0:
                char = "▓"
            elif dist == 1:
                char = "▒"
            else:
                char = "░"
            empty_chars.append(char)
        empty_str = "".join(empty_chars)
    else:
        empty_str = ""
        
    return f"[{'█' * filled_blocks}{empty_str}] {int(pct * 100)}%"

CONFIG_FILE = "azt_dubbing_config.json"

DEFAULT_CONFIG = {
    "saved_keys": [],
    "gemini_pool": [],
    "last_used_key": "",
    "auth_mode": "Gemini API (Card)",
    "model": "Gemini 3.5 Flash Lite",
    "translation_mode": "Concise Translation (-20%)",
    "encoder": "Auto GPU Detect (Recommended)",
    "output_mode": "Auto Sub-Folder",
    "threads": "1",
    "voice": "Auto Detected Gender",
    "target_language": "Spanish",
    "mix_drums": True,
    "mix_bass": False,
    "mix_other": False,
    "generate_srt": True,
    "burn_subtitles": False,
    "tts_rate": "0% (Normal)",
    "tts_pitch": "0Hz (Normal)",
    "tts_volume": "0% (Normal)",
    "voice_priority": "Auto (Recommended)",
    "bg_audio_mode": "Dynamic Sidechain Ducking",
    "bg_audio_volume": "20%",
    "demucs_model": "htdemucs_ft",
    "tts_engine": "Edge-TTS (Cloud Neural)",
    "source_voice_match_enabled": True,
    "clone_voice_enabled": False,
    "clone_voice_wav": "",
    "clone_voice_transcript": "",
    "use_lora_voice": False,
    "lora_weights_path": "",
    "elevenlabs_api_key": "",
    "elevenlabs_voice_id": "",
    "voxcpm2_optional": True,
    "voxcpm_voice_description": "",
    "voxcpm_cfg_value": 2.0,
    "voxcpm_inference_timesteps": 10,
    "watermark_enabled": False,
    "watermark_path": "",
    "watermark_position": "Top Right",
    "watermark_scale": 15,
    "watermark_opacity": 35,
    "generate_vtt": False,
    "subtitle_only": False,
    "video_only": True,
    "sub_font_family": "Arial",
    "sub_font_size": 20,
    "sub_text_color": "White",
    "sub_outline_color": "Black",
    "sub_outline_width": 2,
    "sub_shadow": 1,
    "sub_bg_box": False,
    "sub_opacity": 1.0,
    "sub_position": "Bottom",
    "sub_alignment": "Center",
    "generate_ass": False,
    "sub_bg_mode": "None",
    "sub_bg_blur_strength": 15,
    "sub_bg_opacity": 50,
    "sub_bg_radius": 10,
    "sub_bg_padding": 10,
    "sub_bg_width": "Auto",
    "sub_anim_mode": "Static",
    "sub_anim_highlight_color": "Yellow",
    "sub_anim_word_scale": 100,
    "sub_anim_speed": 1.0,
    "sub_anim_fade_duration": 300,
    "sub_anim_max_words": 10,
    "sub_anim_wrap": True,
    "text_overlay_enabled": False,
    "text_overlay_text": "",
    "text_overlay_position": "Bottom Right",
    "text_overlay_color": "White",
    "text_overlay_size": 18,
    "overlays": [],
    "overlay_template": "YouTube",
    "character_overlay_mode": False,
    "character_overlay_duration": 3.0,
    "privacy_blur_enabled": False,
    "privacy_blur_regions": [],
    "active_voice_profile_id": "",
    "active_voice_profile_name": "",
    "translation_style": "Modern",
    "relationship_glossary": {},
    "custom_output_folder_path": ""
}


# Built from the central registry so every Edge-TTS language appears in the UI
LANGUAGES_AND_VOICES = {
    lang: {
        "Male": get_tts_voices(lang, "Male") or LANGUAGE_REGISTRY[lang]["edge_tts_male"],
        "Female": get_tts_voices(lang, "Female") or LANGUAGE_REGISTRY[lang]["edge_tts_female"],
    }
    for lang in get_all_display_names()
    if lang in LANGUAGE_REGISTRY
}


def resolve_lang_tts_voice(target_lang: str, gender: str) -> str:
    """Resolve target language → Edge neural voice for any registered language."""
    lang = resolve_display_name(target_lang) or (target_lang or "").strip()
    g = "Female" if str(gender).lower().startswith("f") else "Male"
    voices = LANGUAGES_AND_VOICES.get(lang, {})
    voice = voices.get(g) or get_tts_voices(lang, g)
    if voice:
        return voice
    return "en-US-AriaNeural" if g == "Female" else "en-US-GuyNeural"

# Theme Colors
GOLD = "#FFC107"
RED = "#D32F2F"
GREEN = "#388E3C"
DARK_BG = "#0D0D0D"
CARD_BG = "#141414"
BORDER_GRAY = "#2E2E2E"
TEXT_GRAY = "#8E8E8E"

PREVIEW_PHRASES = {
    "Spanish": "Hola, esta es mi voz.",
    "Vietnamese": "Xin chào, đây là giọng của tôi.",
    "English": "Hello, this is my voice.",
    "French": "Bonjour, c'est ma voix.",
    "Japanese": "こんにちは、これは私の声です。",
    "Chinese": "你好，这是我的声音。",
    "German": "Hallo, das ist meine Stimme.",
    "Korean": "안녕하세요, 제 목소리입니다.",
    "Russian": "Здравствуйте, это мой голос.",
    "Italian": "Ciao, questa è la mia voce.",
    "Khmer": "សួស្តី នេះគឺជាសំឡេងរបស់ខ្ញុំ។"
}

def analyze_voice_quality(wav_path):
    try:
        import soundfile as sf
        import numpy as np
        
        info = sf.info(wav_path)
        duration = info.duration
        
        data, samplerate = sf.read(wav_path)
        if len(data.shape) > 1:
            data = data[:, 0]
            
        if duration < 5:
            dur_score = (duration / 5.0) * 80
        elif duration > 30:
            dur_score = max(0.0, 100 - (duration - 30) * 2)
        else:
            dur_score = 100
            
        rms = np.sqrt(np.mean(data**2))
        if rms < 0.02:
            rms_score = 30
        elif rms > 0.4:
            rms_score = 50
        else:
            rms_score = 100
            
        clipping_samples = np.sum(np.abs(data) > 0.98)
        clipping_ratio = clipping_samples / len(data)
        if clipping_ratio > 0.05:
            clip_score = max(0, 100 - int(clipping_ratio * 500))
        else:
            clip_score = 100
            
        frame_size = int(samplerate * 0.1)
        if len(data) > frame_size:
            num_frames = len(data) // frame_size
            frame_rms = [np.sqrt(np.mean(data[i*frame_size:(i+1)*frame_size]**2)) for i in range(num_frames)]
            frame_rms.sort()
            noise_floor = np.mean(frame_rms[:max(1, num_frames // 10)])
            signal_rms = np.mean(frame_rms[max(0, num_frames - (num_frames // 10)):])
            if noise_floor > 0:
                snr = 20 * np.log10(signal_rms / max(1e-5, noise_floor))
            else:
                snr = 30.0
        else:
            snr = 20.0
            
        if snr >= 25:
            snr_score = 100
        elif snr <= 10:
            snr_score = 40
        else:
            snr_score = 40 + (snr - 10) * 4.0
            
        score = int(0.25 * dur_score + 0.25 * rms_score + 0.25 * clip_score + 0.25 * snr_score)
        score = max(0, min(100, score))
        
        if score >= 85:
            rating = "Excellent"
        elif score >= 70:
            rating = "Good"
        elif score >= 50:
            rating = "Fair (Training Recommended)"
        else:
            rating = "Poor (Re-record suggested)"
            
        return score, rating, f"Duration: {duration:.1f}s, SNR: {snr:.1f}dB, RMS: {rms:.3f}"
    except Exception as e:
        return 0, f"Analysis Error: {e}", ""

class ManageKeysWindow(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("MANAGE API KEYS")
        self.geometry("550x450")
        self.configure(fg_color=DARK_BG)
        
        # Make modal
        self.transient(parent)
        self.grab_set()
        
        # Local state copy
        self.saved_keys = list(parent.config.get("saved_keys", []))
        self.gemini_pool = list(parent.config.get("gemini_pool", []))
        self.statuses = {} # key -> status string
        
        # Build UI
        self.create_widgets()
        
    def create_widgets(self):
        # Header
        lbl_title = ctk.CTkLabel(self, text="🔑 GEMINI API KEYS MANAGER", font=ctk.CTkFont(size=14, weight="bold"), text_color=GOLD)
        lbl_title.pack(pady=(15, 10))
        
        # Add Key Section
        add_frame = ctk.CTkFrame(self, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        add_frame.pack(fill="x", padx=20, pady=5)
        
        self.entry_new_key = ctk.CTkEntry(add_frame, placeholder_text="Paste your Gemini API Key here...", height=28, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.entry_new_key.pack(side="left", fill="x", expand=True, padx=10, pady=10)
        
        btn_add = ctk.CTkButton(add_frame, text="Add Key", width=80, height=28, fg_color=GOLD, text_color="black", font=ctk.CTkFont(weight="bold"), command=self.add_key)
        btn_add.pack(side="right", padx=10, pady=10)
        
        # Keys List Section
        list_hdr = ctk.CTkFrame(self, fg_color="transparent")
        list_hdr.pack(fill="x", padx=20, pady=(10, 2))
        ctk.CTkLabel(list_hdr, text="ACTIVE", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD, width=50).pack(side="left")
        ctk.CTkLabel(list_hdr, text="API KEY MASK", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD, width=180, anchor="w").pack(side="left", padx=5)
        ctk.CTkLabel(list_hdr, text="STATUS", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD, width=120, anchor="w").pack(side="left")
        ctk.CTkLabel(list_hdr, text="ACTIONS", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD).pack(side="right", padx=10)
        
        self.scroll_frame = ctk.CTkScrollableFrame(self, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1, height=200)
        self.scroll_frame.pack(fill="both", expand=True, padx=20, pady=5)
        
        # Bottom Actions Frame
        bot_frame = ctk.CTkFrame(self, fg_color="transparent")
        bot_frame.pack(fill="x", padx=20, pady=(10, 15))
        
        btn_test_all = ctk.CTkButton(bot_frame, text="Test All Keys", width=120, height=32, fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, command=self.test_all_keys)
        btn_test_all.pack(side="left")
        
        btn_cancel = ctk.CTkButton(bot_frame, text="Cancel", width=90, height=32, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, text_color="white", command=self.destroy)
        btn_cancel.pack(side="right", padx=(10, 0))
        
        btn_save = ctk.CTkButton(bot_frame, text="Apply Changes", width=120, height=32, fg_color=GREEN, text_color="white", font=ctk.CTkFont(weight="bold"), command=self.save_and_close)
        btn_save.pack(side="right")
        
        self.render_keys()
        
    def render_keys(self):
        try:
            if not self.winfo_exists() or not self.scroll_frame.winfo_exists():
                return
        except Exception:
            return
            
        for widget in self.scroll_frame.winfo_children():
            widget.destroy()
            
        for idx, key in enumerate(self.saved_keys):
            row = ctk.CTkFrame(self.scroll_frame, fg_color="transparent")
            row.pack(fill="x", pady=4)
            
            # 1. Checkbox for Active/Use
            is_active = key in self.gemini_pool
            var_active = ctk.BooleanVar(value=is_active)
            
            cb_active = ctk.CTkCheckBox(row, text="", width=18, height=18, border_color=GOLD, fg_color=GOLD, variable=var_active, command=lambda k=key, v=var_active: self.toggle_key_active(k, v))
            cb_active.pack(side="left", padx=(10, 20))
            
            # 2. Masked Key
            masked = key[:8] + "..." + key[-8:] if len(key) > 16 else key
            lbl_key = ctk.CTkLabel(row, text=masked, font=ctk.CTkFont(family="Consolas", size=11), text_color="white", anchor="w", width=180)
            lbl_key.pack(side="left", padx=5)
            
            # 3. Status Label
            status = self.statuses.get(key, "Unknown")
            status_color = TEXT_GRAY
            if status == "Active":
                status_color = GREEN
            elif status == "Invalid":
                status_color = RED
            elif status == "Checking...":
                status_color = GOLD
                
            lbl_status = ctk.CTkLabel(row, text=status, font=ctk.CTkFont(size=11, weight="bold"), text_color=status_color, anchor="w", width=120)
            lbl_status.pack(side="left")
            
            # 4. Actions: Test & Delete
            btn_row = ctk.CTkFrame(row, fg_color="transparent")
            btn_row.pack(side="right")
            
            btn_test = ctk.CTkButton(btn_row, text="Test", width=45, height=22, font=ctk.CTkFont(size=10), fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, command=lambda k=key: self.test_single_key(k))
            btn_test.pack(side="left", padx=2)
            
            btn_del = ctk.CTkButton(btn_row, text="Delete", width=55, height=22, font=ctk.CTkFont(size=10), fg_color="transparent", border_color=RED, border_width=1, text_color=RED, command=lambda k=key: self.delete_key(k))
            btn_del.pack(side="left", padx=2)
            
    def toggle_key_active(self, key, var):
        if var.get():
            if key not in self.gemini_pool:
                self.gemini_pool.append(key)
        else:
            if key in self.gemini_pool:
                self.gemini_pool.remove(key)
                
    def add_key(self):
        new_key = self.entry_new_key.get().strip()
        if not new_key:
            return
        if new_key in self.saved_keys:
            self.entry_new_key.delete(0, "end")
            return
            
        self.saved_keys.append(new_key)
        self.gemini_pool.append(new_key) # Default new keys to active
        self.entry_new_key.delete(0, "end")
        self.render_keys()
        
    def delete_key(self, key):
        if key in self.saved_keys:
            self.saved_keys.remove(key)
        if key in self.gemini_pool:
            self.gemini_pool.remove(key)
        if key in self.statuses:
            del self.statuses[key]
        self.render_keys()
        
    def test_single_key(self, key):
        self.statuses[key] = "Checking..."
        self.render_keys()
        
        # Test in a separate thread to avoid UI lag
        import threading
        thread = threading.Thread(target=self.test_key_worker, args=(key,))
        thread.daemon = True
        thread.start()
        
    def test_key_worker(self, key):
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning, module="google.generativeai")
        from google import genai
        try:
            client = genai.Client(api_key=key)
            next(client.models.list())
            status = "Active"
        except Exception:
            status = "Invalid"
            
        self.statuses[key] = status
        self.after(0, self.render_keys)
        
    def test_all_keys(self):
        for key in self.saved_keys:
            self.statuses[key] = "Checking..."
        self.render_keys()
        
        import threading
        for key in self.saved_keys:
            thread = threading.Thread(target=self.test_key_worker, args=(key,))
            thread.daemon = True
            thread.start()
            
    def save_and_close(self):
        self.parent.config["saved_keys"] = self.saved_keys
        self.parent.config["gemini_pool"] = self.gemini_pool
        
        # Update text box on main screen
        self.parent.api_keys_text.delete("1.0", "end")
        self.parent.api_keys_text.insert("1.0", "\n".join(self.gemini_pool))
        
        # Update status labels on main GUI
        self.parent.update_api_status(len(self.gemini_pool))
        
        # Save settings
        self.parent.save_config()
        self.parent.write_log(f"[API MANAGER] Saved {len(self.saved_keys)} key(s), {len(self.gemini_pool)} active.")
        
        self.destroy()

class TrainVoiceWindow(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("TRAIN CUSTOM VOICE (LoRA)")
        self.geometry("650x650")
        self.configure(fg_color=DARK_BG)
        
        # Make modal
        self.transient(parent)
        self.grab_set()
        
        self.dataset_dir = ""
        self.dataset_audio_path = ""
        self.training_process = None
        self.dataset_process_thread = None
        
        # Build UI
        self.create_widgets()
        
    def create_widgets(self):
        # Header
        lbl_title = ctk.CTkLabel(self, text="🎓 VOXCPM2 VOICE DATASET & TRAINER", font=ctk.CTkFont(size=14, weight="bold"), text_color=GOLD)
        lbl_title.pack(pady=(15, 5))
        
        # Tabview
        self.tabview = ctk.CTkTabview(self, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.tabview.pack(fill="both", expand=True, padx=20, pady=(5, 10))
        
        tab_dataset = self.tabview.add("1. Create Dataset")
        tab_train = self.tabview.add("2. Train Voice Profile")
        
        # ==========================================
        # TAB 1: CREATE DATASET
        # ==========================================
        lbl_notice = ctk.CTkLabel(
            tab_dataset, 
            text="⚠️ SAFETY NOTICE: Only train using licensed or user-provided voices.\nDo not scrape or train on celebrity/actor voices without permission.",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=GOLD,
            justify="center"
        )
        lbl_notice.pack(fill="x", padx=15, pady=(10, 10))
        
        form_dataset = ctk.CTkFrame(tab_dataset, fg_color="transparent")
        form_dataset.pack(fill="x", padx=15, pady=5)
        
        # Row 1: File selector
        row_file = ctk.CTkFrame(form_dataset, fg_color="transparent")
        row_file.pack(fill="x", pady=6)
        btn_browse_audio = ctk.CTkButton(
            row_file, 
            text="Browse Voice Sample", 
            width=150, 
            height=26, 
            fg_color="transparent", 
            border_color=GOLD, 
            border_width=1, 
            text_color=GOLD,
            command=self.browse_dataset_audio
        )
        btn_browse_audio.pack(side="left")
        self.lbl_dataset_audio = ctk.CTkLabel(row_file, text="No voice file selected (.wav, .mp3, etc.)", font=ctk.CTkFont(size=10), text_color=TEXT_GRAY, anchor="w")
        self.lbl_dataset_audio.pack(side="left", padx=10, fill="x", expand=True)
        
        # Row 2: Speaker Name
        row_spk = ctk.CTkFrame(form_dataset, fg_color="transparent")
        row_spk.pack(fill="x", pady=6)
        ctk.CTkLabel(row_spk, text="Speaker Name:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self.entry_dataset_speaker = ctk.CTkEntry(row_spk, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.entry_dataset_speaker.pack(side="left", fill="x", expand=True)
        self.entry_dataset_speaker.insert(0, "custom_character")
        
        # Row 3: Language selector
        row_lang = ctk.CTkFrame(form_dataset, fg_color="transparent")
        row_lang.pack(fill="x", pady=6)
        ctk.CTkLabel(row_lang, text="Voice Language:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self.dataset_lang_menu = ctk.CTkOptionMenu(
            row_lang, 
            values=get_all_display_names(), 
            width=150
        )
        self.dataset_lang_menu.pack(side="left")
        self.dataset_lang_menu.set("English")
        
        # Row 4: Permission Checkbox
        self.chk_permission_var = ctk.BooleanVar(value=False)
        self.chk_permission = ctk.CTkCheckBox(
            form_dataset, 
            text="I confirm I have permission to use this voice and will not train on celebrity/actor voices without permission.",
            variable=self.chk_permission_var,
            font=ctk.CTkFont(size=10),
            text_color="white",
            onvalue=True,
            offvalue=False
        )
        self.chk_permission.pack(fill="x", pady=10)
        
        # Button: Generate Dataset
        self.btn_generate_dataset = ctk.CTkButton(
            tab_dataset,
            text="📂 GENERATE DATASET",
            height=32,
            fg_color=GOLD,
            text_color="black",
            font=ctk.CTkFont(weight="bold"),
            command=self.start_dataset_generation
        )
        self.btn_generate_dataset.pack(fill="x", padx=30, pady=(5, 10))
        
        # Dataset Log area
        dataset_log_frame = ctk.CTkFrame(tab_dataset, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        dataset_log_frame.pack(fill="both", expand=True, padx=15, pady=5)
        
        self.dataset_log_text = ctk.CTkTextbox(dataset_log_frame, fg_color=DARK_BG, text_color="#00FF00", font=ctk.CTkFont(family="Consolas", size=10))
        self.dataset_log_text.pack(fill="both", expand=True, padx=5, pady=5)
        self.dataset_log_text.insert("end", "[READY] Configure fields and click 'Generate Dataset' to begin.\n")
        self.dataset_log_text.configure(state="disabled")
        
        # ==========================================
        # TAB 2: TRAIN VOICE PROFILE
        # ==========================================
        form_train = ctk.CTkFrame(tab_train, fg_color="transparent")
        form_train.pack(fill="x", padx=15, pady=10)
        
        # Row 1: Selected Dataset Folder
        row_dataset = ctk.CTkFrame(form_train, fg_color="transparent")
        row_dataset.pack(fill="x", pady=6)
        btn_select_dir = ctk.CTkButton(
            row_dataset, 
            text="Select Dataset Folder", 
            width=150, 
            height=26, 
            fg_color="transparent", 
            border_color=GOLD, 
            border_width=1, 
            text_color=GOLD, 
            command=self.select_dataset_dir
        )
        btn_select_dir.pack(side="left")
        self.lbl_dataset_dir = ctk.CTkLabel(row_dataset, text="No folder selected (.wav + .txt pairs required)", font=ctk.CTkFont(size=10), text_color=TEXT_GRAY, anchor="w")
        self.lbl_dataset_dir.pack(side="left", padx=10, fill="x", expand=True)
        
        # Row 2: Voice Name
        row_name = ctk.CTkFrame(form_train, fg_color="transparent")
        row_name.pack(fill="x", pady=6)
        ctk.CTkLabel(row_name, text="Output Voice Name:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self.entry_voice_name = ctk.CTkEntry(row_name, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.entry_voice_name.pack(side="left", fill="x", expand=True)
        self.entry_voice_name.insert(0, "custom_character")
        
        # Row 3: Hyperparameters
        row_params = ctk.CTkFrame(form_train, fg_color="transparent")
        row_params.pack(fill="x", pady=6)
        
        ctk.CTkLabel(row_params, text="Epochs:", font=ctk.CTkFont(size=11), text_color="white").grid(row=0, column=0, sticky="w", pady=2)
        self.epochs_menu = ctk.CTkOptionMenu(row_params, values=["5", "10", "15", "20", "30"], width=80)
        self.epochs_menu.grid(row=0, column=1, padx=(10, 20), pady=2)
        self.epochs_menu.set("10")
        
        ctk.CTkLabel(row_params, text="Learning Rate:", font=ctk.CTkFont(size=11), text_color="white").grid(row=0, column=2, sticky="w", pady=2)
        self.lr_menu = ctk.CTkOptionMenu(row_params, values=["1e-4", "5e-5", "2e-5", "1e-5"], width=90)
        self.lr_menu.grid(row=0, column=3, padx=(10, 20), pady=2)
        self.lr_menu.set("5e-5")
        
        ctk.CTkLabel(row_params, text="Batch Size:", font=ctk.CTkFont(size=11), text_color="white").grid(row=0, column=4, sticky="w", pady=2)
        self.batch_menu = ctk.CTkOptionMenu(row_params, values=["1", "2", "4"], width=80)
        self.batch_menu.grid(row=0, column=5, padx=(10, 0), pady=2)
        self.batch_menu.set("1")
        
        # Action Row for Tab 2
        action_train_row = ctk.CTkFrame(tab_train, fg_color="transparent")
        action_train_row.pack(fill="x", padx=15, pady=(5, 10))
        
        self.btn_start_train = ctk.CTkButton(
            action_train_row, 
            text="🚀 START TRAINING", 
            height=32, 
            fg_color=GOLD, 
            text_color="black", 
            font=ctk.CTkFont(weight="bold"), 
            command=self.start_training
        )
        self.btn_start_train.pack(fill="x")
        
        # Training Log area
        train_log_frame = ctk.CTkFrame(tab_train, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        train_log_frame.pack(fill="both", expand=True, padx=15, pady=5)
        
        self.log_text = ctk.CTkTextbox(train_log_frame, fg_color=DARK_BG, text_color="#00FF00", font=ctk.CTkFont(family="Consolas", size=10))
        self.log_text.pack(fill="both", expand=True, padx=5, pady=5)
        self.log_text.insert("end", "[READY] Configure fields and click 'Start Training' to begin.\n")
        self.log_text.configure(state="disabled")
        
        # Bottom Close Row
        self.bottom_bar = ctk.CTkFrame(self, fg_color="transparent")
        self.bottom_bar.pack(fill="x", padx=20, pady=(5, 15))
        self.btn_cancel = ctk.CTkButton(
            self.bottom_bar, 
            text="Close Window", 
            width=120, 
            height=32, 
            fg_color="transparent", 
            border_color=BORDER_GRAY, 
            border_width=1, 
            text_color="white", 
            command=self.on_close
        )
        self.btn_cancel.pack(side="left")

    def write_log(self, msg: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        
    def write_dataset_log(self, msg: str):
        self.dataset_log_text.configure(state="normal")
        self.dataset_log_text.insert("end", msg + "\n")
        self.dataset_log_text.see("end")
        self.dataset_log_text.configure(state="disabled")
        
    def browse_dataset_audio(self):
        filename = filedialog.askopenfilename(
            title="Select Voice Sample Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3 *.m4a *.flac *.ogg")]
        )
        if filename:
            self.dataset_audio_path = filename
            self.lbl_dataset_audio.configure(text=truncate_path(filename), text_color="white")
            self.after(0, self.write_dataset_log, f"[FILE] Selected: {filename}")
            
            suggested = os.path.splitext(os.path.basename(filename))[0].replace(" ", "_").lower()
            self.entry_dataset_speaker.delete(0, "end")
            self.entry_dataset_speaker.insert(0, suggested)
            self.entry_voice_name.delete(0, "end")
            self.entry_voice_name.insert(0, suggested)

    def start_dataset_generation(self):
        if not self.dataset_audio_path:
            self.after(0, self.write_dataset_log, "[ERROR] Please select a voice sample audio file first!")
            return
            
        speaker_name = self.entry_dataset_speaker.get().strip().replace(" ", "_")
        if not speaker_name:
            self.after(0, self.write_dataset_log, "[ERROR] Please enter a valid speaker name!")
            return
            
        if not self.chk_permission_var.get():
            self.after(0, self.write_dataset_log, "[ERROR] You must confirm that you have permission to use this voice!")
            return
            
        language = self.dataset_lang_menu.get()
        self.btn_generate_dataset.configure(state="disabled", text="GENERATING DATASET...")
        
        import threading
        self.dataset_process_thread = threading.Thread(
            target=self.generate_voice_dataset_thread, 
            args=(self.dataset_audio_path, speaker_name, language),
            daemon=True
        )
        self.dataset_process_thread.start()

    def generate_voice_dataset_thread(self, audio_file, speaker_name, language):
        import subprocess
        try:
            self.after(0, self.write_dataset_log, "[PROCESS] Starting dataset generation...")
            
            base_dir = os.path.dirname(os.path.abspath(__file__))
            dataset_dir = os.path.join(os.path.dirname(base_dir), "voices", "custom_datasets", speaker_name)
            os.makedirs(dataset_dir, exist_ok=True)
            
            audio_out_path = os.path.join(dataset_dir, "audio.wav")
            
            self.after(0, self.write_dataset_log, "   -> Converting and removing silence/noise...")
            ffmpeg_path = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
            
            cmd = [
                ffmpeg_path, "-y",
                "-i", audio_file,
                "-af", "silenceremove=stop_periods=-1:stop_duration=0.5:stop_threshold=-40dB,highpass=f=100,lowpass=f=7000",
                "-ar", "16000",
                "-ac", "1",
                audio_out_path
            ]
            result = process_manager.run_ffmpeg(cmd, log_callback=lambda msg: self.after(0, self.write_dataset_log, msg))
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg conversion error: {result.stdout}")
                
            self.after(0, self.write_dataset_log, "   -> Transcribing audio with Whisper...")
            
            api_keys = self.parent.config["gemini_pool"]
            from dubber_core import DubbingEngine
            engine = DubbingEngine(
                api_key=api_keys if api_keys else "dummy",
                target_lang=language,
                tts_voice="en-US-GuyNeural"
            )
            
            segments = engine.transcribe(audio_out_path)
            if not segments:
                raise ValueError("No speech segments detected in the audio file.")
                
            self.after(0, self.write_dataset_log, f"   -> Detected {len(segments)} segments. Auto-splitting into clips...")
            
            transcript_lines = []
            for idx, seg in enumerate(segments):
                start = seg["start"]
                end = seg["end"]
                text = seg["text"].strip()
                if not text:
                    continue
                    
                clip_wav_name = f"clip_{idx}.wav"
                clip_wav_path = os.path.join(dataset_dir, clip_wav_name)
                clip_txt_path = os.path.join(dataset_dir, f"clip_{idx}.txt")
                
                slice_cmd = [
                    ffmpeg_path, "-y",
                    "-ss", str(start),
                    "-to", str(end),
                    "-i", audio_out_path,
                    "-c", "copy",
                    clip_wav_path
                ]
                process_manager.run_ffmpeg(slice_cmd, log_callback=lambda msg: self.after(0, self.write_dataset_log, msg))
                
                with open(clip_txt_path, "w", encoding="utf-8") as tf:
                    tf.write(text)
                    
                transcript_lines.append(f"{clip_wav_name}|{text}")
                
            transcript_txt_path = os.path.join(dataset_dir, "transcript.txt")
            with open(transcript_txt_path, "w", encoding="utf-8") as tf:
                tf.write("\n".join(transcript_lines))
                
            metadata_path = os.path.join(dataset_dir, "metadata.json")
            with open(metadata_path, "w", encoding="utf-8") as mf:
                json.dump({
                    "speaker_name": speaker_name,
                    "language": language,
                    "sample_count": len(transcript_lines)
                }, mf, indent=4)
                
            # Save speaker_name.txt and language.txt
            spk_txt_path = os.path.join(dataset_dir, "speaker_name.txt")
            with open(spk_txt_path, "w", encoding="utf-8") as sf:
                sf.write(speaker_name)
                
            lang_txt_path = os.path.join(dataset_dir, "language.txt")
            with open(lang_txt_path, "w", encoding="utf-8") as lf:
                lf.write(language)
                
            self.after(0, self.write_dataset_log, f"\n[SUCCESS] Dataset generated successfully!")
            self.after(0, self.write_dataset_log, f"          Folder: {dataset_dir}")
            self.after(0, self.write_dataset_log, f"          Audio: audio.wav")
            self.after(0, self.write_dataset_log, f"          Transcript: transcript.txt ({len(transcript_lines)} segments)")
            
            self.after(0, self.on_dataset_generation_success, dataset_dir, speaker_name)
            
        except Exception as e:
            self.after(0, self.write_dataset_log, f"[ERROR] Dataset generation failed: {e}")
            self.after(0, self.reset_dataset_button)

    def on_dataset_generation_success(self, dataset_dir, speaker_name):
        self.reset_dataset_button()
        self.dataset_dir = dataset_dir
        self.lbl_dataset_dir.configure(text=truncate_path(dataset_dir), text_color="white")
        self.entry_voice_name.delete(0, "end")
        self.entry_voice_name.insert(0, speaker_name)
        self.tabview.set("2. Train Voice Profile")
        self.write_log(f"[DATASET] Loaded generated dataset: {dataset_dir}")

    def reset_dataset_button(self):
        self.btn_generate_dataset.configure(state="normal", text="📂 GENERATE DATASET")

    def select_dataset_dir(self):
        folder = filedialog.askdirectory(title="Choose Dataset Folder (containing .wav and .txt pairs)")
        if folder:
            self.dataset_dir = folder
            self.lbl_dataset_dir.configure(text=truncate_path(folder), text_color="white")
            
    def start_training(self):
        if not self.dataset_dir:
            self.write_log("[ERROR] Please select dataset folder first!")
            return
            
        voice_name = self.entry_voice_name.get().strip()
        if not voice_name:
            self.write_log("[ERROR] Please enter a valid output voice name!")
            return
            
        epochs = self.epochs_menu.get()
        lr = self.lr_menu.get()
        batch_size = self.batch_menu.get()
        
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices", "custom")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{voice_name}.pth")
        
        self.btn_start_train.configure(state="disabled", text="TRAINING...")
        self.btn_cancel.configure(text="Cancel Training")
        self.write_log(f"[TRAIN] Launching fine-tuning for voice: {voice_name}")
        self.write_log(f"        Output path: {output_path}")
        self.write_log(f"        Config: Epochs={epochs}, LR={lr}, Batch={batch_size}")
        
        if "python" in os.path.basename(sys.executable).lower():
            python_exe = sys.executable
        else:
            python_exe = "python"
            
        base_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
        script_path = os.path.join(base_dir, "train_voxcpm.py")
        if not os.path.exists(script_path):
            script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_voxcpm.py")
            
        cmd = [
            python_exe,
            script_path,
            "--dataset_dir", self.dataset_dir,
            "--output_path", output_path,
            "--epochs", epochs,
            "--lr", lr,
            "--batch_size", batch_size
        ]
        
        import threading
        self.training_thread = threading.Thread(target=self.run_training_subprocess, args=(cmd, output_path))
        self.training_thread.daemon = True
        self.training_thread.start()
        
    def run_training_subprocess(self, cmd, output_path):
        import subprocess
        try:
            self.training_process = process_manager.start_hidden_process(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", bufsize=1)
            
            while True:
                line = self.training_process.stdout.readline()
                if not line:
                    break
                self.after(0, self.write_log, line.strip())
                
            self.training_process.wait()
            ret_code = self.training_process.returncode
            if ret_code == 0:
                self.after(0, self.write_log, f"\n[SUCCESS] Training completed! Custom voice saved.")
                self.after(0, self.on_training_success, output_path)
            else:
                self.after(0, self.write_log, f"\n[ERROR] Training failed with exit code: {ret_code}")
                self.after(0, self.reset_buttons)
        except Exception as e:
            self.after(0, self.write_log, f"[ERROR] Subprocess launch exception: {e}")
            self.after(0, self.reset_buttons)
            
    def on_training_success(self, output_path):
        self.reset_buttons()
        self.parent.lora_weights_path = output_path
        self.parent.use_lora_voice_var.set(True)
        self.parent.lbl_lora_path.configure(text=truncate_path(output_path), text_color="white")
        self.parent.toggle_clone_widgets()
        self.parent.render_speaker_mapping()
        self.parent.save_config()
        self.btn_cancel.configure(text="Close Window")
        
    def reset_buttons(self):
        self.btn_start_train.configure(state="normal", text="🚀 START TRAINING")
        self.btn_cancel.configure(text="Close Window")
        
    def on_close(self):
        if self.training_process and self.training_process.poll() is None:
            self.training_process.kill()
            self.write_log("[CANCEL] Training process terminated by user.")
            self.reset_buttons()
        else:
            self.destroy()


class ProVOImportWindow(ctk.CTkToplevel):
    """Import professional voice-over audio → VoxCPM clone profile."""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("🎙️ IMPORT PRO VO → CLONE PROFILE")
        self.geometry("640x620")
        self.configure(fg_color=DARK_BG)
        self.transient(parent)
        self.grab_set()

        from voice_profile_manager import VoiceProfileManager
        self.vpm = VoiceProfileManager(os.path.dirname(os.path.abspath(__file__)))

        self.source_path = ""
        self.busy = False

        ctk.CTkLabel(
            self, text="🎙️ PROFESSIONAL VOICE-OVER → VOXCPM CLONE",
            font=ctk.CTkFont(size=14, weight="bold"), text_color=GOLD
        ).pack(pady=(14, 4))
        ctk.CTkLabel(
            self,
            text="Use only voices you own or have license to clone (hired talent / your recordings).",
            font=ctk.CTkFont(size=10), text_color=TEXT_GRAY
        ).pack(pady=(0, 8))

        form = ctk.CTkFrame(self, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        form.pack(fill="both", expand=True, padx=16, pady=6)

        # Source file
        row1 = ctk.CTkFrame(form, fg_color="transparent")
        row1.pack(fill="x", padx=12, pady=(12, 4))
        ctk.CTkButton(
            row1, text="Browse VO File", width=130, height=28,
            fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD,
            command=self.browse_source
        ).pack(side="left")
        self.lbl_source = ctk.CTkLabel(row1, text="No file selected (.wav .mp3 .mp4 …)", font=ctk.CTkFont(size=10), text_color=TEXT_GRAY, anchor="w")
        self.lbl_source.pack(side="left", padx=10, fill="x", expand=True)

        # Profile name
        row2 = ctk.CTkFrame(form, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row2, text="Profile Name:", width=110, anchor="w", font=ctk.CTkFont(size=11)).pack(side="left")
        self.entry_name = ctk.CTkEntry(row2, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY)
        self.entry_name.pack(side="left", fill="x", expand=True)
        self.entry_name.insert(0, "Pro_VO_Narrator")

        # Language + gender
        row3 = ctk.CTkFrame(form, fg_color="transparent")
        row3.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row3, text="Sample Lang:", width=110, anchor="w", font=ctk.CTkFont(size=11)).pack(side="left")
        self.opt_lang = ctk.CTkOptionMenu(row3, values=get_all_display_names(), width=140)
        self.opt_lang.pack(side="left", padx=(0, 12))
        try:
            self.opt_lang.set(self.parent.language_menu.get() if hasattr(self.parent, "language_menu") else "English")
        except Exception:
            self.opt_lang.set("English")
        ctk.CTkLabel(row3, text="Gender:", font=ctk.CTkFont(size=11)).pack(side="left")
        self.opt_gender = ctk.CTkOptionMenu(row3, values=["Unknown", "Male", "Female"], width=100)
        self.opt_gender.pack(side="left", padx=6)
        self.opt_gender.set("Unknown")

        # Trim
        row4 = ctk.CTkFrame(form, fg_color="transparent")
        row4.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row4, text="Trim Start (s):", width=110, anchor="w", font=ctk.CTkFont(size=11)).pack(side="left")
        self.entry_start = ctk.CTkEntry(row4, width=70, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY)
        self.entry_start.pack(side="left")
        self.entry_start.insert(0, "0")
        ctk.CTkLabel(row4, text="Duration (s):", font=ctk.CTkFont(size=11)).pack(side="left", padx=(12, 0))
        self.entry_dur = ctk.CTkEntry(row4, width=70, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY)
        self.entry_dur.pack(side="left", padx=6)
        self.entry_dur.insert(0, "10")
        ctk.CTkLabel(row4, text="(ideal 5–12s)", font=ctk.CTkFont(size=10), text_color=TEXT_GRAY).pack(side="left")

        self.denoise_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(form, text="Denoise + normalize (recommended for VO)", variable=self.denoise_var, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=4)

        # Description
        row5 = ctk.CTkFrame(form, fg_color="transparent")
        row5.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row5, text="Description:", width=110, anchor="w", font=ctk.CTkFont(size=11)).pack(side="left")
        self.entry_desc = ctk.CTkEntry(row5, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY, placeholder_text="e.g. warm male documentary narrator")
        self.entry_desc.pack(side="left", fill="x", expand=True)

        # Transcript
        ctk.CTkLabel(form, text="Transcript (exact words in the sample):", font=ctk.CTkFont(size=11), anchor="w").pack(fill="x", padx=12, pady=(8, 2))
        self.txt_transcript = ctk.CTkTextbox(form, height=90, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1, font=ctk.CTkFont(size=11))
        self.txt_transcript.pack(fill="x", padx=12, pady=2)

        row_tr = ctk.CTkFrame(form, fg_color="transparent")
        row_tr.pack(fill="x", padx=12, pady=4)
        self.btn_auto_tr = ctk.CTkButton(
            row_tr, text="Auto-Transcribe Sample", width=160, height=26,
            fg_color="#3a3a5c", hover_color="#5050a0", command=self.auto_transcribe
        )
        self.btn_auto_tr.pack(side="left")
        self.lbl_status = ctk.CTkLabel(row_tr, text="", font=ctk.CTkFont(size=10), text_color=TEXT_GRAY, anchor="w")
        self.lbl_status.pack(side="left", padx=10, fill="x", expand=True)

        # Existing profiles list
        ctk.CTkLabel(form, text="Saved Pro VO Profiles:", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD, anchor="w").pack(fill="x", padx=12, pady=(10, 2))
        self.list_box = ctk.CTkScrollableFrame(form, height=100, fg_color=DARK_BG)
        self.list_box.pack(fill="both", expand=True, padx=12, pady=4)
        self.refresh_list()

        # Actions
        bot = ctk.CTkFrame(self, fg_color="transparent")
        bot.pack(fill="x", padx=16, pady=10)
        ctk.CTkButton(bot, text="Close", width=90, height=32, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, command=self.destroy).pack(side="left")
        self.btn_import = ctk.CTkButton(
            bot, text="✔ Import & Apply to VoxCPM", height=32, fg_color=GOLD, hover_color="#ffb300",
            text_color="black", font=ctk.CTkFont(weight="bold"), command=self.import_and_apply
        )
        self.btn_import.pack(side="right", fill="x", expand=True, padx=(10, 0))

    def refresh_list(self):
        for w in self.list_box.winfo_children():
            w.destroy()
        profiles = self.vpm.list_profiles()
        if not profiles:
            ctk.CTkLabel(self.list_box, text="No profiles yet.", text_color=TEXT_GRAY, font=ctk.CTkFont(size=10)).pack(anchor="w", padx=4, pady=4)
            return
        for p in profiles:
            row = ctk.CTkFrame(self.list_box, fg_color="transparent")
            row.pack(fill="x", pady=2)
            label = f"{p.get('name')}  ·  {p.get('language', '?')}  ·  {p.get('gender', '?')}"
            ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=10), anchor="w").pack(side="left", fill="x", expand=True)
            ctk.CTkButton(
                row, text="Use", width=50, height=22, font=ctk.CTkFont(size=10),
                command=lambda pid=p["id"]: self.apply_existing(pid)
            ).pack(side="right", padx=2)
            ctk.CTkButton(
                row, text="✕", width=28, height=22, font=ctk.CTkFont(size=10),
                fg_color=RED, hover_color="#b71c1c",
                command=lambda pid=p["id"]: self.delete_existing(pid)
            ).pack(side="right")

    def browse_source(self):
        path = filedialog.askopenfilename(
            title="Select Professional Voice-Over Sample",
            filetypes=[
                ("Audio/Video", "*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mkv *.mov *.webm"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.source_path = path
            self.lbl_source.configure(text=truncate_path(path), text_color="white")
            base = os.path.splitext(os.path.basename(path))[0]
            if self.entry_name.get().strip() in ("", "Pro_VO_Narrator"):
                self.entry_name.delete(0, "end")
                self.entry_name.insert(0, base[:40])

    def auto_transcribe(self):
        if self.busy:
            return
        if not self.source_path or not os.path.exists(self.source_path):
            messagebox.showwarning("Pro VO", "Select a VO file first.")
            return

        self.busy = True
        self.btn_auto_tr.configure(state="disabled", text="Transcribing…")
        self.lbl_status.configure(text="Extracting short sample + Whisper…")

        def worker():
            try:
                import tempfile
                from extract_voice_reference import extract_segment
                from voice_profile_manager import auto_transcribe

                start = float(self.entry_start.get() or 0)
                dur = float(self.entry_dur.get() or 10)
                tmp = os.path.join(tempfile.gettempdir(), "azt_pro_vo_preview.wav")
                extract_segment(self.source_path, tmp, start, dur, denoise=self.denoise_var.get())
                text = auto_transcribe(tmp, self.opt_lang.get())
                self.after(0, lambda: self._set_transcript(text, ok=True))
            except Exception as e:
                err = str(e)
                self.after(0, lambda: self._set_transcript("", ok=False, err=err))

        threading.Thread(target=worker, daemon=True).start()

    def _set_transcript(self, text, ok=True, err=""):
        self.busy = False
        self.btn_auto_tr.configure(state="normal", text="Auto-Transcribe Sample")
        if ok:
            self.txt_transcript.delete("1.0", "end")
            self.txt_transcript.insert("1.0", text)
            self.lbl_status.configure(text="Transcript ready — please proofread.", text_color=GREEN)
        else:
            self.lbl_status.configure(text=f"Transcribe failed: {err}", text_color=RED)

    def import_and_apply(self):
        if self.busy:
            return
        if not self.source_path or not os.path.exists(self.source_path):
            messagebox.showwarning("Pro VO", "Select a VO file first.")
            return
        name = self.entry_name.get().strip()
        if not name:
            messagebox.showwarning("Pro VO", "Enter a profile name.")
            return
        transcript = self.txt_transcript.get("1.0", "end").strip()
        if not transcript:
            if not messagebox.askyesno(
                "Empty transcript",
                "No transcript entered. Clone quality will be weaker.\nContinue anyway?"
            ):
                return

        try:
            start = float(self.entry_start.get() or 0)
            dur = float(self.entry_dur.get() or 10)
        except ValueError:
            messagebox.showerror("Pro VO", "Start / Duration must be numbers.")
            return

        self.busy = True
        self.btn_import.configure(state="disabled", text="Importing…")
        self.lbl_status.configure(text="Normalizing audio + saving profile…")

        def worker():
            try:
                profile = self.vpm.create_profile(
                    name=name,
                    source_path=self.source_path,
                    transcript=transcript,
                    language=self.opt_lang.get(),
                    gender=self.opt_gender.get(),
                    description=self.entry_desc.get().strip(),
                    start=start,
                    duration=dur,
                    denoise=self.denoise_var.get(),
                )
                try:
                    score, rating, details = analyze_voice_quality(profile["wav_path"])
                    profile["quality"] = {"score": score, "rating": rating, "details": details}
                    self.vpm.save_catalog()
                except Exception:
                    score, rating, details = 0, "Unknown", ""
                self.after(0, lambda: self._on_import_done(profile, score, rating, details))
            except Exception as e:
                err = str(e)
                self.after(0, lambda: self._on_import_fail(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_import_done(self, profile, score, rating, details):
        self.busy = False
        self.btn_import.configure(state="normal", text="✔ Import & Apply to VoxCPM")
        self.lbl_status.configure(
            text=f"Saved '{profile['name']}' — quality {score}/100 ({rating})",
            text_color=GREEN if score >= 70 else GOLD
        )
        if hasattr(self.parent, "apply_voice_profile"):
            self.parent.apply_voice_profile(profile)
        self.refresh_list()
        messagebox.showinfo(
            "Pro VO Profile Ready",
            f"Profile '{profile['name']}' saved and applied to VoxCPM.\n\n"
            f"Quality: {score}/100 ({rating})\n{details}\n\n"
            f"WAV: {profile['wav_path']}"
        )

    def _on_import_fail(self, err):
        self.busy = False
        self.btn_import.configure(state="normal", text="✔ Import & Apply to VoxCPM")
        self.lbl_status.configure(text=f"Import failed: {err}", text_color=RED)
        messagebox.showerror("Pro VO Import Failed", err)

    def apply_existing(self, profile_id):
        p = self.vpm.get_by_id(profile_id)
        if not p:
            return
        if hasattr(self.parent, "apply_voice_profile"):
            self.parent.apply_voice_profile(p)
        messagebox.showinfo("Applied", f"Profile '{p.get('name')}' applied to VoxCPM clone settings.")

    def delete_existing(self, profile_id):
        p = self.vpm.get_by_id(profile_id)
        if not p:
            return
        if messagebox.askyesno("Delete", f"Delete profile '{p.get('name')}'?"):
            self.vpm.delete_profile(profile_id)
            self.refresh_list()
            if hasattr(self.parent, "refresh_voice_profile_menu"):
                self.parent.refresh_voice_profile_menu()


class CharacterStudioWindow(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("👤 CHARACTER STUDIO")
        self.geometry("800x600")
        self.configure(fg_color=DARK_BG)
        
        self.transient(parent)
        self.grab_set()
        
        self.characters_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "characters")
        os.makedirs(self.characters_dir, exist_ok=True)
        
        self.current_character = None
        self.character_list = []
        
        # Build voice list
        self.voice_options = self.parent.get_voice_options()
        self.voice_names = list(self.voice_options.keys())
        
        self.create_widgets()
        self.refresh_character_list()
        
    def create_widgets(self):
        # Header
        lbl_title = ctk.CTkLabel(self, text="👤 CHARACTER STUDIO", font=ctk.CTkFont(size=16, weight="bold"), text_color=GOLD)
        lbl_title.pack(pady=(15, 10))
        
        # Main split container
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(fill="both", expand=True, padx=20, pady=5)
        
        # Left pane: Character List (Width: 220)
        self.left_pane = ctk.CTkFrame(self.main_container, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1, width=220)
        self.left_pane.pack(side="left", fill="both", expand=False, padx=(0, 10))
        self.left_pane.pack_propagate(False)
        
        lbl_list_hdr = ctk.CTkLabel(self.left_pane, text="CHARACTERS", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD)
        lbl_list_hdr.pack(pady=(10, 5))
        
        self.list_frame = ctk.CTkScrollableFrame(self.left_pane, fg_color="transparent", border_width=0)
        self.list_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        btn_new_char = ctk.CTkButton(
            self.left_pane,
            text="➕ New Character",
            fg_color="transparent",
            border_color=GOLD,
            border_width=1,
            text_color=GOLD,
            font=ctk.CTkFont(size=11, weight="bold"),
            height=28,
            command=self.click_new_character
        )
        btn_new_char.pack(fill="x", padx=10, pady=10)
        
        # Right pane: Details form
        self.right_pane = ctk.CTkFrame(self.main_container, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.right_pane.pack(side="right", fill="both", expand=True)
        
        # Form Container inside right pane
        form_scroll = ctk.CTkScrollableFrame(self.right_pane, fg_color="transparent", border_width=0)
        form_scroll.pack(fill="both", expand=True, padx=15, pady=15)
        
        # Character Name
        row_name = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_name.pack(fill="x", pady=6)
        ctk.CTkLabel(row_name, text="Character Name:", font=ctk.CTkFont(size=11), text_color="white", width=130, anchor="w").pack(side="left")
        self.ent_name = ctk.CTkEntry(row_name, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.ent_name.pack(side="left", fill="x", expand=True)
        
        # Speaker ID
        row_spk = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_spk.pack(fill="x", pady=6)
        ctk.CTkLabel(row_spk, text="Speaker ID (optional):", font=ctk.CTkFont(size=11), text_color="white", width=130, anchor="w").pack(side="left")
        self.ent_speaker_id = ctk.CTkEntry(row_spk, height=26, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.ent_speaker_id.pack(side="left", fill="x", expand=True)
        
        # Assigned Voice
        row_voice = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_voice.pack(fill="x", pady=6)
        ctk.CTkLabel(row_voice, text="Assigned Voice:", font=ctk.CTkFont(size=11), text_color="white", width=130, anchor="w").pack(side="left")
        self.opt_voice = ctk.CTkOptionMenu(row_voice, values=self.voice_names, height=26)
        self.opt_voice.pack(side="left", fill="x", expand=True)
        if self.voice_names:
            self.opt_voice.set(self.voice_names[0])
            
        # Gender & Age Row
        row_demographics = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_demographics.pack(fill="x", pady=6)
        ctk.CTkLabel(row_demographics, text="Gender:", font=ctk.CTkFont(size=11), text_color="white", width=60, anchor="w").pack(side="left")
        self.opt_gender = ctk.CTkOptionMenu(row_demographics, values=["Male", "Female", "Unknown"], width=100, height=26)
        self.opt_gender.pack(side="left", padx=(0, 20))
        self.opt_gender.set("Unknown")
        
        ctk.CTkLabel(row_demographics, text="Estimated Age:", font=ctk.CTkFont(size=11), text_color="white", width=90, anchor="w").pack(side="left")
        self.opt_age = ctk.CTkOptionMenu(row_demographics, values=["Child", "Youth", "Adult", "Elderly"], width=100, height=26)
        self.opt_age.pack(side="left")
        self.opt_age.set("Adult")
        
        # Voice Parameters: Pitch, Speed (Rate), Volume
        row_params = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_params.pack(fill="x", pady=6)
        
        ctk.CTkLabel(row_params, text="Pitch Override:", font=ctk.CTkFont(size=11), text_color="white").grid(row=0, column=0, sticky="w", pady=2)
        self.opt_pitch = ctk.CTkOptionMenu(row_params, values=["+0Hz", "-5Hz", "+5Hz", "-10Hz", "+10Hz", "-20Hz", "+20Hz"], width=90, height=26)
        self.opt_pitch.grid(row=0, column=1, padx=(10, 20), pady=2)
        self.opt_pitch.set("+0Hz")
        
        ctk.CTkLabel(row_params, text="Speed Override:", font=ctk.CTkFont(size=11), text_color="white").grid(row=0, column=2, sticky="w", pady=2)
        self.opt_speed = ctk.CTkOptionMenu(row_params, values=["+0%", "-10%", "+10%", "-20%", "+20%", "-30%", "+30%"], width=90, height=26)
        self.opt_speed.grid(row=0, column=3, padx=(10, 20), pady=2)
        self.opt_speed.set("+0%")
        
        ctk.CTkLabel(row_params, text="Volume Override:", font=ctk.CTkFont(size=11), text_color="white").grid(row=0, column=4, sticky="w", pady=2)
        self.opt_volume = ctk.CTkOptionMenu(row_params, values=["+0%", "-10%", "+10%", "-20%", "+20%", "-30%", "+30%"], width=90, height=26)
        self.opt_volume.grid(row=0, column=5, padx=(10, 0), pady=2)
        self.opt_volume.set("+0%")
        
        # Emotion Preset
        row_emotion = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_emotion.pack(fill="x", pady=6)
        ctk.CTkLabel(row_emotion, text="Emotion Preset:", font=ctk.CTkFont(size=11), text_color="white", width=130, anchor="w").pack(side="left")
        self.opt_emotion = ctk.CTkOptionMenu(row_emotion, values=["Neutral", "Happy", "Sad", "Angry", "Fear", "Excited", "Whisper", "Serious"], height=26)
        self.opt_emotion.pack(side="left", fill="x", expand=True)
        self.opt_emotion.set("Neutral")
        
        # Notes
        row_notes = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_notes.pack(fill="x", pady=6)
        ctk.CTkLabel(row_notes, text="Character Notes:", font=ctk.CTkFont(size=11), text_color="white", width=130, anchor="w").pack(side="left")
        self.txt_notes = ctk.CTkTextbox(form_scroll, height=100, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.txt_notes.pack(fill="x", pady=(2, 6))
        
        # Action Buttons row inside right pane
        act_row = ctk.CTkFrame(self.right_pane, fg_color="transparent")
        act_row.pack(fill="x", padx=15, pady=(5, 15))
        
        self.btn_save = ctk.CTkButton(act_row, text="💾 Save Profile", fg_color=GREEN, text_color="white", width=110, font=ctk.CTkFont(weight="bold"), command=self.save_current_profile)
        self.btn_save.pack(side="left", padx=2)
        
        self.btn_delete = ctk.CTkButton(act_row, text="❌ Delete", fg_color=RED, text_color="white", width=90, font=ctk.CTkFont(weight="bold"), command=self.delete_current_profile)
        self.btn_delete.pack(side="left", padx=2)
        
        self.btn_import = ctk.CTkButton(act_row, text="📥 Import JSON", fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, width=100, command=self.import_profile)
        self.btn_import.pack(side="right", padx=2)
        
        self.btn_export = ctk.CTkButton(act_row, text="📤 Export JSON", fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, width=100, command=self.export_profile)
        self.btn_export.pack(side="right", padx=2)
        
        # Bottom bar for close
        bottom_bar = ctk.CTkFrame(self, fg_color="transparent")
        bottom_bar.pack(fill="x", padx=20, pady=(5, 15))
        
        btn_close = ctk.CTkButton(bottom_bar, text="Close Studio", width=120, height=32, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, text_color="white", command=self.destroy)
        btn_close.pack(side="left")
        
    def refresh_character_list(self):
        for widget in self.list_frame.winfo_children():
            widget.destroy()
            
        self.character_list.clear()
        if not os.path.exists(self.characters_dir):
            return
            
        for filename in os.listdir(self.characters_dir):
            if filename.endswith(".json"):
                char_name = os.path.splitext(filename)[0]
                self.character_list.append(char_name)
                
        self.character_list.sort()
        
        for name in self.character_list:
            btn = ctk.CTkButton(
                self.list_frame,
                text=name,
                fg_color="transparent",
                text_color="white",
                anchor="w",
                height=26,
                font=ctk.CTkFont(size=11),
                command=lambda n=name: self.load_profile_details(n)
            )
            btn.pack(fill="x", pady=2)
            
        # Select first character if available
        if self.character_list:
            self.load_profile_details(self.character_list[0])
        else:
            self.click_new_character()
            
    def load_profile_details(self, name):
        self.current_character = name
        filepath = os.path.join(self.characters_dir, f"{name}.json")
        if not os.path.exists(filepath):
            return
            
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            self.ent_name.configure(state="normal")
            self.ent_name.delete(0, "end")
            self.ent_name.insert(0, data.get("name", name))
            self.ent_name.configure(state="disabled") # Disable name editing to keep it synced with file name
            
            self.ent_speaker_id.delete(0, "end")
            self.ent_speaker_id.insert(0, data.get("speaker_id", ""))
            
            voice_val = data.get("voice", "Use Main Config Setting")
            # Find the display name corresponding to the voice path/ID
            voice_display = "Use Main Config Setting"
            for k, v in self.voice_options.items():
                if v == voice_val:
                    voice_display = k
                    break
            self.opt_voice.set(voice_display)
            
            self.opt_gender.set(data.get("gender", "Unknown"))
            self.opt_age.set(data.get("age", "Adult"))
            self.opt_pitch.set(data.get("pitch", "+0Hz"))
            self.opt_speed.set(data.get("speed", "+0%"))
            self.opt_volume.set(data.get("volume", "+0%"))
            self.opt_emotion.set(data.get("emotion", "Neutral"))
            
            self.txt_notes.delete("1.0", "end")
            self.txt_notes.insert("1.0", data.get("notes", ""))
            
            # Update buttons list styling to show selection
            for btn in self.list_frame.winfo_children():
                if isinstance(btn, ctk.CTkButton):
                    if btn.cget("text") == name:
                        btn.configure(fg_color=GOLD, text_color="black")
                    else:
                        btn.configure(fg_color="transparent", text_color="white")
        except Exception as e:
            print(f"Error loading profile details: {e}")
            
    def click_new_character(self):
        self.current_character = None
        self.ent_name.configure(state="normal")
        self.ent_name.delete(0, "end")
        self.ent_speaker_id.delete(0, "end")
        if self.voice_names:
            self.opt_voice.set(self.voice_names[0])
        self.opt_gender.set("Unknown")
        self.opt_age.set("Adult")
        self.opt_pitch.set("+0Hz")
        self.opt_speed.set("+0%")
        self.opt_volume.set("+0%")
        self.opt_emotion.set("Neutral")
        self.txt_notes.delete("1.0", "end")
        
        # Deselect all buttons in list
        for btn in self.list_frame.winfo_children():
            if isinstance(btn, ctk.CTkButton):
                btn.configure(fg_color="transparent", text_color="white")
                
    def save_current_profile(self):
        name = self.ent_name.get().strip().replace(" ", "_")
        if not name:
            return
            
        voice_disp = self.opt_voice.get()
        voice_val = self.voice_options.get(voice_disp, "Use Main Config Setting")
        
        profile_data = {
            "name": name,
            "speaker_id": self.ent_speaker_id.get().strip(),
            "voice": voice_val,
            "gender": self.opt_gender.get(),
            "age": self.opt_age.get(),
            "pitch": self.opt_pitch.get(),
            "speed": self.opt_speed.get(),
            "volume": self.opt_volume.get(),
            "emotion": self.opt_emotion.get(),
            "notes": self.txt_notes.get("1.0", "end-1c").strip()
        }
        
        filepath = os.path.join(self.characters_dir, f"{name}.json")
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(profile_data, f, indent=4)
                
            # Update parent character memory
            self.parent.character_memory[name] = f"Character: {name}"
            self.parent.save_character_memory()
            self.parent.write_log(f"[CHARACTER] Profile '{name}' saved successfully.")
            self.refresh_character_list()
            self.load_profile_details(name)
            self.parent.render_speaker_mapping()
        except Exception as e:
            self.parent.write_log(f"[ERROR] Failed to save character profile: {e}")
            
    def delete_current_profile(self):
        if not self.current_character:
            return
        filepath = os.path.join(self.characters_dir, f"{self.current_character}.json")
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
                self.parent.write_log(f"[CHARACTER] Profile '{self.current_character}' deleted.")
                self.refresh_character_list()
                self.parent.render_speaker_mapping()
            except Exception as e:
                self.parent.write_log(f"[ERROR] Failed to delete profile: {e}")
                
    def import_profile(self):
        filename = filedialog.askopenfilename(
            title="Import Character Profile JSON",
            filetypes=[("JSON Files", "*.json")]
        )
        if filename:
            try:
                with open(filename, "r", encoding="utf-8") as f:
                    data = json.load(f)
                char_name = data.get("name")
                if not char_name:
                    char_name = os.path.splitext(os.path.basename(filename))[0]
                    data["name"] = char_name
                
                char_name_clean = char_name.strip().replace(" ", "_")
                filepath = os.path.join(self.characters_dir, f"{char_name_clean}.json")
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4)
                    
                # Update parent character memory
                self.parent.character_memory[char_name_clean] = f"Character: {char_name_clean}"
                self.parent.save_character_memory()
                self.parent.write_log(f"[CHARACTER] Imported profile '{char_name_clean}' successfully.")
                self.refresh_character_list()
                self.load_profile_details(char_name_clean)
                self.parent.render_speaker_mapping()
            except Exception as e:
                self.parent.write_log(f"[ERROR] Failed to import profile: {e}")
                
    def export_profile(self):
        if not self.current_character:
            return
        filepath = os.path.join(self.characters_dir, f"{self.current_character}.json")
        if not os.path.exists(filepath):
            return
            
        export_filename = filedialog.asksaveasfilename(
            title="Export Character Profile JSON",
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json")],
            initialfile=f"{self.current_character}.json"
        )
        if export_filename:
            try:
                import shutil
                shutil.copy(filepath, export_filename)
                self.parent.write_log(f"[CHARACTER] Profile '{self.current_character}' exported to: {export_filename}")
            except Exception as e:
                self.parent.write_log(f"[ERROR] Failed to export profile: {e}")

class EditTextDialog(ctk.CTkToplevel):
    def __init__(self, parent, title, initial_text, callback):
        super().__init__(parent)
        self.title(title)
        self.geometry("500x300")
        self.configure(fg_color=DARK_BG)
        
        self.transient(parent)
        self.grab_set()
        
        self.callback = callback
        
        # UI Elements
        lbl = ctk.CTkLabel(self, text="Edit Dialogue Line:", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        lbl.pack(pady=10)
        
        self.textbox = ctk.CTkTextbox(self, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1, font=ctk.CTkFont(size=12))
        self.textbox.pack(fill="both", expand=True, padx=20, pady=10)
        self.textbox.insert("1.0", initial_text)
        
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(fill="x", padx=20, pady=(5, 15))
        
        btn_cancel = ctk.CTkButton(btn_row, text="Cancel", width=100, height=28, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, text_color="white", command=self.destroy)
        btn_cancel.pack(side="left")
        
        btn_save = ctk.CTkButton(btn_row, text="Save", width=100, height=28, fg_color=GREEN, hover_color="#2e7d32", text_color="white", command=self.save_text)
        btn_save.pack(side="right")
        
    def save_text(self):
        text = self.textbox.get("1.0", "end-1c").strip()
        self.callback(text)
        self.destroy()

class CharacterTranslationTableWindow(ctk.CTkToplevel):
    def __init__(self, parent, video_path):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path
        self.title(f"CHARACTER DIALOGUE TRANSLATION - {os.path.basename(video_path)}")
        self.geometry("1200x650")
        self.configure(fg_color=DARK_BG)
        
        # Make modal
        self.transient(parent)
        self.grab_set()
        
        self.segments = self.parent.translated_cache.get(video_path, [])
        self.detected_speakers = self.parent.detected_speakers.get(video_path, ["Default Speaker"])
        
        # Load speaker profiles
        dir_name = os.path.dirname(video_path)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        if self.parent.dest_mode_var.get() == "auto":
            base_dir = dir_name
        else:
            base_dir = self.parent.custom_output_folder_path if self.parent.custom_output_folder_path else dir_name
        self.project_dir = os.path.join(base_dir, f"{base_name}_Project")
        self.profiles_path = os.path.join(self.project_dir, "speaker_profiles.json")
        
        self.speaker_profiles = {}
        if os.path.exists(self.profiles_path):
            try:
                with open(self.profiles_path, "r", encoding="utf-8") as f:
                    self.speaker_profiles = json.load(f)
            except Exception:
                pass
                
        self.create_widgets()
        
    def create_widgets(self):
        # Header title
        lbl_title = ctk.CTkLabel(self, text=f"💬 DIALOGUE EDITOR STUDIO", font=ctk.CTkFont(size=16, weight="bold"), text_color=GOLD)
        lbl_title.pack(pady=(15, 5))
        
        # Sub-header
        lbl_sub = ctk.CTkLabel(self, text="Edit translation texts, emotion presets, speaker assignments, and regenerate lines in real-time.", font=ctk.CTkFont(size=11), text_color=TEXT_GRAY)
        lbl_sub.pack(pady=(0, 5))
        
        # Control Panel Frame (Search, Filter, Bulk Edit)
        self.control_panel = ctk.CTkFrame(self, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.control_panel.pack(fill="x", padx=20, pady=5)
        
        # Row 1: Search & Filter
        row_sf = ctk.CTkFrame(self.control_panel, fg_color="transparent")
        row_sf.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(row_sf, text="🔍 Search:", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD).pack(side="left", padx=(0, 5))
        self.ent_search = ctk.CTkEntry(row_sf, placeholder_text="Type text to search...", height=24, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1, width=180)
        self.ent_search.pack(side="left", padx=(0, 15))
        self.ent_search.bind("<KeyRelease>", lambda e: self.populate_table())
        
        ctk.CTkLabel(row_sf, text="👤 Speaker:", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD).pack(side="left", padx=(0, 5))
        self.opt_filter_spk = ctk.CTkOptionMenu(row_sf, values=["All Speakers"] + self.detected_speakers, height=24, width=120, command=lambda v: self.populate_table())
        self.opt_filter_spk.pack(side="left", padx=(0, 15))
        self.opt_filter_spk.set("All Speakers")
        
        ctk.CTkLabel(row_sf, text="⚡ Status:", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD).pack(side="left", padx=(0, 5))
        self.opt_filter_status = ctk.CTkOptionMenu(row_sf, values=["All Statuses", "Pending", "Synthesized", "Edited"], height=24, width=110, command=lambda v: self.populate_table())
        self.opt_filter_status.pack(side="left")
        self.opt_filter_status.set("All Statuses")
        
        # Row 2: Bulk Edit
        row_bulk = ctk.CTkFrame(self.control_panel, fg_color="transparent")
        row_bulk.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(row_bulk, text="🛠️ Find:", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD).pack(side="left", padx=(0, 5))
        self.ent_find = ctk.CTkEntry(row_bulk, placeholder_text="Find text...", height=24, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1, width=100)
        self.ent_find.pack(side="left", padx=(0, 5))
        
        ctk.CTkLabel(row_bulk, text="Replace:", font=ctk.CTkFont(size=11), text_color="white").pack(side="left", padx=(0, 5))
        self.ent_replace = ctk.CTkEntry(row_bulk, placeholder_text="Replace with...", height=24, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1, width=100)
        self.ent_replace.pack(side="left", padx=(0, 5))
        
        self.btn_replace_all = ctk.CTkButton(row_bulk, text="Replace All", height=24, width=90, fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, font=ctk.CTkFont(size=11, weight="bold"), command=self.bulk_replace_text)
        self.btn_replace_all.pack(side="left", padx=(0, 20))
        
        # We need self.voice_options_map for opt_bulk_voice values
        self.voice_options_map = self.parent.get_voice_options()
        char_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "characters")
        if os.path.exists(char_dir):
            for filename in os.listdir(char_dir):
                if filename.endswith(".json"):
                    char_name = os.path.splitext(filename)[0]
                    self.voice_options_map[f"Character: {char_name}"] = f"Character: {char_name}"
        self.voice_display_list = list(self.voice_options_map.keys())
        
        ctk.CTkLabel(row_bulk, text="🔊 Bulk Voice:", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD).pack(side="left", padx=(0, 5))
        self.opt_bulk_voice = ctk.CTkOptionMenu(row_bulk, values=self.voice_display_list, height=24, width=160)
        self.opt_bulk_voice.pack(side="left", padx=(0, 5))
        if self.voice_display_list:
            self.opt_bulk_voice.set(self.voice_display_list[0])
            
        self.btn_apply_bulk_voice = ctk.CTkButton(row_bulk, text="Apply Voice", height=24, width=90, fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, font=ctk.CTkFont(size=11, weight="bold"), command=self.bulk_apply_voice)
        self.btn_apply_bulk_voice.pack(side="left")
        
        # Table frame headers
        headers_frame = ctk.CTkFrame(self, fg_color=CARD_BG, height=30)
        headers_frame.pack(fill="x", padx=20, pady=(5, 0))
        
        headers_frame.grid_columnconfigure(0, weight=0, minsize=70)   # Timestamp
        headers_frame.grid_columnconfigure(1, weight=0, minsize=110)  # Character
        headers_frame.grid_columnconfigure(2, weight=0, minsize=70)   # Gender
        headers_frame.grid_columnconfigure(3, weight=1, minsize=160)  # Original Text
        headers_frame.grid_columnconfigure(4, weight=1, minsize=160)  # Translated Text
        headers_frame.grid_columnconfigure(5, weight=0, minsize=130)  # Assigned Voice
        headers_frame.grid_columnconfigure(6, weight=0, minsize=80)   # Emotion
        headers_frame.grid_columnconfigure(7, weight=0, minsize=95)   # Confidence
        headers_frame.grid_columnconfigure(8, weight=0, minsize=65)   # Status
        headers_frame.grid_columnconfigure(9, weight=0, minsize=140)  # Actions
        
        ctk.CTkLabel(headers_frame, text="TIMESTAMP", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=0, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="CHARACTER", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=1, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="GENDER", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=2, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="ORIGINAL TEXT", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=3, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="TRANSLATED TEXT", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=4, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="VOICE", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=5, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="EMOTION", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=6, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="CONFIDENCE", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=7, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="STATUS", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=8, padx=2, pady=5, sticky="w")
        ctk.CTkLabel(headers_frame, text="ACTIONS", font=ctk.CTkFont(size=9, weight="bold"), text_color=GOLD).grid(row=0, column=9, padx=2, pady=5, sticky="w")
        
        # Scrollable rows container
        self.scroll_frame = ctk.CTkScrollableFrame(self, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.scroll_frame.pack(fill="both", expand=True, padx=20, pady=(0, 15))
        
        self.scroll_frame.grid_columnconfigure(0, weight=0, minsize=70)
        self.scroll_frame.grid_columnconfigure(1, weight=0, minsize=110)
        self.scroll_frame.grid_columnconfigure(2, weight=0, minsize=70)
        self.scroll_frame.grid_columnconfigure(3, weight=1, minsize=160)
        self.scroll_frame.grid_columnconfigure(4, weight=1, minsize=160)
        self.scroll_frame.grid_columnconfigure(5, weight=0, minsize=130)
        self.scroll_frame.grid_columnconfigure(6, weight=0, minsize=80)
        self.scroll_frame.grid_columnconfigure(7, weight=0, minsize=95)
        self.scroll_frame.grid_columnconfigure(8, weight=0, minsize=65)
        self.scroll_frame.grid_columnconfigure(9, weight=0, minsize=140)
        
        self.row_widgets = []
        self.populate_table()
        
        # Bottom Actions Row
        bottom_row = ctk.CTkFrame(self, fg_color="transparent")
        bottom_row.pack(fill="x", padx=20, pady=(5, 15))
        
        btn_close = ctk.CTkButton(bottom_row, text="Close & Apply", width=140, height=32, fg_color=GOLD, hover_color="#ffb300", text_color="black", font=ctk.CTkFont(weight="bold"), command=self.destroy)
        btn_close.pack(side="right")

    def populate_table(self):
        for w_list in self.row_widgets:
            for w in w_list:
                w.destroy()
        self.row_widgets.clear()
        self.row_widgets_map = {}
        
        search_term = self.ent_search.get().lower().strip()
        filter_speaker = self.opt_filter_spk.get()
        filter_status = self.opt_filter_status.get()
        
        def format_time_short(seconds: float) -> str:
            mins = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{mins:02d}:{secs:02d}"
            
        row_idx = 0
        for idx, seg in enumerate(self.segments):
            orig_txt = seg.get("original_text", seg["text"])
            trans_txt = seg["text"]
            spk_val = seg.get("speaker", "Default Speaker")
            status_val = seg.setdefault("status", "Pending")
            emotion_val = seg.setdefault("emotion", "Neutral")
            
            # Apply search filter
            if search_term and (search_term not in orig_txt.lower() and search_term not in trans_txt.lower()):
                continue
                
            # Apply speaker filter
            if filter_speaker != "All Speakers" and spk_val != filter_speaker:
                continue
                
            # Apply status filter
            if filter_status != "All Statuses" and status_val != filter_status:
                continue
                
            # Render Row
            # 0. Timestamp
            ts_str = f"{format_time_short(seg['start'])} - {format_time_short(seg['end'])}"
            lbl_ts = ctk.CTkLabel(self.scroll_frame, text=ts_str, font=ctk.CTkFont(size=11), text_color=TEXT_GRAY)
            lbl_ts.grid(row=row_idx, column=0, padx=5, pady=6, sticky="w")
            
            # Get profile
            prof = self.speaker_profiles.get(spk_val, {})
            gender_val = prof.get("gender", "Unknown")
            conf_percent = prof.get("confidence", 100)
            if isinstance(conf_percent, (int, float)):
                c_val = int(conf_percent * 100) if conf_percent < 1 else int(conf_percent)
            else:
                c_val = 100
            if c_val < 60:
                conf_str = "Needs Review"
                conf_color = GOLD
            else:
                conf_str = f"{c_val}%"
                conf_color = GREEN
            
            # 1. Speaker
            spk_combo = ctk.CTkComboBox(self.scroll_frame, values=self.detected_speakers, width=110, height=26, font=ctk.CTkFont(size=11))
            spk_combo.grid(row=row_idx, column=1, padx=5, pady=6, sticky="w")
            spk_combo.set(spk_val)
            
            # 2. Gender
            lbl_gender = ctk.CTkLabel(self.scroll_frame, text=gender_val, font=ctk.CTkFont(size=11), text_color=TEXT_GRAY)
            lbl_gender.grid(row=row_idx, column=2, padx=5, pady=6, sticky="w")
            
            def make_spk_change_cb(combo, index):
                def cb(val):
                    old_speaker = self.segments[index].get("speaker", "")
                    new_speaker = combo.get().strip()
                    if new_speaker:
                        self.segments[index]["speaker"] = new_speaker
                        self.segments[index]["status"] = "Edited"
                        self.row_widgets_map[index]["lbl_status"].configure(text="Edited", text_color=GOLD)
                        if new_speaker not in self.detected_speakers:
                            self.detected_speakers.append(new_speaker)
                            if self.video_path not in self.parent.detected_speakers:
                                self.parent.detected_speakers[self.video_path] = []
                            if new_speaker not in self.parent.detected_speakers[self.video_path]:
                                self.parent.detected_speakers[self.video_path].append(new_speaker)
                        
                        # Update labels
                        new_prof = self.speaker_profiles.get(new_speaker, {})
                        new_g = new_prof.get("gender", "Unknown")
                        new_c = new_prof.get("confidence", 100)
                        if isinstance(new_c, (int, float)):
                            new_c_val = int(new_c * 100) if new_c < 1 else int(new_c)
                        else:
                            new_c_val = 100
                        if new_c_val < 60:
                            new_c_str = "Needs Review"
                            new_c_color = GOLD
                        else:
                            new_c_str = f"{new_c_val}%"
                            new_c_color = GREEN
                            
                        self.row_widgets_map[index]["lbl_gender"].configure(text=new_g)
                        self.row_widgets_map[index]["lbl_conf"].configure(text=new_c_str, text_color=new_c_color)
                        
                        if old_speaker and old_speaker in self.parent.speaker_voices.get(self.video_path, {}):
                            voice = self.parent.speaker_voices[self.video_path][old_speaker]
                            if self.video_path not in self.parent.speaker_voices:
                                self.parent.speaker_voices[self.video_path] = {}
                            self.parent.speaker_voices[self.video_path][new_speaker] = voice
                            
                        self.parent.render_speaker_mapping()
                        self.parent.save_config()
                        self.update_all_assigned_voices()
                return cb
                
            spk_combo.configure(command=make_spk_change_cb(spk_combo, idx))
            
            def make_focus_out_cb(combo, index):
                def cb(event):
                    val = combo.get().strip()
                    if val and val != self.segments[index].get("speaker", ""):
                        self.segments[index]["speaker"] = val
                        self.segments[index]["status"] = "Edited"
                        self.row_widgets_map[index]["lbl_status"].configure(text="Edited", text_color=GOLD)
                        if val not in self.detected_speakers:
                            self.detected_speakers.append(val)
                            if self.video_path not in self.parent.detected_speakers:
                                self.parent.detected_speakers[self.video_path] = []
                            if val not in self.parent.detected_speakers[self.video_path]:
                                self.parent.detected_speakers[self.video_path].append(val)
                                
                        new_prof = self.speaker_profiles.get(val, {})
                        new_g = new_prof.get("gender", "Unknown")
                        new_c = new_prof.get("confidence", 100)
                        if isinstance(new_c, (int, float)):
                            new_c_val = int(new_c * 100) if new_c < 1 else int(new_c)
                        else:
                            new_c_val = 100
                        if new_c_val < 60:
                            new_c_str = "Needs Review"
                            new_c_color = GOLD
                        else:
                            new_c_str = f"{new_c_val}%"
                            new_c_color = GREEN
                            
                        self.row_widgets_map[index]["lbl_gender"].configure(text=new_g)
                        self.row_widgets_map[index]["lbl_conf"].configure(text=new_c_str, text_color=new_c_color)
                        
                        self.parent.render_speaker_mapping()
                        self.parent.save_config()
                        self.update_all_assigned_voices()
                return cb
            spk_combo.bind("<FocusOut>", make_focus_out_cb(spk_combo, idx))
            
            # 3. Original Text
            lbl_orig = ctk.CTkLabel(self.scroll_frame, text=orig_txt, font=ctk.CTkFont(size=11), text_color="white", wraplength=200, justify="left", anchor="w")
            lbl_orig.grid(row=row_idx, column=3, padx=5, pady=6, sticky="w")
            
            # 4. Translated Text
            entry_trans = ctk.CTkEntry(self.scroll_frame, width=220, height=26, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
            entry_trans.grid(row=row_idx, column=4, padx=5, pady=6, sticky="w")
            entry_trans.insert(0, trans_txt)
            
            def make_trans_change_cb(entry, index):
                def cb(event):
                    val = entry.get()
                    self.segments[index]["text"] = val
                    self.segments[index]["status"] = "Edited"
                    self.row_widgets_map[index]["lbl_status"].configure(text="Edited", text_color=GOLD)
                    if "original_text" not in self.segments[index]:
                        self.segments[index]["original_text"] = orig_txt
                    if hasattr(self.parent, "subtitle_preview_window") and self.parent.subtitle_preview_window:
                        try:
                            self.parent.subtitle_preview_window.refresh_preview()
                        except Exception:
                            pass
                return cb
            entry_trans.bind("<KeyRelease>", make_trans_change_cb(entry_trans, idx))
            
            # 5. Assigned Voice
            speaker_for_row = seg.get("speaker", "Default Speaker")
            assigned_voice = self.parent.speaker_voices.get(self.video_path, {}).get(speaker_for_row, "Use Main Config Setting")
            
            display_val = "Use Main Config Setting"
            for disp, val in self.voice_options_map.items():
                if val == assigned_voice:
                    display_val = disp
                    break
                    
            opt_voice = ctk.CTkOptionMenu(
                self.scroll_frame, 
                values=self.voice_display_list, 
                width=130, 
                height=26, 
                font=ctk.CTkFont(size=10),
                command=lambda val, s=speaker_for_row, idx_row=idx: self.on_row_voice_changed(s, val, idx_row)
            )
            opt_voice.grid(row=row_idx, column=5, padx=5, pady=6, sticky="w")
            opt_voice.set(display_val)
            
            # 6. Emotion
            opt_emotion = ctk.CTkOptionMenu(
                self.scroll_frame,
                values=["Neutral", "Happy", "Sad", "Angry", "Fear", "Excited", "Whisper", "Serious"],
                width=80,
                height=26,
                font=ctk.CTkFont(size=10),
                command=lambda val, index=idx: self.on_row_emotion_changed(index, val)
            )
            opt_emotion.grid(row=row_idx, column=6, padx=5, pady=6, sticky="w")
            opt_emotion.set(emotion_val)
            
            # 7. Confidence
            lbl_conf = ctk.CTkLabel(self.scroll_frame, text=conf_str, font=ctk.CTkFont(size=11, weight="bold"), text_color=conf_color)
            lbl_conf.grid(row=row_idx, column=7, padx=5, pady=6, sticky="w")
            
            # 8. Status Label
            lbl_status = ctk.CTkLabel(self.scroll_frame, text=status_val, font=ctk.CTkFont(size=10, weight="bold"))
            lbl_status.grid(row=row_idx, column=8, padx=5, pady=6, sticky="w")
            if status_val == "Edited":
                lbl_status.configure(text_color=GOLD)
            elif status_val == "Synthesized":
                lbl_status.configure(text_color=GREEN)
            else:
                lbl_status.configure(text_color=TEXT_GRAY)
                
            # 9. Actions (Play, Regene, Edit)
            act_frame = ctk.CTkFrame(self.scroll_frame, fg_color="transparent")
            act_frame.grid(row=row_idx, column=9, padx=5, pady=6, sticky="w")
            
            btn_play = ctk.CTkButton(
                act_frame, 
                text="▶ Play", 
                width=45, 
                height=22, 
                fg_color="transparent", 
                border_color=GOLD, 
                border_width=1, 
                text_color=GOLD, 
                font=ctk.CTkFont(size=10, weight="bold"),
                command=lambda txt=seg["text"], spk=speaker_for_row: self.preview_row_tts(txt, spk)
            )
            btn_play.pack(side="left", padx=1)
            
            btn_regene = ctk.CTkButton(
                act_frame, 
                text="🔄 Regene", 
                width=55, 
                height=22, 
                fg_color="transparent", 
                border_color=GREEN, 
                border_width=1, 
                text_color=GREEN, 
                font=ctk.CTkFont(size=10, weight="bold"),
                command=lambda index=idx, txt=seg["text"], spk=speaker_for_row: self.regenerate_line(index, txt, spk)
            )
            btn_regene.pack(side="left", padx=1)
            
            def make_edit_cb(entry, orig_t, index):
                def cb():
                    initial_t = entry.get()
                    def save_cb(new_t):
                        entry.delete(0, "end")
                        entry.insert(0, new_t)
                        self.segments[index]["text"] = new_t
                        self.segments[index]["status"] = "Edited"
                        self.row_widgets_map[index]["lbl_status"].configure(text="Edited", text_color=GOLD)
                        if "original_text" not in self.segments[index]:
                            self.segments[index]["original_text"] = orig_t
                    EditTextDialog(self, "Edit Translated Line", initial_t, save_cb)
                return cb
                
            btn_edit = ctk.CTkButton(
                act_frame, 
                text="✏ Edit", 
                width=42, 
                height=22, 
                fg_color="transparent", 
                border_color=BORDER_GRAY, 
                border_width=1, 
                text_color="white", 
                font=ctk.CTkFont(size=10),
                command=make_edit_cb(entry_trans, orig_txt, idx)
            )
            btn_edit.pack(side="left", padx=1)
            
            self.row_widgets.append([lbl_ts, spk_combo, lbl_gender, lbl_orig, entry_trans, opt_voice, opt_emotion, lbl_conf, lbl_status, act_frame])
            self.row_widgets_map[idx] = {
                "lbl_status": lbl_status,
                "opt_voice": opt_voice,
                "entry_trans": entry_trans,
                "lbl_gender": lbl_gender,
                "lbl_conf": lbl_conf
            }
            row_idx += 1

    def on_row_emotion_changed(self, index, val):
        self.segments[index]["emotion"] = val
        self.segments[index]["status"] = "Edited"
        self.row_widgets_map[index]["lbl_status"].configure(text="Edited", text_color=GOLD)

    def on_row_voice_changed(self, speaker, value, index):
        actual_path = self.voice_options_map.get(value, value)
        if self.video_path not in self.parent.speaker_voices:
            self.parent.speaker_voices[self.video_path] = {}
        self.parent.speaker_voices[self.video_path][speaker] = actual_path
        self.segments[index]["voice"] = actual_path
        self.segments[index]["status"] = "Edited"
        self.row_widgets_map[index]["lbl_status"].configure(text="Edited", text_color=GOLD)
        
        # Save to speaker_profiles.json
        if speaker in self.speaker_profiles:
            self.speaker_profiles[speaker]["assigned_tts_voice"] = actual_path
            try:
                with open(self.profiles_path, "w", encoding="utf-8") as f:
                    json.dump(self.speaker_profiles, f, indent=4)
            except Exception:
                pass
                
        self.parent.render_speaker_mapping()
        self.parent.save_config()
        self.update_all_assigned_voices()

    def regenerate_line(self, index, text, speaker):
        if not text.strip() or not any(c.isalnum() for c in text):
            return
        
        self.row_widgets_map[index]["lbl_status"].configure(text="Synthesizing...", text_color=GOLD)
        voice = self.parent.speaker_voices.get(self.video_path, {}).get(speaker, "Use Main Config Setting")
        
        def run():
            try:
                import asyncio
                import edge_tts
                
                base_dir = os.path.dirname(os.path.abspath(__file__))
                temp_dir = os.path.join(base_dir, "temp")
                os.makedirs(temp_dir, exist_ok=True)
                mp3_path = os.path.join(temp_dir, "preview.mp3")
                wav_path = os.path.join(temp_dir, "preview.wav")
                
                try:
                    import winsound
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass
                
                rate = self.parent.config.get("tts_rate", "0% (Normal)").replace(" (Normal)", "").strip()
                pitch = self.parent.config.get("tts_pitch", "0Hz (Normal)").replace(" (Normal)", "").strip()
                volume = self.parent.config.get("tts_volume", "0% (Normal)").replace(" (Normal)", "").strip()
                
                current_voice = voice
                if isinstance(current_voice, str) and current_voice.startswith("Character: "):
                    char_name = current_voice.split("Character: ")[1]
                    char_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "characters")
                    char_path = os.path.join(char_dir, f"{char_name}.json")
                    if os.path.exists(char_path):
                        try:
                            with open(char_path, "r", encoding="utf-8") as cf:
                                char_data = json.load(cf)
                            current_voice = char_data.get("voice", "")
                            rate = char_data.get("speed", rate)
                            pitch = char_data.get("pitch", pitch)
                            volume = char_data.get("volume", volume)
                        except Exception:
                            pass
                
                if not (rate.startswith("+") or rate.startswith("-")):
                    rate = "+" + rate
                if not (pitch.startswith("+") or pitch.startswith("-")):
                    pitch = "+" + pitch
                if not (volume.startswith("+") or volume.startswith("-")):
                    volume = "+" + volume
                
                resolved_voice = current_voice
                if resolved_voice == "Use Main Config Setting" or resolved_voice == "Auto Detected Gender" or not resolved_voice:
                    target_lang = self.parent.language_menu.get()
                    lang_voices = LANGUAGES_AND_VOICES.get(target_lang, {})
                    resolved_voice = lang_voices.get("Male", "en-US-GuyNeural")
                
                if resolved_voice.lower().endswith(".wav") or resolved_voice.lower().endswith(".pth") or "\\" in resolved_voice or "/" in resolved_voice:
                    target_lang = self.parent.language_menu.get()
                    lang_voices = LANGUAGES_AND_VOICES.get(target_lang, {})
                    resolved_voice = lang_voices.get("Male", "en-US-GuyNeural")
                
                communicate = edge_tts.Communicate(
                    text, 
                    resolved_voice,
                    rate=rate,
                    pitch=pitch,
                    volume=volume
                )
                asyncio.run(communicate.save(mp3_path))
                
                ffmpeg_path = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
                cmd = [ffmpeg_path, "-y", "-i", mp3_path, wav_path]
                process_manager.run_ffmpeg(cmd, log_callback=self.parent.write_log)
                
                import winsound
                winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                
                self.segments[index]["status"] = "Synthesized"
                self.after(0, lambda: self.row_widgets_map[index]["lbl_status"].configure(text="Synthesized", text_color=GREEN))
            except Exception as e:
                self.parent.write_log(f"[REGEN ERROR] Failed to regenerate line: {e}")
                self.segments[index]["status"] = "Error"
                self.after(0, lambda: self.row_widgets_map[index]["lbl_status"].configure(text="Error", text_color=RED))
                
        import threading
        threading.Thread(target=run, daemon=True).start()

    def bulk_replace_text(self):
        find_txt = self.ent_find.get()
        replace_txt = self.ent_replace.get()
        if not find_txt:
            return
        
        search_term = self.ent_search.get().lower().strip()
        filter_speaker = self.opt_filter_spk.get()
        filter_status = self.opt_filter_status.get()
        
        count = 0
        for seg in self.segments:
            orig_txt = seg.get("original_text", seg["text"])
            trans_txt = seg["text"]
            spk_val = seg.get("speaker", "Default Speaker")
            status_val = seg.get("status", "Pending")
            
            if search_term and (search_term not in orig_txt.lower() and search_term not in trans_txt.lower()):
                continue
            if filter_speaker != "All Speakers" and spk_val != filter_speaker:
                continue
            if filter_status != "All Statuses" and status_val != filter_status:
                continue
                
            if find_txt in seg["text"]:
                seg["text"] = seg["text"].replace(find_txt, replace_txt)
                seg["status"] = "Edited"
                count += 1
                
        self.parent.write_log(f"[BULK EDIT] Replaced '{find_txt}' with '{replace_txt}' in {count} line(s).")
        self.populate_table()

    def bulk_apply_voice(self):
        selected_disp = self.opt_bulk_voice.get()
        voice_val = self.voice_options_map.get(selected_disp, selected_disp)
        
        search_term = self.ent_search.get().lower().strip()
        filter_speaker = self.opt_filter_spk.get()
        filter_status = self.opt_filter_status.get()
        
        count = 0
        for seg in self.segments:
            orig_txt = seg.get("original_text", seg["text"])
            trans_txt = seg["text"]
            spk_val = seg.get("speaker", "Default Speaker")
            status_val = seg.get("status", "Pending")
            
            if search_term and (search_term not in orig_txt.lower() and search_term not in trans_txt.lower()):
                continue
            if filter_speaker != "All Speakers" and spk_val != filter_speaker:
                continue
            if filter_status != "All Statuses" and status_val != filter_status:
                continue
                
            if self.video_path not in self.parent.speaker_voices:
                self.parent.speaker_voices[self.video_path] = {}
            self.parent.speaker_voices[self.video_path][spk_val] = voice_val
            seg["voice"] = voice_val
            seg["status"] = "Edited"
            
            # Update speaker profile
            if spk_val in self.speaker_profiles:
                self.speaker_profiles[spk_val]["assigned_tts_voice"] = voice_val
            count += 1
            
        # Save profiles
        try:
            with open(self.profiles_path, "w", encoding="utf-8") as f:
                json.dump(self.speaker_profiles, f, indent=4)
        except Exception:
            pass
            
        self.parent.render_speaker_mapping()
        self.parent.save_config()
        self.parent.write_log(f"[BULK EDIT] Applied voice to {count} matching line(s).")
        self.populate_table()

    def update_all_assigned_voices(self):
        for idx, seg in enumerate(self.segments):
            if idx not in self.row_widgets_map:
                continue
            speaker_for_row = seg.get("speaker", "Default Speaker")
            assigned_voice = self.parent.speaker_voices.get(self.video_path, {}).get(speaker_for_row, "Use Main Config Setting")
            
            display_val = "Use Main Config Setting"
            for disp, val in self.voice_options_map.items():
                if val == assigned_voice:
                    display_val = disp
                    break
            
            opt_menu = self.row_widgets_map[idx]["opt_voice"]
            opt_menu.set(display_val)
            
    def preview_row_tts(self, text, speaker):
        if not text.strip() or not any(c.isalnum() for c in text):
            self.parent.write_log("      [INFO] Line has no speakable content, skipping preview.")
            return
            
        voice = self.parent.speaker_voices.get(self.video_path, {}).get(speaker, "Use Main Config Setting")
        self.preview_line_tts(text, voice)
        
    def preview_line_tts(self, text, voice):
        self.parent.preview_line_tts(text, voice)

class AutoDubberApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Configure Window
        self.title("AZT Auto Dubber")
        self.geometry("1100x780")
        self.configure(fg_color=DARK_BG)
        
        # Set Window Icon
        try:
            base_dir_app = os.path.dirname(os.path.abspath(__file__))
            icon_path = os.path.join(base_dir_app, "azt.ico")
            if not os.path.exists(icon_path):
                icon_path = os.path.join(base_dir_app, "icon.ico")
            if os.path.exists(icon_path):
                self.iconbitmap(icon_path)
        except Exception:
            pass
        
        # Create standard folders
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for folder in ["voices", "characters", "projects"]:
            os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

        # App states
        self.queue = []  # List of dicts representing processing files
        self.processing = False
        self.current_engine_thread = None
        self.custom_output_folder_path = ""
        self.detected_speakers = {}
        self.speaker_voices = {}
        self.translated_cache = {}
        self.selected_video_path = ""
        self.current_queue_filter = "All"
        
        self.load_config()
        self.load_character_memory()
        self.load_translation_memory()
        # Restore custom output folder path from config
        saved_out = self.config.get("custom_output_folder_path", "")
        if saved_out and os.path.exists(saved_out):
            self.custom_output_folder_path = saved_out
        self.watermark_path = self.config.get("watermark_path", "")
        self.watermark_position = self.config.get("watermark_position", "Top Right")
        self.watermark_scale = self.config.get("watermark_scale", 15)
        self.watermark_opacity = self.config.get("watermark_opacity", 35)
        self.create_widgets()
        
        self.animation_frame = 0
        self.update_animations()
        
        # Check for autosave recovery
        self.after(500, self.check_autosave_recovery)
        # Start health check loop
        self.after(100, self.run_health_loop)
        
    def load_config(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    self.config = json.load(f)
                for k, v in DEFAULT_CONFIG.items():
                    if k not in self.config:
                        self.config[k] = v
            except Exception:
                self.config = DEFAULT_CONFIG.copy()
        else:
            self.config = DEFAULT_CONFIG.copy()

    def save_config(self):
        # Guard: only save from widgets that have already been created
        if not hasattr(self, "model_menu"):
            return

        def get_widget_val(widget, attr="get", args=None):
            try:
                if widget and hasattr(widget, "winfo_exists") and widget.winfo_exists():
                    func = getattr(widget, attr)
                    if args:
                        return func(*args)
                    return func()
            except Exception:
                pass
            return None

        def get_var_val(var):
            try:
                if var and hasattr(var, "get"):
                    return var.get()
            except Exception:
                pass
            return None

        # Helper to update config key if widget/var is valid
        def update_cfg(key, widget, attr="get", args=None):
            val = get_widget_val(widget, attr, args)
            if val is not None:
                self.config[key] = val

        def update_cfg_var(key, var):
            val = get_var_val(var)
            if val is not None:
                self.config[key] = val

        update_cfg("model", getattr(self, "model_menu", None))
        update_cfg("translation_mode", getattr(self, "trans_mode_menu", None))
        update_cfg("encoder", getattr(self, "encoder_menu", None))
        
        if hasattr(self, "dest_mode_var"):
            dest_mode = get_var_val(self.dest_mode_var)
            if dest_mode is not None:
                self.config["output_mode"] = "Custom Output Folder"
                
        update_cfg("threads", getattr(self, "threads_menu", None))
        update_cfg("voice", getattr(self, "voice_menu", None))
        update_cfg("target_language", getattr(self, "language_menu", None))
        # Translation style
        if hasattr(self, "translation_style_var"):
            try:
                self.config["translation_style"] = self.translation_style_var.get()
            except Exception:
                pass

        # Convert API keys text area back to list and save
        api_keys_widget = getattr(self, "api_keys_text", None)
        if api_keys_widget:
            raw_keys_str = get_widget_val(api_keys_widget, "get", ["1.0", "end"])
            if raw_keys_str is not None:
                raw_keys = raw_keys_str.strip().splitlines()
                self.config["gemini_pool"] = [k.strip() for k in raw_keys if k.strip()]
                if self.config["gemini_pool"]:
                    self.config["last_used_key"] = self.config["gemini_pool"][0]

        update_cfg_var("mix_drums", getattr(self, "mix_drums_var", None))
        update_cfg_var("mix_bass", getattr(self, "mix_bass_var", None))
        update_cfg_var("mix_other", getattr(self, "mix_melody_var", None))
        update_cfg_var("generate_srt", getattr(self, "generate_srt_var", None))
        update_cfg_var("generate_vtt", getattr(self, "generate_vtt_var", None))
        update_cfg_var("generate_ass", getattr(self, "generate_ass_var", None))
        update_cfg_var("subtitle_only", getattr(self, "subtitle_only_var", None))
        update_cfg_var("burn_subtitles", getattr(self, "burn_subtitles_var", None))
        update_cfg_var("video_only", getattr(self, "video_only_var", None))
        update_cfg_var("text_overlay_enabled", getattr(self, "text_overlay_enabled_var", None))


        update_cfg("tts_rate", getattr(self, "tts_rate_menu", None))
        update_cfg("tts_pitch", getattr(self, "tts_pitch_menu", None))
        update_cfg("voice_priority", getattr(self, "voice_priority_menu", None))
        update_cfg("bg_audio_mode", getattr(self, "bg_audio_mode_menu", None))
        if hasattr(self, "bg_volume_slider"):
            self.config["bg_audio_volume"] = f"{int(self.bg_volume_slider.get())}%"
        update_cfg("tts_engine", getattr(self, "tts_engine_menu", None))
        update_cfg_var("source_voice_match_enabled", getattr(self, "source_voice_match_var", None))
        update_cfg("demucs_model", getattr(self, "demucs_model_menu", None))

        if hasattr(self, "entry_elevenlabs_key"):
            val = get_widget_val(self.entry_elevenlabs_key)
            if val is not None:
                self.config["elevenlabs_api_key"] = val.strip()

        if hasattr(self, "entry_elevenlabs_voice_id"):
            val = get_widget_val(self.entry_elevenlabs_voice_id)
            if val is not None:
                self.config["elevenlabs_voice_id"] = val.strip()

        update_cfg_var("clone_voice_enabled", getattr(self, "clone_voice_enabled_var", None))
        if hasattr(self, "clone_voice_wav_path"):
            self.config["clone_voice_wav"] = self.clone_voice_wav_path

        if hasattr(self, "clone_voice_transcript_entry"):
            val = get_widget_val(self.clone_voice_transcript_entry)
            if val is not None:
                self.config["clone_voice_transcript"] = val.strip()

        if hasattr(self, "lora_weights_path"):
            self.config["lora_weights_path"] = self.lora_weights_path

        if hasattr(self, "voxcpm_desc_entry"):
            val = get_widget_val(self.voxcpm_desc_entry)
            if val is not None:
                self.config["voxcpm_voice_description"] = val.strip()

        if hasattr(self, "voxcpm_cfg_slider"):
            self.config["voxcpm_cfg_value"] = float(self.voxcpm_cfg_slider.get())

        if hasattr(self, "voxcpm_steps_slider"):
            self.config["voxcpm_inference_timesteps"] = int(self.voxcpm_steps_slider.get())

        update_cfg_var("voxcpm2_optional", getattr(self, "voxcpm2_optional_var", None))
        update_cfg_var("watermark_enabled", getattr(self, "watermark_enabled_var", None))
        if hasattr(self, "watermark_path"):
            self.config["watermark_path"] = self.watermark_path

        if hasattr(self, "watermark_pos_menu"):
            pos_val = get_widget_val(self.watermark_pos_menu)
            if pos_val is not None:
                self.watermark_position = pos_val
                self.config["watermark_position"] = self.watermark_position

        if hasattr(self, "size_slider"):
            scale_val = get_widget_val(self.size_slider)
            if scale_val is not None:
                self.watermark_scale = int(scale_val)
                self.config["watermark_scale"] = self.watermark_scale

        if hasattr(self, "opacity_slider"):
            opacity_val = get_widget_val(self.opacity_slider)
            if opacity_val is not None:
                self.watermark_opacity = int(opacity_val)
                self.config["watermark_opacity"] = self.watermark_opacity

        try:
            with open(CONFIG_FILE, "w") as f:
                json.dump(self.config, f, indent=4)
        except Exception as e:
            print(f"Failed to save config: {e}")

    def create_widgets(self):
        # MAIN GRID LAYOUT
        self.grid_columnconfigure(0, weight=6, minsize=650)  # Left section
        self.grid_columnconfigure(1, weight=4, minsize=400)  # Right section
        self.grid_rowconfigure(0, weight=1)
        
        # =====================================================================
        # LEFT COLUMN
        # =====================================================================
        self.left_panel = ctk.CTkFrame(self, fg_color=DARK_BG)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=15, pady=15)
        
        self.left_panel.rowconfigure(0, weight=6) # Queue
        self.left_panel.rowconfigure(1, weight=3) # Logs
        self.health_badges = {}
        self.left_panel.columnconfigure(0, weight=1)
        
        # ------------------ VIDEO QUEUE FRAME ------------------
        self.queue_frame = ctk.CTkFrame(self.left_panel, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.queue_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 5))
        
        # Queue Header
        self.queue_header_frame = ctk.CTkFrame(self.queue_frame, fg_color="transparent")
        self.queue_header_frame.pack(fill="x", padx=15, pady=(15, 5))
        
        self.queue_title = ctk.CTkLabel(self.queue_header_frame, text="VIDEO QUEUE", font=ctk.CTkFont(size=14, weight="bold"), text_color=GOLD)
        self.queue_title.pack(side="left")
        
        self.lbl_queue_duration = ctk.CTkLabel(self.queue_header_frame, text="", font=ctk.CTkFont(size=11, weight="bold"), text_color=TEXT_GRAY)
        self.lbl_queue_duration.pack(side="left", padx=10)
        
        # Queue top action buttons
        self.btn_clear_all = ctk.CTkButton(self.queue_header_frame, text="Clear All", width=65, height=24, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, font=ctk.CTkFont(size=11), text_color="white", command=self.clear_all_queue)
        self.btn_clear_all.pack(side="right", padx=3)
        self.btn_remove_completed = ctk.CTkButton(self.queue_header_frame, text="Remove Completed", height=24, fg_color=GREEN, hover_color="#2e7d32", font=ctk.CTkFont(size=11, weight="bold"), text_color="white", command=self.remove_completed)
        self.btn_remove_completed.pack(side="right", padx=3)
        self.btn_retry_errors = ctk.CTkButton(self.queue_header_frame, text="Retry Errors", height=24, fg_color="transparent", border_color=RED, border_width=1, font=ctk.CTkFont(size=11), text_color=RED, command=self.retry_errors)
        self.btn_retry_errors.pack(side="right", padx=3)
        self.btn_reset_cancelled = ctk.CTkButton(self.queue_header_frame, text="Reset Cancelled", height=24, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, font=ctk.CTkFont(size=11), text_color="white", command=self.reset_cancelled)
        self.btn_reset_cancelled.pack(side="right", padx=3)
        self.btn_add_folder = ctk.CTkButton(self.queue_header_frame, text="+ Add Folder", height=24, fg_color="transparent", border_color=GOLD, border_width=1, font=ctk.CTkFont(size=11), text_color=GOLD, command=self.add_folder_to_queue)
        self.btn_add_folder.pack(side="right", padx=3)
        self.btn_add_drop = ctk.CTkButton(self.queue_header_frame, text="+ Add / Drop", height=24, fg_color="transparent", border_color=GOLD, border_width=1, font=ctk.CTkFont(size=11), text_color=GOLD, command=self.add_files_to_queue)
        self.btn_add_drop.pack(side="right", padx=3)
        self.btn_split_videos = ctk.CTkButton(
            self.queue_header_frame, text="✂️ Split Videos", height=24,
            fg_color="transparent", border_color="#38bdf8", border_width=1,
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#38bdf8",
            command=self.open_split_videos
        )
        self.btn_split_videos.pack(side="right", padx=3)
        
        # Queue Table Headers Labels
        self.table_headers_frame = ctk.CTkFrame(self.queue_frame, fg_color="transparent")
        self.table_headers_frame.pack(fill="x", padx=15, pady=5)
        
        # Checkbox column spacer header
        ctk.CTkLabel(self.table_headers_frame, text="", width=45).pack(side="left")
        
        headers = [("✔ NAME", 130), ("LANGUAGES", 130), ("DURATION", 70), ("STEP", 130), ("PROGRESS", 120), ("STATUS", 80)]
        for text, width in headers:
            frm = __import__('customtkinter').CTkFrame(self.table_headers_frame, width=width, height=20, fg_color="transparent")
            frm.pack_propagate(False)
            frm.pack(side="left", padx=5)
            lbl = __import__('customtkinter').CTkLabel(frm, text=text, font=__import__('customtkinter').CTkFont(size=11, weight="bold"), text_color=GOLD, anchor="w")
            lbl.pack(side="left", fill="both", expand=True)
            
        # Queue List Container (Scrollable Frame)
        self.queue_list_frame = ctk.CTkScrollableFrame(self.queue_frame, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.queue_list_frame.pack(fill="both", expand=True, padx=15, pady=5)
        
        # Bottom Stats panel
        self.stats_frame = ctk.CTkFrame(self.queue_frame, fg_color="transparent")
        self.stats_frame.pack(fill="x", padx=15, pady=(5, 15))
        
        ctk.CTkLabel(self.stats_frame, text="Filters:", text_color=TEXT_GRAY, font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 5))
        
        self.filter_buttons = {}
        filters_list = ["All", "Queued", "Processing", "Completed", "Error"]
        
        for name in filters_list:
            btn = ctk.CTkButton(
                self.stats_frame, 
                text=name, 
                width=65, 
                height=20, 
                font=ctk.CTkFont(size=10, weight="bold" if name == "All" else "normal"),
                fg_color=GOLD if name == "All" else "transparent",
                border_color=GOLD if name == "All" else BORDER_GRAY,
                border_width=1,
                text_color="black" if name == "All" else "white",
                command=lambda n=name: self.filter_queue(n)
            )
            btn.pack(side="left", padx=2)
            self.filter_buttons[name] = btn
        
        self.lbl_total_stat = ctk.CTkLabel(self.stats_frame, text="TOTAL : 0", fg_color="transparent", text_color=GOLD, font=ctk.CTkFont(size=11, weight="bold"), width=70, height=20)
        self.lbl_total_stat.pack(side="right", padx=3)
        
        self.lbl_completed_stat = ctk.CTkLabel(self.stats_frame, text="COMPLETED : 0", fg_color="transparent", text_color=GREEN, font=ctk.CTkFont(size=11, weight="bold"), width=100, height=20)
        self.lbl_completed_stat.pack(side="right", padx=3)
        
        self.lbl_error_stat = ctk.CTkLabel(self.stats_frame, text="ERROR : 0", fg_color="transparent", text_color=RED, font=ctk.CTkFont(size=11, weight="bold"), width=80, height=20)
        self.lbl_error_stat.pack(side="right", padx=3)
        

            
        # ------------------ TELEMETRY LOGS FRAME ------------------
        self.logs_frame = ctk.CTkFrame(self.left_panel, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.logs_frame.grid(row=1, column=0, sticky="nsew", pady=(5, 0))
        
        self.logs_title = ctk.CTkLabel(self.logs_frame, text="ENGINE TELEMETRY LOGS", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        self.logs_title.pack(anchor="w", padx=15, pady=(10, 2))
        
        # Log Controls Bar
        self.log_controls_frame = ctk.CTkFrame(self.logs_frame, fg_color="transparent")
        self.log_controls_frame.pack(fill="x", padx=15, pady=(2, 5))
        
        self.log_search_entry = ctk.CTkEntry(self.log_controls_frame, placeholder_text="Search logs...", width=150, height=22, font=ctk.CTkFont(size=10))
        self.log_search_entry.pack(side="left")
        self.log_search_entry.bind("<KeyRelease>", self.search_logs)
        
        btn_copy_err = ctk.CTkButton(
            self.log_controls_frame, 
            text="📋 Copy Last Error", 
            width=110, 
            height=22, 
            font=ctk.CTkFont(size=10),
            command=self.copy_last_error_log
        )
        btn_copy_err.pack(side="right", padx=2)
        
        btn_export_logs = ctk.CTkButton(
            self.log_controls_frame, 
            text="💾 Export Logs", 
            width=90, 
            height=22, 
            font=ctk.CTkFont(size=10),
            command=self.export_logs_to_file
        )
        btn_export_logs.pack(side="right", padx=2)
        
        self.log_text = ctk.CTkTextbox(self.logs_frame, fg_color=DARK_BG, text_color="#00FF00", border_color=BORDER_GRAY, border_width=1, font=ctk.CTkFont(family="Consolas", size=11))
        self.log_text.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        self.log_text.insert("end", "[SUCCESS] V3.1 SYSTEM INITIALIZED. READY TO PROCESS.\n")
        
        # Configure color tags
        self.log_text.tag_config("success_log", foreground="#388E3C") # Green
        self.log_text.tag_config("warning_log", foreground="#FFC107") # Yellow/Gold
        self.log_text.tag_config("error_log", foreground="#D32F2F")   # Red
        self.log_text.tag_config("system_log", foreground="#00BCD4")  # Cyan
        
        self.log_text.configure(state="disabled")
        
        # =====================================================================
        # RIGHT COLUMN
        # =====================================================================
        self.right_panel = ctk.CTkFrame(self, fg_color=DARK_BG)
        self.right_panel.grid(row=0, column=1, sticky="nsew", padx=15, pady=15)
        self.right_panel.columnconfigure(0, weight=1)
        
        # ------------------ TITLE & EXPIRE FRAME ------------------
        self.title_bar = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        self.title_bar.pack(fill="x", pady=(0, 10))
        
        # Application title
        self.app_title_lbl = ctk.CTkLabel(self.title_bar, text="🎦 AZT Auto Dubber", font=ctk.CTkFont(size=18, weight="bold"), text_color=GOLD)
        self.app_title_lbl.pack(side="left")
        
        # Expiry status indicator
        self.expiry_frame = ctk.CTkFrame(self.title_bar, fg_color="transparent")
        self.expiry_frame.pack(side="right")
        self.admin_lbl = ctk.CTkLabel(self.expiry_frame, text="ADMINS", font=ctk.CTkFont(size=12, weight="bold"), text_color="white")
        self.admin_lbl.pack(anchor="e")
        self.time_left_lbl = ctk.CTkLabel(self.expiry_frame, text="LIFETIME ACTIVE", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD)
        self.time_left_lbl.pack(anchor="e")
        
        # ------------------ QUICK START PANEL ------------------
        self.quick_start_frame = ctk.CTkFrame(self.right_panel, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.quick_start_frame.pack(fill="x", pady=5)
        
        lbl_qs_title = ctk.CTkLabel(self.quick_start_frame, text="⚡ QUICK START MODE", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        lbl_qs_title.pack(anchor="w", padx=15, pady=(10, 5))
        
        btn_quick_start = ctk.CTkButton(
            self.quick_start_frame, 
            text="⚡ Translate & Dub (One-Click)", 
            height=32, 
            fg_color=GOLD, 
            text_color="black", 
            font=ctk.CTkFont(weight="bold"), 
            command=self.quick_start_action
        )
        btn_quick_start.pack(fill="x", padx=15, pady=(5, 10))
        
        # ------------------ 1. GOOGLE API MANAGER ------------------
        self.api_frame = ctk.CTkFrame(self.right_panel, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.api_frame.pack(fill="x", pady=5)
        
        self.api_title = ctk.CTkLabel(self.api_frame, text="1. GOOGLE API MANAGER", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        self.api_title.pack(anchor="w", padx=15, pady=(10, 5))
        

        
        # API Keys Pool Entry
        ctk.CTkLabel(self.api_frame, text="Gemini API Key Pool (One key per line):", text_color=TEXT_GRAY, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=15, pady=(5, 2))
        self.api_keys_text = ctk.CTkTextbox(self.api_frame, height=70, fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.api_keys_text.pack(fill="x", padx=15, pady=5)
        if self.config["gemini_pool"]:
            self.api_keys_text.insert("1.0", "\n".join(self.config["gemini_pool"]))
        self.api_keys_text.bind("<KeyRelease>", self.on_api_keys_changed)
        self.api_keys_text.bind("<FocusOut>", lambda e: (self.on_api_keys_changed(), self.save_config()))
            
        # Buttons Row
        self.api_btns_row = ctk.CTkFrame(self.api_frame, fg_color="transparent")
        self.api_btns_row.pack(fill="x", padx=15, pady=(5, 10))
        self.btn_verify_api = ctk.CTkButton(self.api_btns_row, text="Verify API", width=90, height=28, fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, command=self.verify_keys_pool)
        self.btn_verify_api.pack(side="left")
        self.btn_save_system = ctk.CTkButton(self.api_btns_row, text="Save System Settings", height=28, fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, command=self.save_settings_action)
        self.btn_save_system.pack(side="right")
        
        # Status row
        self.api_status_row = ctk.CTkFrame(self.api_frame, fg_color="transparent")
        self.api_status_row.pack(fill="x", padx=15, pady=(0, 12))
        
        self.api_status_lbl = ctk.CTkLabel(self.api_status_row, text="● Pool Status: 1 Keys Loaded", text_color=GREEN, font=ctk.CTkFont(size=11, weight="bold"))
        self.api_status_lbl.pack(side="left")
        self.btn_manage_keys = ctk.CTkButton(self.api_status_row, text="⚙ Manage Keys", width=95, height=24, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, text_color="white", font=ctk.CTkFont(size=10), command=self.open_manage_keys)
        self.btn_manage_keys.pack(side="right")
        
        # ------------------ 2. OUTPUT DESTINATION ------------------
        self.dest_frame = ctk.CTkFrame(self.right_panel, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        self.dest_frame.pack(fill="x", pady=5)
        
        self.dest_title = ctk.CTkLabel(self.dest_frame, text="2. OUTPUT DESTINATION", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        self.dest_title.pack(anchor="w", padx=15, pady=(10, 5))
        
        self.dest_mode_var = ctk.StringVar(value="custom")
        self.radio_dest_custom = ctk.CTkRadioButton(self.dest_frame, text="Custom Output Folder", variable=self.dest_mode_var, value="custom", text_color="white", command=self.select_custom_output)
        self.radio_dest_custom.pack(anchor="w", padx=15, pady=3)
        
        saved_path = self.custom_output_folder_path
        path_disp = f"Path: {saved_path}" if saved_path else "Path: Not Selected"
        path_col  = "white" if saved_path else TEXT_GRAY
        self.dest_path_lbl = ctk.CTkLabel(self.dest_frame, text=path_disp, text_color=path_col, font=ctk.CTkFont(size=11), anchor="w")
        self.dest_path_lbl.pack(fill="x", padx=15, pady=(2, 10))
        
        # ------------------ 3. ENGINE CONFIGURATION ------------------
        self.engine_frame = ctk.CTkScrollableFrame(self.right_panel, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1, height=220)
        self.engine_frame.pack(fill="both", expand=True, pady=5)
        
        self.engine_title = ctk.CTkLabel(self.engine_frame, text="3. ENGINE CONFIGURATION", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        self.engine_title.pack(anchor="w", padx=15, pady=(5, 5))
        
        # Dropdowns
        self.model_menu = ctk.CTkOptionMenu(
            self.engine_frame,
            values=["Gemini 3.5 Flash Lite", "Gemini 3.6 Flash", "Gemini 3.1 Flash Lite"],
            width=300,
        )
        self.model_menu.pack(fill="x", padx=15, pady=4)
        self.model_menu.set(self.config["model"])
        
        self.trans_mode_menu = ctk.CTkOptionMenu(self.engine_frame, values=["Concise Translation (-20%)", "Standard Translation"], width=300)
        self.trans_mode_menu.pack(fill="x", padx=15, pady=4)
        self.trans_mode_menu.set(self.config["translation_mode"])
        
        self.language_menu = ctk.CTkOptionMenu(self.engine_frame, values=list(LANGUAGES_AND_VOICES.keys()), width=300)
        self.language_menu.pack(fill="x", padx=15, pady=4)
        self.language_menu.set(self.config["target_language"])

        # ── Translation Style Selector ────────────────────────────────────────
        style_row = ctk.CTkFrame(self.engine_frame, fg_color="transparent")
        style_row.pack(fill="x", padx=15, pady=(2, 0))
        ctk.CTkLabel(style_row, text="Translation Style:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self.translation_style_var = ctk.StringVar(value=self.config.get("translation_style", "Modern"))
        self.style_selector = ctk.CTkSegmentedButton(
            style_row,
            values=["Literal", "Natural", "Modern", "Youth/Trend", "Formal", "Cinematic"],
            variable=self.translation_style_var,
            command=lambda _=None: self.save_config(),
            font=ctk.CTkFont(size=10),
            height=24,
        )
        self.style_selector.pack(side="left", fill="x", expand=True, padx=(6, 0))

        # ── Relationship Glossary Button ───────────────────────────────────────
        glossary_row = ctk.CTkFrame(self.engine_frame, fg_color="transparent")
        glossary_row.pack(fill="x", padx=15, pady=(2, 6))
        ctk.CTkLabel(glossary_row, text="Relationship Glossary:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self._glossary_count_label = ctk.CTkLabel(glossary_row, text=f"{len(self.config.get('relationship_glossary', {}))} entries", font=ctk.CTkFont(size=11), text_color="#aaaaaa", anchor="w")
        self._glossary_count_label.pack(side="left", padx=6)
        ctk.CTkButton(glossary_row, text="Edit", width=60, height=22, font=ctk.CTkFont(size=11), command=self.open_glossary_editor).pack(side="right")
        
        # TTS Engine dropdown
        self.tts_engine_menu = ctk.CTkOptionMenu(
            self.engine_frame, 
            values=["Edge-TTS", "VoxCPM2 Local", "ElevenLabs"],
            width=300,
            command=self.toggle_clone_widgets
        )
        self.tts_engine_menu.pack(fill="x", padx=15, pady=6)

        self.source_voice_match_var = ctk.BooleanVar(
            value=self.config.get("source_voice_match_enabled", True)
        )
        self.cb_source_voice_match = ctk.CTkCheckBox(
            self.engine_frame,
            text="Match every dubbed speaker to the original voice (VoxCPM)",
            variable=self.source_voice_match_var,
            text_color="white",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.on_source_voice_match_changed,
        )
        self.cb_source_voice_match.pack(anchor="w", padx=15, pady=(0, 6))
        
        # Load and map old config keys
        engine_val = self.config.get("tts_engine", "Edge-TTS")
        if "Edge-TTS" in engine_val:
            engine_val = "Edge-TTS"
        elif "VoxCPM2" in engine_val or "voxcpm" in engine_val.lower():
            engine_val = "VoxCPM2 Local"
        elif "ElevenLabs" in engine_val or "eleven" in engine_val.lower():
            engine_val = "ElevenLabs"
        if self.source_voice_match_var.get():
            engine_val = "VoxCPM2 Local"
        self.tts_engine_menu.set(engine_val)

        # VoxCPM2 Local Configuration Frame
        self.voxcpm2_local_frame = ctk.CTkFrame(self.engine_frame, fg_color="transparent")

        # Pro VO profile picker
        profile_row = ctk.CTkFrame(self.voxcpm2_local_frame, fg_color="transparent")
        profile_row.pack(fill="x", pady=2)
        ctk.CTkLabel(profile_row, text="Pro VO Profile:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self.voice_profile_menu = ctk.CTkOptionMenu(
            profile_row, values=["(none)"], width=160,
            command=self.on_voice_profile_selected
        )
        self.voice_profile_menu.pack(side="left", padx=(0, 6))
        self.btn_import_pro_vo = ctk.CTkButton(
            profile_row, text="🎙️ Import Pro VO", width=130, height=24,
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color="#1a3a2a", hover_color="#059669", text_color="#6ee7b7",
            command=self.open_pro_vo_import
        )
        self.btn_import_pro_vo.pack(side="left")

        self.clone_voice_enabled_var = ctk.BooleanVar(value=self.config.get("clone_voice_enabled", False))
        self.cb_clone_voice = ctk.CTkCheckBox(
            self.voxcpm2_local_frame,
            text="Enable Voice Cloning (Pro VO / reference wav)",
            variable=self.clone_voice_enabled_var,
            text_color="white", font=ctk.CTkFont(size=11),
            command=self.save_config
        )
        self.cb_clone_voice.pack(anchor="w", pady=(4, 2))
        
        # 1. Reference Audio Row
        ref_audio_row = ctk.CTkFrame(self.voxcpm2_local_frame, fg_color="transparent")
        ref_audio_row.pack(fill="x", pady=2)
        self.btn_select_ref_wav = ctk.CTkButton(ref_audio_row, text="Select Reference Audio (.wav)", width=170, height=24, font=ctk.CTkFont(size=10), command=self.select_ref_audio)
        self.btn_select_ref_wav.pack(side="left")
        
        self.clone_voice_wav_path = self.config.get("clone_voice_wav", "")
        display_path = truncate_path(self.clone_voice_wav_path) if self.clone_voice_wav_path else "No file selected"
        self.lbl_ref_wav_path = ctk.CTkLabel(ref_audio_row, text=display_path, font=ctk.CTkFont(size=10), text_color=TEXT_GRAY, anchor="w")
        self.lbl_ref_wav_path.pack(side="left", padx=10, fill="x", expand=True)

        self.lbl_voice_quality = ctk.CTkLabel(self.voxcpm2_local_frame, text="", font=ctk.CTkFont(size=10, slant="italic"), text_color=TEXT_GRAY, anchor="w")
        self.lbl_voice_quality.pack(fill="x", pady=(1, 3))

        # 2. Reference Transcript Row
        ref_transcript_row = ctk.CTkFrame(self.voxcpm2_local_frame, fg_color="transparent")
        ref_transcript_row.pack(fill="x", pady=2)
        ctk.CTkLabel(ref_transcript_row, text="Ref Transcript:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self.clone_voice_transcript_entry = ctk.CTkEntry(ref_transcript_row, height=24, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.clone_voice_transcript_entry.pack(side="left", fill="x", expand=True)
        self.clone_voice_transcript_entry.insert(0, self.config.get("clone_voice_transcript", ""))

        # 3. Voice Description Row
        desc_row = ctk.CTkFrame(self.voxcpm2_local_frame, fg_color="transparent")
        desc_row.pack(fill="x", pady=2)
        ctk.CTkLabel(desc_row, text="Voice Description:", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w").pack(side="left")
        self.voxcpm_desc_entry = ctk.CTkEntry(desc_row, height=24, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1, placeholder_text="e.g. warm female voice")
        self.voxcpm_desc_entry.pack(side="left", fill="x", expand=True)
        self.voxcpm_desc_entry.insert(0, self.config.get("voxcpm_voice_description", ""))

        # 4. CFG Value Row
        cfg_row = ctk.CTkFrame(self.voxcpm2_local_frame, fg_color="transparent")
        cfg_row.pack(fill="x", pady=2)
        self.lbl_cfg_value = ctk.CTkLabel(cfg_row, text=f"CFG Value: {self.config.get('voxcpm_cfg_value', 2.0):.1f}", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w")
        self.lbl_cfg_value.pack(side="left")
        self.voxcpm_cfg_slider = ctk.CTkSlider(cfg_row, from_=1.0, to=5.0, number_of_steps=40, height=14, command=self.on_voxcpm_cfg_changed)
        self.voxcpm_cfg_slider.pack(side="left", fill="x", expand=True, padx=5)
        self.voxcpm_cfg_slider.set(self.config.get("voxcpm_cfg_value", 2.0))

        # 5. Inference Steps Row
        steps_row = ctk.CTkFrame(self.voxcpm2_local_frame, fg_color="transparent")
        steps_row.pack(fill="x", pady=2)
        self.lbl_steps_value = ctk.CTkLabel(steps_row, text=f"Steps: {self.config.get('voxcpm_inference_timesteps', 10)}", font=ctk.CTkFont(size=11), text_color="white", width=120, anchor="w")
        self.lbl_steps_value.pack(side="left")
        self.voxcpm_steps_slider = ctk.CTkSlider(steps_row, from_=4, to=30, number_of_steps=26, height=14, command=self.on_voxcpm_steps_changed)
        self.voxcpm_steps_slider.pack(side="left", fill="x", expand=True, padx=5)
        self.voxcpm_steps_slider.set(self.config.get("voxcpm_inference_timesteps", 10))

        # LoRA (kept under VoxCPM panel)
        self.use_lora_voice_var = ctk.BooleanVar(value=self.config.get("use_lora_voice", False))
        self.cb_use_lora = ctk.CTkCheckBox(
            self.voxcpm2_local_frame, text="Use Trained Voice (LoRA)",
            variable=self.use_lora_voice_var, text_color="white",
            font=ctk.CTkFont(size=11), command=self.save_config
        )
        self.cb_use_lora.pack(anchor="w", pady=(6, 2))

        lora_file_row = ctk.CTkFrame(self.voxcpm2_local_frame, fg_color="transparent")
        lora_file_row.pack(fill="x", pady=2)
        self.btn_select_lora = ctk.CTkButton(
            lora_file_row, text="Select LoRA Checkpoint (.pth)", width=170, height=24,
            font=ctk.CTkFont(size=10), command=self.select_lora_checkpoint
        )
        self.btn_select_lora.pack(side="left")
        self.lora_weights_path = self.config.get("lora_weights_path", "")
        display_lora = truncate_path(self.lora_weights_path) if self.lora_weights_path else "No checkpoint selected"
        self.lbl_lora_path = ctk.CTkLabel(lora_file_row, text=display_lora, font=ctk.CTkFont(size=10), text_color=TEXT_GRAY, anchor="w")
        self.lbl_lora_path.pack(side="left", padx=10, fill="x", expand=True)

        self.btn_train_voice = ctk.CTkButton(
            self.voxcpm2_local_frame, text="🎓 Train Custom Voice (LoRA)",
            fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD,
            font=ctk.CTkFont(size=11, weight="bold"), height=24, command=self.open_train_voice_dialog
        )
        self.btn_train_voice.pack(fill="x", pady=(6, 2))

        self.voxcpm2_optional_var = ctk.BooleanVar(value=self.config.get("voxcpm2_optional", True))
        self.cb_voxcpm2_optional = ctk.CTkCheckBox(self.engine_frame, text="VoxCPM2 (Optional — fall back to Edge-TTS on error)", variable=self.voxcpm2_optional_var, text_color="white", font=ctk.CTkFont(size=11), command=self.save_config)
        self.cb_voxcpm2_optional.pack(anchor="w", padx=15, pady=4)
        if self.source_voice_match_var.get():
            self.voxcpm2_optional_var.set(False)
            self.cb_voxcpm2_optional.configure(state="disabled")

        # Legacy clone_frame kept as alias for any code that expects it
        self.clone_frame = self.voxcpm2_local_frame
        self.clone_file_row = ref_audio_row
        self.clone_transcript_row = ref_transcript_row
        self.lora_file_row = lora_file_row
        
        # ElevenLabs Configuration Frame
        self.elevenlabs_frame = ctk.CTkFrame(self.engine_frame, fg_color="transparent")

        # Populate profile menu after widgets exist
        self.after(100, self.refresh_voice_profile_menu)

        # ElevenLabs Configuration Sub-Widgets
        # API Key Row
        self.el_key_row = ctk.CTkFrame(self.elevenlabs_frame, fg_color="transparent")
        self.el_key_row.pack(fill="x", pady=2)
        ctk.CTkLabel(self.el_key_row, text="ElevenLabs Key:", font=ctk.CTkFont(size=11), text_color="white", width=110, anchor="w").pack(side="left")
        self.entry_elevenlabs_key = ctk.CTkEntry(self.el_key_row, height=24, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1, show="*")
        self.entry_elevenlabs_key.pack(side="left", fill="x", expand=True)
        self.entry_elevenlabs_key.insert(0, self.config.get("elevenlabs_api_key", ""))

        # Voice ID Row
        self.el_voice_row = ctk.CTkFrame(self.elevenlabs_frame, fg_color="transparent")
        self.el_voice_row.pack(fill="x", pady=2)
        ctk.CTkLabel(self.el_voice_row, text="Voice ID / Name:", font=ctk.CTkFont(size=11), text_color="white", width=110, anchor="w").pack(side="left")
        self.entry_elevenlabs_voice_id = ctk.CTkEntry(self.el_voice_row, height=24, font=ctk.CTkFont(size=11), fg_color=DARK_BG, border_color=BORDER_GRAY, border_width=1)
        self.entry_elevenlabs_voice_id.pack(side="left", fill="x", expand=True)
        self.entry_elevenlabs_voice_id.insert(0, self.config.get("elevenlabs_voice_id", ""))

        # Clone button
        self.el_clone_row = ctk.CTkFrame(self.elevenlabs_frame, fg_color="transparent")
        self.el_clone_row.pack(fill="x", pady=4)
        self.btn_clone_elevenlabs = ctk.CTkButton(self.el_clone_row, text="🎓 Clone Voice (ElevenLabs API)", fg_color="transparent", border_color=GOLD, border_width=1, text_color=GOLD, font=ctk.CTkFont(size=11, weight="bold"), height=26, command=self.clone_voice_elevenlabs)
        self.btn_clone_elevenlabs.pack(fill="x")
        
        self.voice_menu = ctk.CTkOptionMenu(self.engine_frame, values=["Auto Detected Gender", "Male", "Female"], width=300)
        self.voice_menu.pack(fill="x", padx=15, pady=4)
        self.voice_menu.set(self.config["voice"])
        
        # Trigger visibility layout sync
        self.toggle_clone_widgets()
        
        # ── Subtitle Options Card ──────────────────────────────────────────
        self.subtitle_card = ctk.CTkFrame(self.engine_frame, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1, corner_radius=8)
        self.subtitle_card.pack(fill="x", padx=12, pady=(4, 6))

        # Card header row
        sub_header = ctk.CTkFrame(self.subtitle_card, fg_color="transparent")
        sub_header.pack(fill="x", padx=10, pady=(7, 3))

        ctk.CTkLabel(sub_header, text="🎬  VIDEO OUTPUT LAYERS", font=ctk.CTkFont(size=10, weight="bold"), text_color="#7c7cff").pack(side="left")

        self.btn_preview_all = ctk.CTkButton(sub_header, text="👁 Preview All Layers", width=120, height=22, font=ctk.CTkFont(size=10, weight="bold"), fg_color="#3a3a5c", hover_color="#5050a0", text_color="white", command=self.preview_all_layers)
        self.btn_preview_all.pack(side="right", padx=5)
        
        self.btn_preview_burn = ctk.CTkButton(sub_header, text="⚡ Preview Burn-in", width=110, height=22, font=ctk.CTkFont(size=10, weight="bold"), fg_color="#3a3a5c", hover_color="#5050a0", text_color="white", command=self.preview_burn_in_main)
        self.btn_preview_burn.pack(side="right", padx=5)
        
        self.btn_preview_sub = ctk.CTkButton(sub_header, text="👁 Preview Subtitle", width=110, height=22, font=ctk.CTkFont(size=10, weight="bold"), fg_color="#3a3a5c", hover_color="#5050a0", text_color="white", command=self.preview_subtitle)
        self.btn_preview_sub.pack(side="right", padx=5)

        # ------------------ OUTPUT MODE ------------------
        mode_row = ctk.CTkFrame(self.subtitle_card, fg_color="transparent")
        mode_row.pack(fill="x", padx=10, pady=(4, 4))
        
        ctk.CTkLabel(mode_row, text="Output Mode:", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD).pack(side="left", padx=(0, 10))
        
        if self.config.get("subtitle_only", False):
            default_mode = "subtitles_only"
        elif self.config.get("burn_subtitles", False):
            if self.config.get("bg_audio_mode") == "Original Audio":
                default_mode = "burned_original"
            else:
                default_mode = "dubbed_burned"
        else:
            default_mode = "dubbed"
            
        self.export_mode_var = ctk.StringVar(value=default_mode)
        self.subtitle_only_var = ctk.BooleanVar(value=self.config.get("subtitle_only", False))
        self.burn_subtitles_var = ctk.BooleanVar(value=self.config.get("burn_subtitles", False))
        self.video_only_var = ctk.BooleanVar(value=self.config.get("video_only", True))
        
        self.rb_dubbed = ctk.CTkRadioButton(mode_row, text="Dubbed Video", variable=self.export_mode_var, value="dubbed", font=ctk.CTkFont(size=10), command=self.on_export_mode_changed)
        self.rb_dubbed.pack(side="left", padx=3)
        
        self.rb_dubbed_burned = ctk.CTkRadioButton(mode_row, text="Dubbed Video + Burn Subtitle", variable=self.export_mode_var, value="dubbed_burned", font=ctk.CTkFont(size=10), command=self.on_export_mode_changed)
        self.rb_dubbed_burned.pack(side="left", padx=3)
        
        self.rb_burned_original = ctk.CTkRadioButton(mode_row, text="Burn Subtitle Video", variable=self.export_mode_var, value="burned_original", font=ctk.CTkFont(size=10), command=self.on_export_mode_changed)
        self.rb_burned_original.pack(side="left", padx=3)
        
        self.rb_sub_only = ctk.CTkRadioButton(mode_row, text="SRT Only", variable=self.export_mode_var, value="subtitles_only", font=ctk.CTkFont(size=10), command=self.on_export_mode_changed)
        self.rb_sub_only.pack(side="left", padx=3)
        
        self.cb_video_only = ctk.CTkCheckBox(mode_row, text="Video Only", variable=self.video_only_var, font=ctk.CTkFont(size=10), command=self.save_config)
        self.cb_video_only.pack(side="left", padx=(15, 5))

        # ------------------ 1. CAPTIONS ------------------
        captions_row = ctk.CTkFrame(self.subtitle_card, fg_color="transparent")
        captions_row.pack(fill="x", padx=10, pady=(4, 2))
        
        self.captions_enabled_var = ctk.BooleanVar(value=self.config.get("captions_enabled", True))
        self.cb_captions = ctk.CTkCheckBox(captions_row, text="1. Captions", variable=self.captions_enabled_var, text_color=GOLD, font=ctk.CTkFont(size=11, weight="bold"), command=self.on_captions_toggle)
        self.cb_captions.pack(side="left")
        
        self.btn_privacy_studio = ctk.CTkButton(
            captions_row, text="🛡️ Privacy Studio", width=120, height=22,
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color="#1a3a2a", hover_color="#059669", text_color="#6ee7b7",
            command=self.open_privacy_studio
        )
        self.btn_privacy_studio.pack(side="right", padx=(0, 4))

        self.btn_sub_studio = ctk.CTkButton(captions_row, text="⚙ Subtitle Studio", width=110, height=22, font=ctk.CTkFont(size=10, weight="bold"), fg_color="#3a3a5c", hover_color="#5050a0", text_color="#c0c0ff", command=self.open_subtitle_studio)
        self.btn_sub_studio.pack(side="right")
        
        self.captions_format_frame = ctk.CTkFrame(self.subtitle_card, fg_color="transparent")
        self.captions_format_frame.pack(fill="x", padx=(30, 10), pady=(0, 6))
        
        ctk.CTkLabel(self.captions_format_frame, text="Format:", font=ctk.CTkFont(size=10), text_color="gray").pack(side="left", padx=(0, 5))
        
        self.generate_srt_var = ctk.BooleanVar(value=self.config.get("generate_srt", True))
        self.cb_gen_srt = ctk.CTkCheckBox(self.captions_format_frame, text="SRT", variable=self.generate_srt_var, font=ctk.CTkFont(size=10), width=48, fg_color="#7c7cff", command=self.save_config)
        self.cb_gen_srt.pack(side="left", padx=2)
        
        self.generate_vtt_var = ctk.BooleanVar(value=self.config.get("generate_vtt", False))
        self.cb_gen_vtt = ctk.CTkCheckBox(self.captions_format_frame, text="VTT", variable=self.generate_vtt_var, font=ctk.CTkFont(size=10), width=48, fg_color="#7c7cff", command=self.save_config)
        self.cb_gen_vtt.pack(side="left", padx=2)
        
        self.generate_ass_var = ctk.BooleanVar(value=self.config.get("generate_ass", False))
        self.cb_gen_ass = ctk.CTkCheckBox(self.captions_format_frame, text="ASS", variable=self.generate_ass_var, font=ctk.CTkFont(size=10), width=48, fg_color="#7c7cff", command=self.save_config)
        self.cb_gen_ass.pack(side="left", padx=2)
        
        # Warning label for SRT vs Burn Into Video
        self.lbl_srt_warning = ctk.CTkLabel(
            self.subtitle_card, 
            text="⚠️ SRT creates a separate subtitle file. To see subtitles inside video, enable Burn Into Video.", 
            font=ctk.CTkFont(size=9, slant="italic"), 
            text_color="#fbbf24", 
            anchor="w"
        )
        self.lbl_srt_warning.pack(fill="x", padx=(30, 10), pady=(0, 4))

        # ------------------ 2. TEXT OVERLAY ------------------
        overlay_row = ctk.CTkFrame(self.subtitle_card, fg_color="transparent")
        overlay_row.pack(fill="x", padx=10, pady=(2, 2))
        
        self.text_overlay_enabled_var = ctk.BooleanVar(value=self.config.get("text_overlay_enabled", False))
        self.cb_text_overlay = ctk.CTkCheckBox(overlay_row, text="2. Text Overlay", variable=self.text_overlay_enabled_var, text_color="#f0abfc", font=ctk.CTkFont(size=11, weight="bold"), fg_color="#7e22ce", hover_color="#6b21a8", command=self.on_text_overlay_toggle)
        self.cb_text_overlay.pack(side="left")
        
        self.btn_open_overlay = ctk.CTkButton(overlay_row, text="⚙ Overlay Editor →", height=22, width=120, font=ctk.CTkFont(size=10, weight="bold"), fg_color="#7e22ce", hover_color="#6b21a8", text_color="#f0abfc", command=self.open_overlay_editor)
        self.btn_open_overlay.pack(side="right")

        # ------------------ 3. LOGO WATERMARK ------------------
        self.watermark_row = ctk.CTkFrame(self.subtitle_card, fg_color="transparent")
        self.watermark_row.pack(fill="x", padx=10, pady=(6, 2))
        
        self.watermark_enabled_var = ctk.BooleanVar(value=self.config.get("watermark_enabled", False))
        self.cb_watermark = ctk.CTkCheckBox(self.watermark_row, text="3. Logo Watermark", variable=self.watermark_enabled_var, text_color="white", font=ctk.CTkFont(size=11, weight="bold"), command=self.toggle_watermark_settings)
        self.cb_watermark.pack(side="left")
        
        self.watermark_settings_frame = ctk.CTkFrame(self.subtitle_card, fg_color="transparent")
        self.watermark_settings_frame.pack(fill="x", padx=(30, 10), pady=(0, 6))
        
        wm_row1 = ctk.CTkFrame(self.watermark_settings_frame, fg_color="transparent")
        wm_row1.pack(fill="x", pady=2)
        
        self.btn_select_watermark = ctk.CTkButton(wm_row1, text="Select Logo", width=90, height=22, font=ctk.CTkFont(size=10), command=self.select_watermark_logo)
        self.btn_select_watermark.pack(side="left")
        
        display_watermark = truncate_path(self.watermark_path) if getattr(self, "watermark_path", None) else "No logo selected"
        self.lbl_watermark_path = ctk.CTkLabel(wm_row1, text=display_watermark, font=ctk.CTkFont(size=10), text_color=TEXT_GRAY)
        self.lbl_watermark_path.pack(side="left", padx=5)
        
        wm_row2 = ctk.CTkFrame(self.watermark_settings_frame, fg_color="transparent")
        wm_row2.pack(fill="x", pady=2)
        
        ctk.CTkLabel(wm_row2, text="Position:", font=ctk.CTkFont(size=10)).pack(side="left")
        self.watermark_pos_menu = ctk.CTkOptionMenu(wm_row2, values=["Top Right", "Top Left", "Bottom Right", "Bottom Left", "Center"], width=100, height=22, font=ctk.CTkFont(size=10), command=lambda _: (self.save_config(), self._refresh_preview()))
        self.watermark_pos_menu.pack(side="left", padx=5)
        self.watermark_pos_menu.set(getattr(self, "watermark_position", "Bottom Right"))
        
        self.lbl_watermark_scale = ctk.CTkLabel(wm_row2, text=f"Size: {getattr(self, 'watermark_scale', 15)}%", font=ctk.CTkFont(size=10), width=60)
        self.lbl_watermark_scale.pack(side="left", padx=(5,0))
        self.size_slider = ctk.CTkSlider(wm_row2, from_=5, to=40, number_of_steps=35, width=80, height=14, command=self.on_watermark_scale_changed)
        self.size_slider.pack(side="left", padx=2)
        self.size_slider.set(getattr(self, "watermark_scale", 15))
        
        self.lbl_watermark_opacity = ctk.CTkLabel(wm_row2, text=f"Opac: {getattr(self, 'watermark_opacity', 80)}%", font=ctk.CTkFont(size=10), width=60)
        self.lbl_watermark_opacity.pack(side="left", padx=(5,0))
        self.opacity_slider = ctk.CTkSlider(wm_row2, from_=10, to=100, number_of_steps=90, width=80, height=14, command=self.on_watermark_opacity_changed)
        self.opacity_slider.pack(side="left", padx=2)
        self.opacity_slider.set(getattr(self, "watermark_opacity", 80))
        
        self.btn_preview_watermark = ctk.CTkButton(wm_row2, text="👁 Preview", width=70, height=22, font=ctk.CTkFont(size=10, weight="bold"), command=self.show_watermark_preview)
        self.btn_preview_watermark.pack(side="right")
        
        self._preview_win = None
        self._preview_bg_img = None
        
        # ------------------ AUDIO MIX PROFILE ------------------
        self.bg_audio_row = ctk.CTkFrame(self.engine_frame, fg_color="transparent")
        self.bg_audio_row.pack(fill="x", padx=15, pady=6)
        
        ctk.CTkLabel(self.bg_audio_row, text="🎵 AUDIO MIX PROFILE:", font=ctk.CTkFont(size=11, weight="bold"), text_color=GOLD).pack(side="left", padx=(0, 10))
        
        self.bg_audio_mode_menu = ctk.CTkOptionMenu(self.bg_audio_row, values=["Auto", "Professional Dub Mode", "Documentary", "Podcast", "Music Video", "Custom"], width=160, font=ctk.CTkFont(size=10), command=self.on_audio_profile_changed)
        self.bg_audio_mode_menu.pack(side="left", padx=5)
        
        # Load profile from config
        saved_profile = self.config.get("bg_audio_mode", "Auto")
        # Backwards compatibility mapping
        if saved_profile == "Auto Recommend": saved_profile = "Auto"
        elif saved_profile in ("Preserve Background", "Movie"): saved_profile = "Professional Dub Mode"
        elif saved_profile in ("Voice Only", "Muted (Voice Only)"): saved_profile = "Podcast"
        elif saved_profile == "Original Audio": saved_profile = "Custom"
        elif saved_profile == "Dynamic Sidechain Ducking": saved_profile = "Auto"
        # Ensure value is in the menu list
        allowed = ["Auto", "Professional Dub Mode", "Documentary", "Podcast", "Music Video", "Custom"]
        if saved_profile not in allowed:
            saved_profile = "Auto"
        
        self.bg_audio_mode_menu.set(saved_profile)
        
        self.bg_volume_frame = ctk.CTkFrame(self.bg_audio_row, fg_color="transparent")
        self.bg_volume_frame.pack(side="left", padx=5)
        
        self.lbl_bg_volume = ctk.CTkLabel(self.bg_volume_frame, text=f"Vol: {self.config.get('bg_audio_volume_pct', 20)}%", font=ctk.CTkFont(size=10))
        self.lbl_bg_volume.pack(side="left", padx=(0, 5))
        self.bg_volume_slider = ctk.CTkSlider(self.bg_volume_frame, from_=0, to=100, number_of_steps=100, width=100, height=14, command=self.on_bg_volume_changed)
        self.bg_volume_slider.pack(side="left")
        self.bg_volume_slider.set(self.config.get("bg_audio_volume_pct", 20))
        
        # Audio Profile Description Card
        self.profile_desc_card = ctk.CTkFrame(self.engine_frame, fg_color="#161b22", border_color="#30363d", border_width=1)
        self.profile_desc_card.pack(fill="x", padx=15, pady=(4, 8))
        
        self.lbl_profile_desc = ctk.CTkLabel(
            self.profile_desc_card, 
            text="Keep music and sound effects. Replace only spoken dialogue.", 
            font=ctk.CTkFont(size=11, slant="italic"), 
            text_color="#8b949e",
            wraplength=380,
            justify="left",
            anchor="w"
        )
        self.lbl_profile_desc.pack(fill="x", padx=12, pady=(6, 4))
        
        self.lbl_profile_details = ctk.CTkLabel(
            self.profile_desc_card, 
            text="Music: ✓ Preserved\nEffects: ✓ Preserved\nOriginal Dialogue: ✗ Removed\nDubbed Dialogue: ✓ Added", 
            font=ctk.CTkFont(size=11, weight="bold"), 
            text_color="#ffb703",
            justify="left",
            anchor="w"
        )
        self.lbl_profile_details.pack(fill="x", padx=12, pady=(4, 6))
        
        # Sync states
        self.after(100, self.on_captions_toggle)
        self.after(100, self.toggle_watermark_settings)
        self.after(100, lambda: self.on_audio_profile_changed(self.bg_audio_mode_menu.get()))

        # ==========================================
        # ADVANCED SETTINGS COLLAPSE
        # ==========================================
        self.btn_toggle_advanced = ctk.CTkButton(self.engine_frame, text="⚙ Show Advanced Settings", fg_color="transparent", border_color="#555555", border_width=1, text_color="white", command=self.toggle_advanced_settings)
        self.btn_toggle_advanced.pack(fill="x", padx=15, pady=8)
        
        self.advanced_frame = ctk.CTkFrame(self.engine_frame, fg_color="transparent")
        
        self.encoder_menu = ctk.CTkOptionMenu(self.advanced_frame, values=["Auto GPU Detect (Recommended)", "CPU Only"], width=300)
        self.encoder_menu.pack(fill="x", padx=15, pady=4)
        self.encoder_menu.set(self.config.get("encoder", "Auto GPU Detect (Recommended)"))
        
        # Demucs Model Selector
        self.demucs_row = ctk.CTkFrame(self.advanced_frame, fg_color="transparent")
        self.demucs_row.pack(fill="x", padx=15, pady=4)
        
        ctk.CTkLabel(self.demucs_row, text="Demucs Model:", font=ctk.CTkFont(size=11), text_color="white").pack(side="left", padx=(5,0))
        self.demucs_model_menu = ctk.CTkOptionMenu(
            self.demucs_row, 
            values=["htdemucs_ft", "htdemucs_6s", "htdemucs", "mdx_extra_q"], 
            width=180
        )
        self.demucs_model_menu.pack(side="right", padx=(10,0))
        self.demucs_model_menu.set(self.config.get("demucs_model", "htdemucs_ft"))
        
        self.adv_audio_frame = ctk.CTkFrame(self.advanced_frame, fg_color="#222233", corner_radius=5)
        self.adv_audio_frame.pack(fill="x", padx=15, pady=4)
        ctk.CTkLabel(self.adv_audio_frame, text="Advanced Audio Features", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD).pack(anchor="w", padx=10, pady=(5,0))
        
        adv_audio_checks = ctk.CTkFrame(self.adv_audio_frame, fg_color="transparent")
        adv_audio_checks.pack(fill="x", padx=10, pady=5)
        
        # Grid layout for checkboxes (2 rows, 3 columns)
        self.ducking_var = ctk.BooleanVar(value=self.config.get("advanced_ducking", True))
        self.cb_ducking = ctk.CTkCheckBox(adv_audio_checks, text="Smart Dialogue Ducking", variable=self.ducking_var, font=ctk.CTkFont(size=10), command=self.on_custom_checkbox_changed)
        self.cb_ducking.grid(row=0, column=0, padx=5, pady=3, sticky="w")
        
        self.preserve_music_var = ctk.BooleanVar(value=self.config.get("preserve_music", True))
        self.cb_preserve_music = ctk.CTkCheckBox(adv_audio_checks, text="Preserve Music", variable=self.preserve_music_var, font=ctk.CTkFont(size=10), command=self.on_custom_checkbox_changed)
        self.cb_preserve_music.grid(row=0, column=1, padx=5, pady=3, sticky="w")
        
        self.preserve_sfx_var = ctk.BooleanVar(value=self.config.get("preserve_sfx", True))
        self.cb_preserve_sfx = ctk.CTkCheckBox(adv_audio_checks, text="Preserve Sound Effects", variable=self.preserve_sfx_var, font=ctk.CTkFont(size=10), command=self.on_custom_checkbox_changed)
        self.cb_preserve_sfx.grid(row=0, column=2, padx=5, pady=3, sticky="w")
        
        self.voice_norm_var = ctk.BooleanVar(value=self.config.get("voice_normalization", True))
        self.cb_voice_norm = ctk.CTkCheckBox(adv_audio_checks, text="Voice Normalization", variable=self.voice_norm_var, font=ctk.CTkFont(size=10), command=self.on_custom_checkbox_changed)
        self.cb_voice_norm.grid(row=1, column=0, padx=5, pady=3, sticky="w")
        
        self.remove_dialogue_var = ctk.BooleanVar(value=self.config.get("remove_original_dialogue", True))
        self.cb_remove_dialogue = ctk.CTkCheckBox(adv_audio_checks, text="Original Dialogue Removal", variable=self.remove_dialogue_var, font=ctk.CTkFont(size=10), command=self.on_custom_checkbox_changed)
        self.cb_remove_dialogue.grid(row=1, column=1, padx=5, pady=3, sticky="w")
        
        self.noise_reduction_var = ctk.BooleanVar(value=self.config.get("noise_reduction", False))
        self.cb_noise_reduction = ctk.CTkCheckBox(adv_audio_checks, text="Noise Reduction", variable=self.noise_reduction_var, font=ctk.CTkFont(size=10), command=self.on_custom_checkbox_changed)
        self.cb_noise_reduction.grid(row=1, column=2, padx=5, pady=3, sticky="w")
        
        self.tts_custom_frame = ctk.CTkFrame(self.advanced_frame, fg_color="transparent")
        self.tts_custom_frame.pack(fill="x", padx=15, pady=6)
        self.tts_custom_frame.columnconfigure(0, weight=1)
        self.tts_custom_frame.columnconfigure(1, weight=1)
        
        ctk.CTkLabel(self.tts_custom_frame, text="Voice Pitch:", font=ctk.CTkFont(size=11), text_color="white").grid(row=0, column=0, sticky="w", pady=2)
        self.tts_pitch_menu = ctk.CTkOptionMenu(self.tts_custom_frame, values=["-20Hz", "-10Hz", "0Hz (Normal)", "+10Hz", "+20Hz"], width=120)
        self.tts_pitch_menu.grid(row=0, column=1, padx=(10, 0), pady=2, sticky="e")
        self.tts_pitch_menu.set(self.config.get("tts_pitch", "0Hz (Normal)"))
        
        ctk.CTkLabel(self.tts_custom_frame, text="Voice Speed:", font=ctk.CTkFont(size=11), text_color="white").grid(row=1, column=0, sticky="w", pady=2)
        self.tts_rate_menu = ctk.CTkOptionMenu(self.tts_custom_frame, values=["-50%", "-40%", "-30%", "-20%", "-10%", "0% (Normal)", "+10%", "+20%", "+30%", "+40%", "+50%"], width=120)
        self.tts_rate_menu.grid(row=1, column=1, padx=(10, 0), pady=2, sticky="e")
        self.tts_rate_menu.set(self.config.get("tts_rate", "0% (Normal)"))
        
        ctk.CTkLabel(self.tts_custom_frame, text="Voice Priority:", font=ctk.CTkFont(size=11), text_color="white").grid(row=2, column=0, sticky="w", pady=2)
        self.voice_priority_menu = ctk.CTkOptionMenu(self.tts_custom_frame, values=["Auto (Recommended)", "Very Clear", "Balanced", "Cinema", "Custom"], width=120)
        self.voice_priority_menu.grid(row=2, column=1, padx=(10, 0), pady=2, sticky="e")
        self.voice_priority_menu.set(self.config.get("voice_priority", "Auto (Recommended)"))

        # ------------------ 4. SPEAKER VOICE ASSIGNMENT ------------------
        self.speaker_frame = ctk.CTkScrollableFrame(self.right_panel, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1, height=140)
        self.speaker_frame.pack(fill="x", pady=5)
        
        self.speaker_title = ctk.CTkLabel(self.speaker_frame, text="4. SPEAKER VOICE ASSIGNMENT", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        self.speaker_title.pack(anchor="w", padx=15, pady=(5, 5))
        
        # Video selector for mapping
        self.video_sel_row = ctk.CTkFrame(self.speaker_frame, fg_color="transparent")
        self.video_sel_row.pack(fill="x", padx=15, pady=2)
        ctk.CTkLabel(self.video_sel_row, text="Target Video:", font=ctk.CTkFont(size=11), text_color="white").pack(side="left")
        
        self.video_sel_menu = ctk.CTkOptionMenu(self.video_sel_row, values=["No Videos loaded"], width=200, command=self.on_assignment_video_changed)
        self.video_sel_menu.pack(side="right")
        
        self.video_info_row = ctk.CTkFrame(self.speaker_frame, fg_color="transparent")
        self.video_info_row.pack(fill="x", padx=15, pady=2)
        self.lbl_video_duration = ctk.CTkLabel(self.video_info_row, text="Duration: N/A", font=ctk.CTkFont(size=11), text_color=GOLD)
        self.lbl_video_duration.pack(side="left")
        
        # Detect speakers button row
        self.detect_btn_row = ctk.CTkFrame(self.speaker_frame, fg_color="transparent")
        self.detect_btn_row.pack(fill="x", padx=15, pady=4)
        self.detect_btn_row.grid_columnconfigure(0, weight=1)
        self.detect_btn_row.grid_columnconfigure(1, weight=1)
        self.detect_btn_row.grid_columnconfigure(2, weight=1)
        
        self.btn_detect_speakers = ctk.CTkButton(
            self.detect_btn_row, 
            text="🔍 Detect Speakers", 
            height=26, 
            fg_color="transparent", 
            border_color=GOLD, 
            border_width=1, 
            text_color=GOLD, 
            font=ctk.CTkFont(size=10, weight="bold"),
            command=self.detect_speakers_action
        )
        self.btn_detect_speakers.grid(row=0, column=0, padx=(0, 2), sticky="ew")
        
        self.btn_char_translation = ctk.CTkButton(
            self.detect_btn_row,
            text="💬 Dialogue Table",
            height=26,
            fg_color="transparent",
            border_color=GOLD,
            border_width=1,
            text_color=GOLD,
            font=ctk.CTkFont(size=10, weight="bold"),
            command=self.open_character_translation_table
        )
        self.btn_char_translation.grid(row=0, column=1, padx=2, sticky="ew")

        self.btn_char_studio = ctk.CTkButton(
            self.detect_btn_row,
            text="👤 Character Studio",
            height=26,
            fg_color="transparent",
            border_color=GOLD,
            border_width=1,
            text_color=GOLD,
            font=ctk.CTkFont(size=10, weight="bold"),
            command=self.open_character_studio
        )
        self.btn_char_studio.grid(row=0, column=2, padx=(2, 0), sticky="ew")
        
        # Main dynamic inner frame for mapping table
        self.speaker_mapping_inner = ctk.CTkFrame(self.speaker_frame, fg_color="transparent")
        self.speaker_mapping_inner.pack(fill="x", padx=15, pady=5)

        # ------------------ ACTION BUTTONS ROW ------------------
        self.action_row = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        self.action_row.pack(fill="x", pady=(10, 0))
        
        self.btn_cancel = ctk.CTkButton(self.action_row, text="CANCEL", width=120, height=36, fg_color=RED, hover_color="#b71c1c", text_color="white", font=ctk.CTkFont(weight="bold"), command=self.cancel_processing)
        self.btn_cancel.pack(side="left")
        
        self.btn_start = ctk.CTkButton(self.action_row, text="START DUBBING", height=36, fg_color=GOLD, hover_color="#ffb300", text_color="black", font=ctk.CTkFont(weight="bold"), command=self.start_dubbing_queue)
        self.btn_start.pack(side="right", fill="x", expand=True, padx=(10, 0))

        # Initialize clone widget states
        self.toggle_clone_widgets()
        self.update_video_selector_values()
        self.toggle_mode_widgets()
        
        # Auto-verify key pool at startup
        self.after(500, self.verify_keys_pool)

    # =====================================================================
    # LOGIC AND UTILITIES
    # =====================================================================
    def update_animations(self):
        self.animation_frame = (self.animation_frame + 1) % 100
        for item in self.queue:
            widgets = item.get("widgets")
            if not widgets:
                continue
            prog_lbl = widgets.get("prog")
            if prog_lbl and prog_lbl.winfo_exists():
                status = item.get("status", "Queued")
                pct = item.get("progress", 0.0)
                prog_text = make_text_progress_bar(pct, self.animation_frame, status)
                prog_lbl.configure(text=prog_text)
        self.after(150, self.update_animations)

    def write_log(self, message: str):
        self.log_text.configure(state="normal")
        start_index = self.log_text.index("end-1c")
        self.log_text.insert("end", message + "\n")
        end_index = self.log_text.index("end-1c")
        
        # Ensure tags exist for our custom categories
        if not hasattr(self, "_log_tags_initialized"):
            self.log_text.tag_config("api_log", foreground="#E040FB")       # Purple
            self.log_text.tag_config("detect_log", foreground="#00BCD4")    # Cyan
            self.log_text.tag_config("translate_log", foreground="#FFEB3B") # Yellow
            self.log_text.tag_config("voice_log", foreground="#4CAF50")     # Green
            self.log_text.tag_config("subtitle_log", foreground="#FF9800")  # Orange
            self.log_text.tag_config("export_log", foreground="#2196F3")    # Blue
            self._log_tags_initialized = True
        
        msg_upper = message.upper()
        if "[API]" in msg_upper:
            self.log_text.tag_add("api_log", start_index, end_index)
        elif "[DETECT]" in msg_upper:
            self.log_text.tag_add("detect_log", start_index, end_index)
        elif "[TRANSLATE]" in msg_upper:
            self.log_text.tag_add("translate_log", start_index, end_index)
        elif "[VOICE]" in msg_upper:
            self.log_text.tag_add("voice_log", start_index, end_index)
        elif "[SUBTITLE]" in msg_upper:
            self.log_text.tag_add("subtitle_log", start_index, end_index)
        elif "[EXPORT]" in msg_upper:
            self.log_text.tag_add("export_log", start_index, end_index)
        elif "[SUCCESS]" in msg_upper or "SUCCESS" in msg_upper:
            self.log_text.tag_add("success_log", start_index, end_index)
        elif "[WARNING]" in msg_upper or "WARNING" in msg_upper:
            self.log_text.tag_add("warning_log", start_index, end_index)
        elif "[ERROR]" in msg_upper or "FAIL" in msg_upper or "ERROR" in msg_upper:
            self.log_text.tag_add("error_log", start_index, end_index)
        elif "[PROCESS]" in msg_upper or "[DETECTION]" in msg_upper or "[QUICK START]" in msg_upper or "[REPORT]" in msg_upper:
            self.log_text.tag_add("system_log", start_index, end_index)
            
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def save_settings_action(self):
        self.save_config()
        self.write_log("[SETTINGS] System configurations saved successfully.")

    def on_api_keys_changed(self, event=None):
        if hasattr(self, "_api_keys_timer") and self._api_keys_timer is not None:
            try:
                self.after_cancel(self._api_keys_timer)
            except Exception:
                pass
        self._api_keys_timer = self.after(1500, self.auto_save_and_verify_keys)

    def auto_save_and_verify_keys(self):
        self._api_keys_timer = None
        self.save_config()
        self.verify_keys_pool()

    def verify_keys_pool(self):
        keys = self.api_keys_text.get("1.0", "end").strip().splitlines()
        keys = [k.strip() for k in keys if k.strip()]
        
        if not keys:
            self.write_log("[API ERROR] Key verification failed: No keys loaded in the pool.")
            self.api_status_lbl.configure(text="● Pool Status: 0 Keys Loaded", text_color=RED)
            return

        self.write_log(f"[API CHECK] Starting background validation for {len(keys)} key(s)...")
        
        # Start a background verification thread
        thread = threading.Thread(target=self.verify_keys_thread, args=(keys,))
        thread.daemon = True
        thread.start()

    def verify_keys_thread(self, keys):
        active_keys = []
        for idx, key in enumerate(keys):
            try:
                # Configure API key
                client = genai.Client(api_key=key)
                next(client.models.list())
                active_keys.append(key)
                self.after(0, self.write_log, f"[API CHECK] Key #{idx + 1} verified successfully. (ACTIVE)")
            except Exception as e:
                err_msg = str(e)
                if "API_KEY_INVALID" in err_msg or "Key not valid" in err_msg:
                    err_msg = "Invalid API Key"
                elif "Quota exceeded" in err_msg or "429" in err_msg:
                    err_msg = "Quota exceeded or Rate Limited"
                self.after(0, self.write_log, f"[API ERROR] Key #{idx + 1} validation failed: {err_msg}")
        
        # Update UI pool status
        self.after(0, self.update_api_status, len(active_keys))

    def update_api_status(self, active_count):
        self.api_status_lbl.configure(
            text=f"● Pool Status: {active_count} Active Keys Loaded",
            text_color=GREEN if active_count > 0 else RED
        )

    def open_manage_keys(self):
        # Sync the text box contents to config before opening
        raw_keys = self.api_keys_text.get("1.0", "end").strip().splitlines()
        self.config["gemini_pool"] = [k.strip() for k in raw_keys if k.strip()]
        
        # Add any active keys in gemini_pool that aren't already in saved_keys
        saved_keys = list(self.config.get("saved_keys", []))
        for key in self.config["gemini_pool"]:
            if key not in saved_keys:
                saved_keys.append(key)
        self.config["saved_keys"] = saved_keys
        
        ManageKeysWindow(self)

    def open_train_voice_dialog(self):
        TrainVoiceWindow(self)

    def open_pro_vo_import(self):
        """Open Import Pro VO → Clone Profile window."""
        # Switch to VoxCPM if needed
        try:
            self.tts_engine_menu.set("VoxCPM2 Local")
            self.toggle_clone_widgets()
        except Exception:
            pass
        ProVOImportWindow(self)

    def refresh_voice_profile_menu(self):
        if not hasattr(self, "voice_profile_menu"):
            return
        try:
            from voice_profile_manager import VoiceProfileManager
            vpm = VoiceProfileManager(os.path.dirname(os.path.abspath(__file__)))
            names = vpm.list_names()
            values = ["(none)"] + names if names else ["(none)"]
            self.voice_profile_menu.configure(values=values)
            active = self.config.get("active_voice_profile_name", "")
            if active and active in names:
                self.voice_profile_menu.set(active)
            else:
                self.voice_profile_menu.set("(none)")
        except Exception as e:
            self.write_log(f"[VOICE] Profile menu refresh failed: {e}")

    def on_voice_profile_selected(self, name: str):
        if not name or name == "(none)":
            return
        try:
            from voice_profile_manager import VoiceProfileManager
            vpm = VoiceProfileManager(os.path.dirname(os.path.abspath(__file__)))
            profile = vpm.get_by_name(name)
            if profile:
                self.apply_voice_profile(profile)
        except Exception as e:
            self.write_log(f"[VOICE] Failed to load profile '{name}': {e}")

    def apply_voice_profile(self, profile: dict):
        """Apply a Pro VO / clone profile to VoxCPM settings."""
        if not profile:
            return
        wav = profile.get("wav_path", "")
        transcript = profile.get("transcript", "")
        desc = profile.get("description", "")

        self.clone_voice_wav_path = wav
        if hasattr(self, "lbl_ref_wav_path"):
            self.lbl_ref_wav_path.configure(
                text=truncate_path(wav) if wav else "No file selected",
                text_color="white" if wav else TEXT_GRAY
            )
        if hasattr(self, "clone_voice_transcript_entry"):
            self.clone_voice_transcript_entry.delete(0, "end")
            self.clone_voice_transcript_entry.insert(0, transcript)
        if hasattr(self, "voxcpm_desc_entry") and desc:
            self.voxcpm_desc_entry.delete(0, "end")
            self.voxcpm_desc_entry.insert(0, desc)
        if hasattr(self, "clone_voice_enabled_var"):
            self.clone_voice_enabled_var.set(True)

        self.config["clone_voice_wav"] = os.path.abspath(wav) if wav else ""
        self.config["clone_voice_transcript"] = transcript
        self.config["clone_voice_enabled"] = True
        self.config["active_voice_profile_id"] = profile.get("id", "")
        self.config["active_voice_profile_name"] = profile.get("name", "")
        if desc:
            self.config["voxcpm_voice_description"] = desc
        self.config["tts_engine"] = "VoxCPM2 Local"
        self.config["voxcpm2_optional"] = False  # fail loudly if clone breaks; don't silent Edge-TTS

        try:
            self.tts_engine_menu.set("VoxCPM2 Local")
            self.toggle_clone_widgets()
        except Exception:
            pass

        if wav and os.path.exists(wav):
            try:
                score, rating, details = analyze_voice_quality(wav)
                if hasattr(self, "lbl_voice_quality"):
                    self.lbl_voice_quality.configure(
                        text=f"Voice Quality: {score}/100 ({rating}) - {details}",
                        text_color=GREEN if score >= 70 else GOLD
                    )
            except Exception:
                pass

        self.refresh_voice_profile_menu()
        if profile.get("name"):
            try:
                self.voice_profile_menu.set(profile["name"])
            except Exception:
                pass

        self.save_config()
        self.write_log(
            f"[VOICE] Applied Pro VO profile '{profile.get('name')}' "
            f"→ {os.path.basename(wav) if wav else '(no wav)'}"
        )

    def select_custom_output(self):
        folder = filedialog.askdirectory(title="Choose Custom Output Folder")
        if folder:
            self.custom_output_folder_path = folder
            self.dest_path_lbl.configure(text=f"Path: {folder}", text_color="white")
            # Persist to config so it survives restarts
            self.config["custom_output_folder_path"] = folder
            self.save_config()

    def select_ref_audio(self):
        filename = filedialog.askopenfilename(
            title="Select Reference Audio (.wav)",
            filetypes=[("WAV Audio Files", "*.wav"), ("Audio", "*.wav *.mp3 *.m4a")]
        )
        if filename:
            self.clone_voice_wav_path = filename
            self.lbl_ref_wav_path.configure(text=truncate_path(filename), text_color="white")
            self.clone_voice_enabled_var.set(True)
            score, rating, details = analyze_voice_quality(filename)
            self.lbl_voice_quality.configure(
                text=f"Voice Quality: {score}/100 ({rating}) - {details}",
                text_color=GREEN if score >= 70 else GOLD
            )
            self.save_config()

    def select_lora_checkpoint(self):
        filename = filedialog.askopenfilename(
            title="Select Fine-Tuned LoRA Checkpoint (.pth)",
            filetypes=[("PyTorch Checkpoints", "*.pth")]
        )
        if filename:
            self.lora_weights_path = filename
            self.lbl_lora_path.configure(text=truncate_path(filename), text_color="white")

    def on_voxcpm_cfg_changed(self, val):
        self.lbl_cfg_value.configure(text=f"CFG Value: {float(val):.1f}")
        self.save_config()

    def on_voxcpm_steps_changed(self, val):
        self.lbl_steps_value.configure(text=f"Steps: {int(val)}")
        self.save_config()

    def select_watermark_logo(self):
        filename = filedialog.askopenfilename(
            title="Select Logo/Watermark Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg")]
        )
        if filename:
            self.watermark_path = filename
            self.lbl_watermark_path.configure(text=truncate_path(filename), text_color="white")
            self.watermark_enabled_var.set(True)
            self.toggle_watermark_settings()

    def toggle_watermark_settings(self):
        if self.watermark_enabled_var.get():
            self.watermark_settings_frame.pack(fill="x", padx=15, pady=4)
        else:
            self.watermark_settings_frame.pack_forget()
        self.save_config()

    def on_watermark_scale_changed(self, val):
        self.lbl_watermark_scale.configure(text=f"Size (Video Width %): {int(val)}%")
        self.save_config()
        self._refresh_preview()

    def on_watermark_opacity_changed(self, val):
        self.lbl_watermark_opacity.configure(text=f"Opacity: {int(val)}%")
        self.save_config()
        self._refresh_preview()

    def show_watermark_preview(self):
        """Open the live-updating watermark preview window."""
        if not self.watermark_path or not os.path.exists(self.watermark_path):
            self.write_log("[PREVIEW ERROR] Please select a logo watermark image first!")
            return

        # If the window is already open, just bring it to focus
        if self._preview_win is not None and self._preview_win.winfo_exists():
            self._preview_win.lift()
            self._preview_win.focus_force()
            return

        from PIL import Image, ImageTk

        # --- Extract background once (video frame or dark placeholder) ---
        canvas_w, canvas_h = 640, 360
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
        os.makedirs(temp_dir, exist_ok=True)
        temp_frame_path = os.path.join(temp_dir, "preview_bg_frame.png")

        bg_img = None
        video_path = self.get_active_video_path()
        if video_path and os.path.exists(video_path):
            ffmpeg_p = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
            cmd = [ffmpeg_p, "-y", "-i", video_path, "-vframes", "1", temp_frame_path]
            try:
                res = process_manager.run_ffmpeg(cmd, log_callback=None, timeout=5)
                if res.returncode == 0 and os.path.exists(temp_frame_path):
                    bg_img = Image.open(temp_frame_path).copy().convert("RGBA")
            except Exception:
                pass

        if bg_img is None:
            bg_img = Image.new("RGBA", (1280, 720), (30, 30, 30, 255))

        self._preview_bg_img = bg_img  # Cache for live refresh

        # Cleanup temp file
        try:
            if os.path.exists(temp_frame_path):
                os.remove(temp_frame_path)
        except Exception:
            pass

        # --- Build the window ---
        win = ctk.CTkToplevel(self)
        win.title("Logo Watermark Preview  ·  Live")
        win.geometry("680x445")
        win.resizable(False, False)
        win.attributes("-topmost", True)
        self._preview_win = win

        def on_close():
            self._preview_win = None
            self._preview_bg_img = None
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", on_close)

        outer = ctk.CTkFrame(win, fg_color=DARK_BG)
        outer.pack(fill="both", expand=True, padx=10, pady=10)

        ctk.CTkLabel(
            outer,
            text="👁  Watermark Placement Preview — updates live as you adjust settings",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=GOLD
        ).pack(pady=(5, 6))

        self._preview_label = ctk.CTkLabel(outer, text="")
        self._preview_label.pack()

        # Render immediately
        self._refresh_preview()

    def _refresh_preview(self):
        """Re-composite and push the updated image to the open preview window."""
        # Only do work if the preview window is actually open
        if self._preview_win is None or not self._preview_win.winfo_exists():
            return
        if not self.watermark_path or not os.path.exists(self.watermark_path):
            return
        if self._preview_bg_img is None:
            return

        from PIL import Image, ImageTk

        canvas_w, canvas_h = 640, 360
        bg_img = self._preview_bg_img
        bg_w, bg_h = bg_img.size

        # Load & scale logo
        try:
            logo_img = Image.open(self.watermark_path).convert("RGBA")
        except Exception:
            return

        scale_pct = float(self.size_slider.get()) / 100.0
        logo_w = max(10, int(bg_w * scale_pct))
        logo_h = max(10, int(logo_img.height * (logo_w / logo_img.width)))
        logo_img = logo_img.resize((logo_w, logo_h), Image.Resampling.LANCZOS)

        # Apply opacity
        opacity_pct = float(self.opacity_slider.get()) / 100.0
        r, g, b, alpha = logo_img.split()
        alpha = alpha.point(lambda p: int(p * opacity_pct))
        logo_img.putalpha(alpha)

        # Calculate position
        margin = 20
        pos = self.watermark_pos_menu.get()
        if pos == "Top Left":
            x, y = margin, margin
        elif pos == "Top Right":
            x, y = bg_w - logo_w - margin, margin
        elif pos == "Bottom Left":
            x, y = margin, bg_h - logo_h - margin
        elif pos == "Bottom Right":
            x, y = bg_w - logo_w - margin, bg_h - logo_h - margin
        else:  # Center
            x, y = (bg_w - logo_w) // 2, (bg_h - logo_h) // 2

        # Composite
        composite = bg_img.copy()
        composite.paste(logo_img, (x, y), logo_img)
        composite = composite.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)

        # Use ctk.CTkImage to prevent DPI scaling warnings in CustomTkinter
        ctk_image = ctk.CTkImage(light_image=composite, dark_image=composite, size=(canvas_w, canvas_h))
        self._preview_label.configure(image=ctk_image, text="")
        self._preview_label.image = ctk_image  # Prevent GC

    def toggle_clone_widgets(self, *args):
        engine = self.tts_engine_menu.get()

        if (
            hasattr(self, "source_voice_match_var")
            and self.source_voice_match_var.get()
            and "VoxCPM" not in engine
        ):
            engine = "VoxCPM2 Local"
            self.tts_engine_menu.set(engine)
        
        # Standardize engine name
        if "Edge-TTS" in engine:
            engine = "Edge-TTS"
        elif "VoxCPM2" in engine or "voxcpm" in engine.lower():
            engine = "VoxCPM2 Local"
        elif "ElevenLabs" in engine or "eleven" in engine.lower():
            engine = "ElevenLabs"

        # Hide all optional frames first
        if hasattr(self, "voxcpm2_local_frame"):
            self.voxcpm2_local_frame.pack_forget()
        if hasattr(self, "elevenlabs_frame"):
            self.elevenlabs_frame.pack_forget()

        if engine == "VoxCPM2 Local":
            if hasattr(self, "voxcpm2_local_frame"):
                self.voxcpm2_local_frame.pack(fill="x", padx=15, pady=4)
            # Ensure clone controls are interactive
            try:
                self.cb_clone_voice.configure(state="normal")
                self.cb_use_lora.configure(state="normal")
                self.btn_train_voice.configure(state="normal")
                self.btn_select_ref_wav.configure(state="normal")
                self.clone_voice_transcript_entry.configure(state="normal")
                self.btn_select_lora.configure(state="normal")
            except Exception:
                pass
        elif engine == "ElevenLabs":
            if hasattr(self, "elevenlabs_frame"):
                self.elevenlabs_frame.pack(fill="x", padx=15, pady=4)
            try:
                self.entry_elevenlabs_key.configure(state="normal")
                self.entry_elevenlabs_voice_id.configure(state="normal")
                self.btn_clone_elevenlabs.configure(state="normal")
            except Exception:
                pass
        else:
            # Edge-TTS — no extra panels
            pass

    def on_source_voice_match_changed(self):
        """Keep identity-preserving local cloning and fail-loud behavior in sync."""
        enabled = bool(self.source_voice_match_var.get())
        if enabled:
            self.tts_engine_menu.set("VoxCPM2 Local")
            if hasattr(self, "voxcpm2_optional_var"):
                self.voxcpm2_optional_var.set(False)
            if hasattr(self, "cb_voxcpm2_optional"):
                self.cb_voxcpm2_optional.configure(state="disabled")
            if hasattr(self, "write_log"):
                self.write_log("[VOICE MATCH] Source-speaker cloning enabled; generic voice fallback is disabled.")
        elif hasattr(self, "cb_voxcpm2_optional"):
            self.cb_voxcpm2_optional.configure(state="normal")
        self.toggle_clone_widgets()
        self.save_config()

    def on_text_overlay_toggle(self, *args):
        """Enable/disable the text overlay button based on the checkbox."""
        try:
            enabled = self.text_overlay_enabled_var.get()
            state = "normal" if enabled else "disabled"
            if hasattr(self, "btn_open_overlay"):
                self.btn_open_overlay.configure(state=state)
            self.save_config()
        except Exception:
            pass


    # Queue management functions

    def add_files_to_queue(self):
        files = filedialog.askopenfilenames(
            title="Select Video Files to Add",
            filetypes=[("Video Files", "*.mp4 *.mkv *.avi *.mov")]
        )
        self.add_paths_to_queue(files)

    def add_paths_to_queue(self, paths):
        """Add one or more video paths to the queue (skips duplicates / missing files)."""
        if not paths:
            return 0
        existing = {item["path"] for item in self.queue}
        added = 0
        for f in paths:
            if not f or f in existing:
                continue
            if not os.path.exists(f):
                continue
            self.queue.append({
                "name": os.path.basename(f),
                "path": f,
                "progress": 0.0,
                "status": "Queued",
                "type": "file",
                "widgets": {}
            })
            existing.add(f)
            added += 1
        if added:
            self.render_queue()
            self.write_log(f"[QUEUE] Added {added} file(s) to queue.")
        return added

    def add_folder_to_queue(self):
        folder = filedialog.askdirectory(title="Select Folder containing Videos")
        if folder:
            for item in os.listdir(folder):
                ext = os.path.splitext(item)[1].lower()
                if ext in [".mp4", ".mkv", ".avi", ".mov"]:
                    full_path = os.path.join(folder, item)
                    if full_path not in [item["path"] for item in self.queue]:
                        self.queue.append({
                            "name": item,
                            "path": full_path,
                            "progress": 0.0,
                            "status": "Queued",
                            "type": "folder",
                            "widgets": {}
                        })
            self.render_queue()

    def render_queue(self):
        # Clear current queue widgets
        for widget in self.queue_list_frame.winfo_children():
            widget.destroy()
            
        def make_col(parent, width, text, font, text_color="white", anchor="w"):
            frm = __import__('customtkinter').CTkFrame(parent, width=width, height=22, fg_color="transparent")
            frm.pack_propagate(False)
            frm.pack(side="left", padx=5)
            lbl = __import__('customtkinter').CTkLabel(frm, text=text, font=font, text_color=text_color, anchor=anchor)
            lbl.pack(side="left", fill="both", expand=True)
            return lbl
            
        # Draw rows
        for idx, item in enumerate(self.queue):
            if self.current_queue_filter != "All" and item["status"] != self.current_queue_filter:
                continue
                
            row = __import__('customtkinter').CTkFrame(self.queue_list_frame, fg_color="transparent")
            row.pack(fill="x", pady=3)
            
            # 1. Checkbox column
            cb_var = __import__('customtkinter').BooleanVar(value=True)
            cb_select = __import__('customtkinter').CTkCheckBox(row, text="", width=18, height=18, border_color=GOLD, fg_color=GOLD, border_width=1, variable=cb_var)
            cb_select.pack(side="left", padx=(10, 5))
            
            # 2. Index, icon and Name column
            icon = "📁" if item.get("type") == "folder" else "📄"
            raw_name = item['name']
            if len(raw_name) > 20:
                raw_name = raw_name[:12] + "..." + raw_name[-5:]
            display_name = f"{idx + 1}. {icon} {raw_name}"
            lbl_name = make_col(row, 130, display_name, __import__('customtkinter').CTkFont(size=11))
            
            # 3. Languages
            source_lang = "Auto"
            target_lang = self.language_menu.get() if hasattr(self, 'language_menu') else "EN"
            lang_str = f"{source_lang} → {target_lang}"
            lbl_lang = make_col(row, 130, lang_str, __import__('customtkinter').CTkFont(size=10), text_color=TEXT_GRAY)
            
            # 4. Duration
            dur_sec = item.get("duration", 0)
            dur_str = f"{int(dur_sec//60)}m {int(dur_sec%60)}s" if dur_sec else "N/A"
            lbl_dur = make_col(row, 70, dur_str, __import__('customtkinter').CTkFont(size=10), text_color=TEXT_GRAY)
            
            # 5. Current Step
            step_text = item.get("current_step", "Ready")
            lbl_step = make_col(row, 130, step_text, __import__('customtkinter').CTkFont(size=10), text_color=GOLD)
            
            # 6. Progress text block bar
            prog_text = make_text_progress_bar(item['progress'], getattr(self, 'animation_frame', 0), item['status'])
            lbl_prog = make_col(row, 120, prog_text, __import__('customtkinter').CTkFont(family="Consolas", size=11), text_color="white")
            
            # 7. Status badge
            color_mapping = {
                "Queued": TEXT_GRAY,
                "Processing": GOLD,
                "Completed": GREEN,
                "Error": RED,
                "Cancelled": "orange"
            }
            status_color = color_mapping.get(item["status"], "white")
            lbl_status = make_col(row, 80, item["status"], __import__('customtkinter').CTkFont(size=11, weight="bold"), text_color=status_color)
            
            # Save reference to widgets to update progress/status/step
            item["widgets"] = {
                "prog": lbl_prog,
                "status": lbl_status,
                "step": lbl_step
            }
            
        # Update Stats labels
        total = len(self.queue)
        completed = sum(1 for item in self.queue if item["status"] == "Completed")
        errors = sum(1 for item in self.queue if item["status"] == "Error")
        
        self.lbl_total_stat.configure(text=f"TOTAL : {total}")
        self.lbl_completed_stat.configure(text=f"COMPLETED : {completed}")
        self.lbl_error_stat.configure(text=f"ERROR : {errors}")
        
        # Calculate and update total queue duration
        total_duration = 0.0
        for item in self.queue:
            if "duration" not in item or item.get("duration", 0.0) == 0.0:
                path = item.get("path")
                if path and os.path.exists(path):
                    item["duration"] = self.get_video_duration(path)
                else:
                    item["duration"] = 0.0
            total_duration += item["duration"]
            
        if total_duration > 0:
            dur_str = f"(Total Duration: {int(total_duration // 60)}m {int(total_duration % 60)}s)"
        else:
            dur_str = ""
        self.lbl_queue_duration.configure(text=dur_str)
        
        self.update_video_selector_values()

    def filter_queue(self, filter_name):
        self.current_queue_filter = filter_name
        for name, btn in self.filter_buttons.items():
            if name == filter_name:
                btn.configure(fg_color=GOLD, border_color=GOLD, text_color="black", font=ctk.CTkFont(size=10, weight="bold"))
            else:
                btn.configure(fg_color="transparent", border_color=BORDER_GRAY, text_color="white", font=ctk.CTkFont(size=10, weight="normal"))
        self.render_queue()

    def clear_all_queue(self):
        if self.processing:
            self.write_log("[QUEUE] Cannot clear queue while processing.")
            return
        self.queue = []
        self.render_queue()

    def remove_completed(self):
        if self.processing:
            return
        self.queue = [item for item in self.queue if item["status"] != "Completed"]
        self.render_queue()

    def retry_errors(self):
        if self.processing:
            return
        for item in self.queue:
            if item["status"] == "Error":
                item["status"] = "Queued"
        self.render_queue()

    def reset_cancelled(self):
        if self.processing:
            return
        for item in self.queue:
            if item["status"] == "Cancelled":
                item["status"] = "Queued"
        self.render_queue()

    # Engine processing functions

    def toggle_advanced_settings(self):
        if hasattr(self, 'advanced_frame') and self.advanced_frame.winfo_ismapped():
            self.advanced_frame.pack_forget()
            self.btn_toggle_advanced.configure(text="⚙ Show Advanced Settings")
        else:
            if hasattr(self, 'advanced_frame'):
                self.advanced_frame.pack(fill="x", padx=0, pady=5)
                self.btn_toggle_advanced.configure(text="⚙ Hide Advanced Settings")

    def start_dubbing_queue(self):
        if self.processing:
            self.write_log("[ENGINE] Processing is already running.")
            return
            
        self.save_config()
        self.verify_keys_pool()
        
        queued_items = [item for item in self.queue if item["status"] == "Queued"]
        if not queued_items:
            self.write_log("[ENGINE] No queued videos to process.")
            return
            
        if not self.selected_video_path and queued_items:
            self.selected_video_path = queued_items[0]["path"]
            
        # --- LAYER & AUDIO VALIDATIONS ---
        mode = self.export_mode_var.get()
        if mode == "subtitles_only":
            # Force captions to be active
            self.captions_enabled_var.set(True)
            self.on_captions_toggle()
            if not any([self.generate_srt_var.get(), self.generate_vtt_var.get(), self.generate_ass_var.get()]):
                from tkinter import messagebox
                messagebox.showerror("Validation Error", "Subtitle Files Only mode is active, but no subtitle format (SRT/VTT/ASS) is checked. Auto-fixing to SRT.")
                self.generate_srt_var.set(True)
                self.save_config()
        elif hasattr(self, 'captions_enabled_var') and self.captions_enabled_var.get():
            if not any([self.generate_srt_var.get(), self.generate_vtt_var.get(), self.generate_ass_var.get()]):
                from tkinter import messagebox
                messagebox.showerror("Validation Error", "Captions are enabled but no format (SRT/VTT/ASS) is checked. Auto-fixing to SRT.")
                self.generate_srt_var.set(True)
                self.save_config()

        if hasattr(self, 'watermark_enabled_var') and self.watermark_enabled_var.get():
            import os
            from tkinter import messagebox
            wm_path = getattr(self, "watermark_path", "")
            if not wm_path or not os.path.exists(wm_path):
                messagebox.showerror("Validation Error", "Logo watermark enabled but missing file!")
                return
            ext = os.path.splitext(wm_path)[1].lower()
            if ext not in ['.png', '.jpg', '.jpeg']:
                messagebox.showerror("Validation Error", "Logo must be a .png, .jpg, or .jpeg file.")
                return

        def callback():
            self.processing = True
            self.btn_start.configure(state="disabled", text="PROCESSING...")
            self.write_log("--- Starting Execution Queue ---")
            
            # Write configuration logs
            formats = []
            if self.generate_srt_var.get(): formats.append("SRT")
            if self.generate_vtt_var.get(): formats.append("VTT")
            if self.generate_ass_var.get(): formats.append("ASS")
            if self.burn_subtitles_var.get(): formats.append("Burn Into Video")
            if self.subtitle_only_var.get(): formats.append("Subtitle Only")
            
            if hasattr(self, 'captions_enabled_var') and self.captions_enabled_var.get():
                self.write_log(f"[LAYERS] Captions enabled: {', '.join(formats)}")
            else:
                self.write_log("[LAYERS] Captions disabled")
                
            if hasattr(self, 'text_overlay_enabled_var') and self.text_overlay_enabled_var.get():
                self.write_log("[LAYERS] Text overlay enabled")
            else:
                self.write_log("[LAYERS] Text overlay disabled")
                
            if hasattr(self, 'watermark_enabled_var') and self.watermark_enabled_var.get():
                import os
                self.write_log(f"[LAYERS] Logo watermark enabled: {os.path.basename(getattr(self, 'watermark_path', ''))}")
            else:
                self.write_log("[LAYERS] Logo watermark disabled")
                
            if hasattr(self, 'bg_audio_mode_menu'):
                self.write_log(f"[AUDIO] Mode: {self.bg_audio_mode_menu.get()}")
                if self.bg_audio_mode_menu.get() in ("Preserve Background", "Movie", "Professional Dub Mode"):
                    self.write_log(f"[AUDIO] Background volume: {self.bg_volume_slider.get()}%")
                    ducking = "Auto" if getattr(self, 'ducking_var', None) and self.ducking_var.get() else "Disabled"
                    self.write_log(f"[AUDIO] Dialogue ducking: {ducking}")
            
            self.current_engine_thread = threading.Thread(target=self.process_queue_thread)
            self.current_engine_thread.daemon = True
            self.current_engine_thread.start()
            
        PreFlightValidationWindow(self, callback=callback)

    def process_queue_thread(self):
        api_keys = self.config["gemini_pool"]
        target_lang = resolve_display_name(self.language_menu.get()) or self.language_menu.get()
        gender = self.voice_menu.get()
        if gender == "Auto Detected Gender":
            gender = "Male"
            
        # Get target voice from central registry (all Edge-TTS languages)
        tts_voice = resolve_lang_tts_voice(target_lang, gender)
        if tts_voice.startswith("en-US-") and target_lang not in ("English",):
            # Only log fallback when we truly fell back to English defaults
            reg_v = get_tts_voices(target_lang, gender)
            if not reg_v:
                self.after(0, self.write_log, f"[VOICE] [LANG] Target voice not found for {target_lang} ({gender}). Using: {tts_voice}")
            else:
                self.after(0, self.write_log, f"[VOICE] [LANG] Selected target voice: {tts_voice} for {target_lang} ({gender})")
        else:
            self.after(0, self.write_log, f"[VOICE] [LANG] Selected target voice: {tts_voice} for {target_lang} ({gender})")
        
        # Resolve Gemini model name dynamically
        model_selection = self.config.get("model", "Gemini 3.5 Flash Lite")
        model_name = resolve_gemini_model_id(model_selection)
            
        # Loop through queue items
        for item in self.queue:
            if not self.processing:
                break
            if item["status"] != "Queued":
                continue
                
            # Set status to processing
            item["status"] = "Processing"
            self.after(0, self.render_queue)
            import datetime
            start_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.after(0, self.write_log, f"[PROCESS] Starting dubbing for: {item['name']} (Start Time: {start_timestamp})")
            
            # Setup output folder location
            input_path = item["path"]
            dir_name = os.path.dirname(input_path)
            base_name = os.path.splitext(item["name"])[0]
            
            # Create Project Structure
            if self.dest_mode_var.get() == "auto":
                base_dir = dir_name
            else:
                base_dir = self.custom_output_folder_path if self.custom_output_folder_path else dir_name
                
            project_dir = os.path.join(base_dir, f"{base_name}_Project")
            sub_dir = os.path.join(project_dir, "subtitles")
            voice_dir = os.path.join(project_dir, "voices")
            export_dir = os.path.join(project_dir, "exports")
            log_dir = os.path.join(project_dir, "logs")
            
            os.makedirs(project_dir, exist_ok=True)
            os.makedirs(sub_dir, exist_ok=True)
            os.makedirs(voice_dir, exist_ok=True)
            os.makedirs(export_dir, exist_ok=True)
            os.makedirs(log_dir, exist_ok=True)
            
            # Create/update project file, preserving existing speaker_voice_map/voice_assignments
            project_file = os.path.join(project_dir, f"{base_name}.aztproj")
            project_data = {}
            if os.path.exists(project_file):
                try:
                    with open(project_file, "r", encoding="utf-8") as pf:
                        project_data = json.load(pf)
                except Exception:
                    pass
            project_data["project_name"] = base_name
            
            # Save current speaker voices if they exist in UI state, or load from existing project file
            v_map = self.speaker_voices.get(input_path, {})
            if not v_map and project_data:
                v_map = project_data.get("speaker_voice_map") or project_data.get("voice_assignments") or {}
                if v_map:
                    self.speaker_voices[input_path] = v_map
            
            if v_map:
                project_data["speaker_voice_map"] = v_map
                project_data["voice_assignments"] = v_map
                
            with open(project_file, "w", encoding="utf-8") as pf:
                json.dump(project_data, pf, indent=4)
            
            output_path = os.path.join(export_dir, f"{base_name}_dubbed.mp4")
            item["project_dir"] = project_dir
                
            try:
                # Get dynamic config settings
                gen_srt = self.generate_srt_var.get()
                burn_subs = self.burn_subtitles_var.get()
                enc_mode = self.encoder_menu.get()
                rate = self.tts_rate_menu.get()
                pitch = self.tts_pitch_menu.get()
                vol = self.config.get("tts_volume", "0% (Normal)").replace(" (Normal)", "").strip()
                voice_priority = self.voice_priority_menu.get()
                bg_mode = self.bg_audio_mode_menu.get()
                if self.export_mode_var.get() == "burned_original":
                    bg_mode = "Original Audio"
                bg_vol = f"{int(self.bg_volume_slider.get())}%" if hasattr(self, "bg_volume_slider") else "20%"
                tts_eng = self.tts_engine_menu.get()

                # Define progress callback bound to this specific queue item
                def make_progress_cb(q_item):
                    def cb(msg):
                        # Attempt to parse categories
                        clean_msg = msg
                        category = "SYSTEM"
                        if "[API]" in msg: category = "API"
                        elif "[DETECT]" in msg: category = "DETECT"
                        elif "[TRANSLATE]" in msg: category = "TRANSLATE"
                        elif "[VOICE]" in msg: category = "VOICE"
                        elif "[SUBTITLE]" in msg: category = "SUBTITLE"
                        elif "[EXPORT]" in msg: category = "EXPORT"
                        
                        self.after(0, self.write_log, f"[{category}] {clean_msg}")
                        if "Step " in msg and "/" in msg:
                            try:
                                # Extract step number
                                step_str = msg.split("Step ")[1]
                                step_part = step_str.split(":")[0].strip()
                                curr, total = map(int, step_part.split("/"))
                                pct = (curr - 0.5) / total
                                q_item["progress"] = pct
                                
                                # Extract step description
                                if ":" in step_str:
                                    desc = step_str.split(":", 1)[1].strip()
                                    # Truncate
                                    if len(desc) > 25: desc = desc[:22] + "..."
                                    q_item["current_step"] = desc
                                    if "widgets" in q_item and "step" in q_item["widgets"]:
                                        if q_item["widgets"]["step"].winfo_exists():
                                            q_item["widgets"]["step"].configure(text=desc)
                            except Exception:
                                pass
                    return cb

                # Run the engine
                v_map = self.speaker_voices.get(input_path, {})
                
                # Resolve character profiles in voice mapping to dictionaries
                resolved_v_map = {}
                # App root is this file's folder (not parent of OpenAutoDubber)
                char_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "characters")
                for spk, v_val in v_map.items():
                    if isinstance(v_val, str) and v_val.startswith("Character: "):
                        char_name = v_val.split("Character: ")[1]
                        char_path = os.path.join(char_dir, f"{char_name}.json")
                        if os.path.exists(char_path):
                            try:
                                with open(char_path, "r", encoding="utf-8") as cf:
                                    char_data = json.load(cf)
                                resolved_v_map[spk] = {
                                    "voice": char_data.get("voice", ""),
                                    "rate": char_data.get("speed", "+0%"),
                                    "pitch": char_data.get("pitch", "+0Hz"),
                                    "volume": char_data.get("volume", "+0%"),
                                    "gender": char_data.get("gender", "Unknown"),
                                    "age": char_data.get("age", "Adult"),
                                    "emotion": char_data.get("emotion", "Neutral"),
                                    "notes": char_data.get("notes", "")
                                }
                            except Exception as ce:
                                self.write_log(f"[WARNING] Failed to load character profile for {char_name}: {ce}")
                                resolved_v_map[spk] = v_val
                        else:
                            resolved_v_map[spk] = v_val
                    else:
                        resolved_v_map[spk] = v_val

                cached_translation = self.translated_cache.get(input_path)
                watermark_p = self.watermark_path if self.watermark_enabled_var.get() and self.watermark_path and os.path.exists(self.watermark_path) else ""
                
                is_sub_only = (self.export_mode_var.get() == "subtitles_only")
                
                is_captions_active = self.captions_enabled_var.get()
                privacy_regions = self._load_privacy_regions_for_video(input_path, project_dir)

                # Fast video analysis (stages 1–2) → enrich project + workflow hints
                try:
                    from video_analyzer import VideoAnalyzer
                    ffprobe_p = DEFAULT_FFPROBE if os.path.exists(DEFAULT_FFPROBE) else "ffprobe"
                    ffmpeg_p = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
                    analyzer = VideoAnalyzer(ffprobe_path=ffprobe_p, ffmpeg_path=ffmpeg_p)
                    report = analyzer.analyze(
                        input_path,
                        project_data,
                        api_key=None,
                        force_semantic=False,
                        log_callback=lambda m: self.after(0, self.write_log, m),
                    )
                    project_data["pipeline_status"] = "Processing"
                    project_data["current_step"] = "analysis"
                    with open(project_file, "w", encoding="utf-8") as pf:
                        json.dump(project_data, pf, indent=4)
                    if report.get("Recommended Workflow"):
                        self.after(
                            0,
                            self.write_log,
                            f"[ANALYSIS] Recommended: {', '.join(report['Recommended Workflow'])}",
                        )
                except Exception as analysis_err:
                    self.after(0, self.write_log, f"[ANALYSIS] Skipped ({analysis_err})")

                engine = DubbingEngine(
                    api_key=api_keys,
                    target_lang=target_lang,
                    tts_voice=tts_voice,
                    model_name=model_name,
                    progress_callback=make_progress_cb(item),
                    generate_srt=gen_srt if is_captions_active else False,
                    burn_subtitles=(burn_subs if is_captions_active else False) if not is_sub_only else False,
                    encoder_mode=enc_mode,
                    tts_rate=rate,
                    tts_pitch=pitch,
                    tts_volume=vol,
                    bg_audio_mode=bg_mode,
                    bg_audio_volume=bg_vol,
                    tts_engine=tts_eng,
                    demucs_model=self.config.get("demucs_model", "htdemucs_ft"),
                    # Transcript optional: controllable VoxCPM clone only needs a ref wav
                    clone_voice_enabled=bool(
                        self.clone_voice_enabled_var.get()
                        and self.clone_voice_wav_path
                    ),
                    clone_voice_wav=self.clone_voice_wav_path or self.config.get("clone_voice_wav", ""),
                    clone_voice_transcript=(
                        self.clone_voice_transcript_entry.get().strip()
                        if hasattr(self, "clone_voice_transcript_entry")
                        else self.config.get("clone_voice_transcript", "")
                    ),
                    voxcpm_voice_description=(
                        self.voxcpm_desc_entry.get().strip()
                        if hasattr(self, "voxcpm_desc_entry")
                        else self.config.get("voxcpm_voice_description", "")
                    ),
                    voxcpm_cfg_value=float(self.voxcpm_cfg_slider.get()) if hasattr(self, "voxcpm_cfg_slider") else float(self.config.get("voxcpm_cfg_value", 2.0)),
                    voxcpm_inference_timesteps=int(self.voxcpm_steps_slider.get()) if hasattr(self, "voxcpm_steps_slider") else int(self.config.get("voxcpm_inference_timesteps", 10)),
                    lora_weights_path=self.lora_weights_path if self.use_lora_voice_var.get() else "",
                    elevenlabs_api_key=self.entry_elevenlabs_key.get().strip(),
                    elevenlabs_voice_id=self.entry_elevenlabs_voice_id.get().strip(),
                    voxcpm2_optional=self.voxcpm2_optional_var.get(),
                    source_voice_match_required=self.source_voice_match_var.get(),
                    voice_mapping=resolved_v_map,
                    watermark_path="" if is_sub_only else watermark_p,
                    watermark_pos=self.watermark_position,
                    watermark_scale=self.watermark_scale,
                    watermark_opacity=self.watermark_opacity,
                    generate_vtt=self.generate_vtt_var.get() if is_captions_active else False,
                    subtitle_only=is_sub_only,
                    sub_font_family=self.config.get("sub_font_family", "Arial"),
                    sub_font_size=int(self.config.get("sub_font_size", 20)),
                    sub_text_color=self.config.get("sub_text_color", "White"),
                    sub_outline_color=self.config.get("sub_outline_color", "Black"),
                    sub_outline_width=int(self.config.get("sub_outline_width", 2)),
                    sub_shadow=int(self.config.get("sub_shadow", 1)),
                    sub_bg_box=self.config.get("sub_bg_box", False),
                    sub_opacity=float(self.config.get("sub_opacity", 1.0)),
                    sub_position=self.config.get("sub_position", "Bottom"),
                    sub_alignment=self.config.get("sub_alignment", "Center"),
                    generate_ass=self.generate_ass_var.get() if is_captions_active else False,
                    text_overlay_enabled=False if is_sub_only else self.text_overlay_enabled_var.get(),
                    overlays=self.config.get("overlays", []),
                    character_overlay_mode=self.config.get("character_overlay_mode", False),
                    character_overlay_duration=float(self.config.get("character_overlay_duration", 3.0)),
                    subtitles_dir=sub_dir,
                    voice_priority=voice_priority,
                    advanced_mode=self.advanced_frame.winfo_ismapped() if hasattr(self, 'advanced_frame') else False,
                    preserve_music=self.preserve_music_var.get(),
                    preserve_sfx=self.preserve_sfx_var.get(),
                    remove_original_dialogue=self.remove_dialogue_var.get(),
                    smart_ducking=self.ducking_var.get(),
                    voice_normalization=self.voice_norm_var.get(),
                    translation_style=self.config.get("translation_style", "Modern"),
                    relationship_glossary=self.config.get("relationship_glossary", {}),
                    custom_glossary=dict(self.translation_memory.get(target_lang, {})) if isinstance(self.translation_memory, dict) else {},
                    project_folder=project_dir,
                    privacy_blur_regions=privacy_regions,
                    privacy_blur_enabled=bool(privacy_regions),
                )

                
                import time
                start_time = time.time()
                
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                result_segments = loop.run_until_complete(engine.run_pipeline(input_path, output_path, translated_segments=cached_translation))
                loop.close()
                
                if result_segments:
                    self.translated_cache[input_path] = result_segments
                    for seg in result_segments:
                        self.add_to_translation_memory(seg.get("original_text", seg["text"]), seg["text"], target_lang=target_lang)

                    # Sync the engine's final voice assignments back to UI state and project file
                    if engine.voice_mapping:
                        if input_path not in self.speaker_voices:
                            self.speaker_voices[input_path] = {}
                        for spk, vm_val in engine.voice_mapping.items():
                            self.speaker_voices[input_path][spk] = vm_val

                        # Persist the updated voice map into the project file
                        try:
                            project_dir_p = item.get("project_dir", "")
                            if project_dir_p:
                                pfile = os.path.join(project_dir_p, f"{base_name}.aztproj")
                                pdata = {}
                                if os.path.exists(pfile):
                                    try:
                                        with open(pfile, "r", encoding="utf-8") as _pf:
                                            pdata = json.load(_pf)
                                    except Exception:
                                        pass
                                pdata["speaker_voice_map"] = self.speaker_voices[input_path]
                                pdata["voice_assignments"] = self.speaker_voices[input_path]
                                with open(pfile, "w", encoding="utf-8") as _pf:
                                    json.dump(pdata, _pf, indent=4)
                                self.write_log(f"[VOICE] Speaker voice map saved to project: {list(self.speaker_voices[input_path].keys())}")
                        except Exception as _sve:
                            self.write_log(f"[WARNING] Failed to persist speaker voice map: {_sve}")


                item["status"] = "Completed"
                item["progress"] = 1.0
                
                # Check output mode to log success path
                is_sub_only = (self.export_mode_var.get() == "subtitles_only")
                
                if result_segments:
                    engine.generate_export_report(input_path, output_path, result_segments, start_time)
                    
                    # Move files to appropriate project directories
                    try:
                        import shutil
                        import glob
                        
                        export_dir = os.path.dirname(output_path)
                        project_dir = os.path.dirname(export_dir)
                        sub_dir = os.path.join(project_dir, "subtitles")
                        log_dir = os.path.join(project_dir, "logs")
                        voice_dir = os.path.join(project_dir, "voices")
                        
                        # Move Subtitles
                        for ext in [".srt", ".vtt", ".ass"]:
                            sub_path = os.path.splitext(output_path)[0] + ext
                            if os.path.exists(sub_path):
                                dest_sub_path = os.path.join(sub_dir, os.path.basename(sub_path))
                                shutil.move(sub_path, dest_sub_path)
                                
                        # Move JSON Report to logs
                        json_path = os.path.splitext(output_path)[0] + "_report.json"
                        if os.path.exists(json_path):
                            shutil.move(json_path, os.path.join(log_dir, os.path.basename(json_path)))
                            
                        # If video only mode is enabled, move output video to base_dir and delete project_dir
                        if self.video_only_var.get():
                            parent_dir = os.path.dirname(project_dir)
                            final_video_dest = os.path.join(parent_dir, os.path.basename(output_path))
                            if os.path.exists(output_path):
                                if os.path.exists(final_video_dest):
                                    os.remove(final_video_dest)
                                shutil.move(output_path, final_video_dest)
                                output_path = final_video_dest
                            shutil.rmtree(project_dir, ignore_errors=True)
                            self.write_log(f"[INFO] Video Only Mode: Cleaned up project folder and saved video to {final_video_dest}")
                    except Exception as clean_e:
                        self.write_log(f"[WARNING] Failed to organize project files or clean up: {clean_e}")

                # Log final success logs based on mode
                if is_sub_only:
                    project_dir = item.get("project_dir", "")
                    if project_dir:
                        sub_dir = os.path.join(project_dir, "subtitles")
                        for ext in [".srt", ".vtt", ".ass"]:
                            final_sub_path = os.path.join(sub_dir, f"{base_name}_dubbed{ext}")
                            if os.path.exists(final_sub_path):
                                self.after(0, self.write_log, f"[SUCCESS] Subtitle files saved: {final_sub_path}")
                else:
                    if os.path.exists(output_path):
                        self.after(0, self.write_log, f"[SUCCESS] Final video saved: {output_path}")

                import datetime
                end_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                elapsed_sec = int(time.time() - start_time)
                elapsed_str = f"{elapsed_sec // 60}m {elapsed_sec % 60}s"
                self.after(0, self.write_log, f"[SUCCESS] Completed: {item['name']} (End Time: {end_timestamp}, Elapsed: {elapsed_str})")
                
            except Exception as e:
                item["status"] = "Error"
                self.after(0, self.write_log, f"[ERROR] Failed {item['name']}: {str(e)}")
                
            finally:
                self.after(0, self.render_queue)
                
        # Completion of all queue
        self.processing = False
        self.clear_autosave()
        self.after(0, lambda: self.btn_start.configure(state="normal", text="START DUBBING"))
        self.after(0, self.write_log, "--- Execution Queue Finished ---")
        
        # Automatically open output folders and show notification popup
        completed_folders = []
        is_sub_only = (self.export_mode_var.get() == "subtitles_only")
        
        for item in self.queue:
            if item.get("status") == "Completed" and "project_dir" in item:
                if is_sub_only:
                    folder = os.path.join(item["project_dir"], "subtitles")
                else:
                    if self.video_only_var.get():
                        folder = os.path.dirname(item["project_dir"])
                    else:
                        folder = os.path.join(item["project_dir"], "exports")
                if os.path.exists(folder) and folder not in completed_folders:
                    completed_folders.append(folder)
                    
        # Open folders
        for folder in completed_folders:
            try:
                if sys.platform == "win32":
                    os.startfile(folder)
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", folder])
                else:
                    subprocess.Popen(["xdg-open", folder])
            except Exception as e:
                self.write_log(f"[WARNING] Failed to open folder {folder}: {e}")
                
        if is_sub_only and completed_folders:
            from tkinter import messagebox
            self.after(0, lambda: messagebox.showinfo("Subtitle Only Complete", "Subtitle Only complete. Files saved to subtitles folder."))

    def cancel_processing(self):
        if not self.processing:
            return
        self.processing = False
        self.write_log("[CANCEL] Requested cancel signal. Finishing current task...")
        # Mark all pending items in queue as Cancelled
        for item in self.queue:
            if item["status"] == "Queued" or item["status"] == "Processing":
                item["status"] = "Cancelled"
        self.render_queue()

    def clone_voice_elevenlabs(self):
        key = self.entry_elevenlabs_key.get().strip()
        if not key:
            self.write_log("[ERROR] ElevenLabs API Key is required for cloning!")
            return
            
        if not self.clone_voice_wav_path or not os.path.exists(self.clone_voice_wav_path):
            self.write_log("[ERROR] Please select a reference audio file (.wav) first!")
            return
            
        voice_name = self.entry_elevenlabs_voice_id.get().strip()
        if not voice_name or (len(voice_name) == 20 and voice_name.isalnum()):
            voice_name = f"ClonedVoice_{os.path.basename(self.clone_voice_wav_path)[:15]}"
            
        self.btn_clone_elevenlabs.configure(state="disabled", text="CLONING...")
        self.write_log(f"[ElevenLabs] Uploading reference audio to clone voice as '{voice_name}'...")
        
        import threading
        thread = threading.Thread(target=self.run_elevenlabs_cloning, args=(key, voice_name, self.clone_voice_wav_path))
        thread.daemon = True
        thread.start()

    def run_elevenlabs_cloning(self, key, voice_name, wav_path):
        import requests
        try:
            url = "https://api.elevenlabs.io/v1/voices/add"
            headers = {
                "xi-api-key": key
            }
            data = {
                "name": voice_name,
                "description": "Cloned via AZT Auto-Dubber Desktop"
            }
            
            with open(wav_path, "rb") as f:
                files = {
                    "files": (os.path.basename(wav_path), f, "audio/wav")
                }
                res = requests.post(url, headers=headers, data=data, files=files, timeout=45)
                
            if res.status_code == 200:
                result_json = res.json()
                voice_id = result_json.get("voice_id", "")
                if voice_id:
                    self.after(0, self.on_elevenlabs_clone_success, voice_id, voice_name)
                else:
                    self.after(0, self.write_log, f"[ERROR] ElevenLabs cloning succeeded but no voice_id was returned: {res.text}")
                    self.after(0, self.reset_elevenlabs_clone_button)
            else:
                self.after(0, self.write_log, f"[ERROR] ElevenLabs cloning failed ({res.status_code}): {res.text}")
                self.after(0, self.reset_elevenlabs_clone_button)
        except Exception as e:
            self.after(0, self.write_log, f"[ERROR] ElevenLabs cloning exception: {e}")
            self.after(0, self.reset_elevenlabs_clone_button)

    def on_elevenlabs_clone_success(self, voice_id, voice_name):
        self.entry_elevenlabs_voice_id.delete(0, "end")
        self.entry_elevenlabs_voice_id.insert(0, voice_id)
        self.write_log(f"[SUCCESS] ElevenLabs Voice '{voice_name}' cloned successfully! ID: {voice_id}")
        self.reset_elevenlabs_clone_button()
        self.save_config()

    def reset_elevenlabs_clone_button(self):
        self.btn_clone_elevenlabs.configure(state="normal", text="🎓 Clone Voice (ElevenLabs API)")

    def get_voice_options(self):
        target_lang = self.language_menu.get()
        lang_voices = LANGUAGES_AND_VOICES.get(target_lang, {})
        
        voice_options_map = {"Use Main Config Setting": "Use Main Config Setting"}
        for gender, voice_id in lang_voices.items():
            disp = f"Edge: {gender} ({voice_id})"
            voice_options_map[disp] = voice_id
            
        if self.entry_elevenlabs_key.get().strip():
            el_voice = self.entry_elevenlabs_voice_id.get().strip()
            voice_options_map["ElevenLabs (Main Voice ID)"] = el_voice if el_voice else "ElevenLabs"
            
        if self.clone_voice_wav_path:
            voice_options_map["Local WAV Cloning Reference"] = self.clone_voice_wav_path
            
        if self.lora_weights_path:
            voice_options_map["Local LoRA Model Checkpoint"] = self.lora_weights_path
            
        custom_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices", "custom")
        if os.path.exists(custom_dir):
            import glob
            for custom_pth in glob.glob(os.path.join(custom_dir, "*.pth")):
                custom_name = os.path.splitext(os.path.basename(custom_pth))[0]
                disp_name = f"Custom LoRA: {custom_name}"
                voice_options_map[disp_name] = custom_pth
                
        return voice_options_map

    def update_video_selector_values(self):
        video_paths = [item["path"] for item in self.queue]
        if not video_paths:
            self.video_sel_menu.configure(values=["No Videos loaded"])
            self.video_sel_menu.set("No Videos loaded")
            self.selected_video_path = ""
            self.render_speaker_mapping()
            return
            
        self.selector_path_map = {truncate_path(p): p for p in video_paths}
        display_names = list(self.selector_path_map.keys())
        
        self.video_sel_menu.configure(values=display_names)
        
        if self.selected_video_path not in video_paths:
            self.selected_video_path = video_paths[0]
            
        selected_display = ""
        for disp, path in self.selector_path_map.items():
            if path == self.selected_video_path:
                selected_display = disp
                break
        if selected_display:
            self.video_sel_menu.set(selected_display)
        else:
            self.video_sel_menu.set(display_names[0])
            self.selected_video_path = video_paths[0]
            
        self.render_speaker_mapping()

    def on_assignment_video_changed(self, display_name):
        path = getattr(self, "selector_path_map", {}).get(display_name, "")
        if path:
            self.selected_video_path = path
            self.render_speaker_mapping()

    def render_speaker_mapping(self):
        for widget in self.speaker_mapping_inner.winfo_children():
            widget.destroy()
            
        path = self.selected_video_path
        
        # Update duration label
        if hasattr(self, "lbl_video_duration"):
            if path and os.path.exists(path):
                dur = self.get_video_duration(path)
                if dur > 0:
                    dur_str = f"Duration: {int(dur // 60)}m {int(dur % 60)}s"
                else:
                    dur_str = "Duration: N/A"
            else:
                dur_str = "Duration: N/A"
            self.lbl_video_duration.configure(text=dur_str)
            
        if not path:
            lbl = ctk.CTkLabel(self.speaker_mapping_inner, text="No target video selected", font=ctk.CTkFont(size=11), text_color=TEXT_GRAY)
            lbl.pack(pady=10)
            return
            
        speakers = self.detected_speakers.get(path, [])
        if not speakers and path in self.speaker_voices and self.speaker_voices[path]:
            speakers = sorted(list(self.speaker_voices[path].keys()))
            self.detected_speakers[path] = speakers
            
        if not speakers:
            lbl = ctk.CTkLabel(self.speaker_mapping_inner, text="No speakers detected yet.\nClick 'Detect Speakers' above to analyze.", font=ctk.CTkFont(size=11), text_color=TEXT_GRAY)
            lbl.pack(pady=10)
            return
            
        hdr = ctk.CTkFrame(self.speaker_mapping_inner, fg_color="transparent")
        hdr.pack(fill="x", pady=2)
        ctk.CTkLabel(hdr, text="SPEAKER NAME", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD, width=120, anchor="w").pack(side="left")
        ctk.CTkLabel(hdr, text="ASSIGNED VOICE / CONFIG", font=ctk.CTkFont(size=10, weight="bold"), text_color=GOLD, width=180, anchor="w").pack(side="left", padx=5)
        
        target_lang = self.language_menu.get()
        lang_voices = LANGUAGES_AND_VOICES.get(target_lang, {})
        
        voice_options_map = {"Use Main Config Setting": "Use Main Config Setting"}
        for gender, voice_id in lang_voices.items():
            disp = f"Edge: {gender} ({voice_id})"
            voice_options_map[disp] = voice_id
            
        if self.entry_elevenlabs_key.get().strip():
            el_voice = self.entry_elevenlabs_voice_id.get().strip()
            voice_options_map["ElevenLabs (Main Voice ID)"] = el_voice if el_voice else "ElevenLabs"
            
        if self.clone_voice_wav_path:
            voice_options_map["Local WAV Cloning Reference"] = self.clone_voice_wav_path
            
        if self.lora_weights_path:
            voice_options_map["Local LoRA Model Checkpoint"] = self.lora_weights_path
            
        if not hasattr(self, "speaker_voice_path_map"):
            self.speaker_voice_path_map = {}
            
        custom_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices", "custom")
        if os.path.exists(custom_dir):
            import glob
            for custom_pth in glob.glob(os.path.join(custom_dir, "*.pth")):
                custom_name = os.path.splitext(os.path.basename(custom_pth))[0]
                disp_name = f"Custom LoRA: {custom_name}"
                voice_options_map[disp_name] = custom_pth
                for spk in speakers:
                    self.speaker_voice_path_map[(path, spk, disp_name)] = custom_pth
                    
        # Get characters
        char_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "characters")
        if os.path.exists(char_dir):
            for filename in os.listdir(char_dir):
                if filename.endswith(".json"):
                    char_name = os.path.splitext(filename)[0]
                    disp_name = f"Character: {char_name}"
                    voice_options_map[disp_name] = disp_name
                    for spk in speakers:
                        self.speaker_voice_path_map[(path, spk, disp_name)] = disp_name
            
        if path not in self.speaker_voices or not self.speaker_voices[path]:
            self.speaker_voices[path] = {}
            # Try to load existing speaker voice map from project file if it exists
            try:
                base_name = os.path.splitext(os.path.basename(path))[0]
                dir_name = os.path.dirname(path)
                if self.dest_mode_var.get() == "auto":
                    base_dir = dir_name
                else:
                    base_dir = self.custom_output_folder_path if self.custom_output_folder_path else dir_name
                project_dir = os.path.join(base_dir, f"{base_name}_Project")
                project_file = os.path.join(project_dir, f"{base_name}.aztproj")
                if os.path.exists(project_file):
                    with open(project_file, "r", encoding="utf-8") as pf:
                        proj_data = json.load(pf)
                    v_map = proj_data.get("speaker_voice_map") or proj_data.get("voice_assignments") or {}
                    if v_map:
                        self.speaker_voices[path] = v_map
                        self.write_log(f"[VOICE] Loaded saved speaker voice map from project: {base_name}.aztproj")
            except Exception as le:
                self.write_log(f"[WARNING] Failed to load speaker voice map from project: {le}")

        if path in self.speaker_voices:
            for spk, path_val in self.speaker_voices[path].items():
                if isinstance(path_val, str) and os.path.exists(path_val):
                    disp_path = truncate_path(path_val, max_len=25)
                    voice_options_map[disp_path] = path_val
                    self.speaker_voice_path_map[(path, spk, disp_path)] = path_val
                    
        dropdown_options = list(voice_options_map.keys())
        dropdown_options.append("Browse Reference Audio (.wav)...")
        dropdown_options.append("Browse LoRA Checkpoint (.pth)...")
            
        # Load character names list dynamically
        char_list = []
        char_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "characters")
        if os.path.exists(char_dir):
            for filename in os.listdir(char_dir):
                if filename.endswith(".json"):
                    char_list.append(os.path.splitext(filename)[0])
        char_list.sort()

        for spk in speakers:
            row = ctk.CTkFrame(self.speaker_mapping_inner, fg_color="transparent")
            row.pack(fill="x", pady=3)
            
            # Character Name (Editable Combobox)
            spk_combo = ctk.CTkComboBox(
                row,
                values=[spk] + char_list,
                width=110,
                height=24,
                font=ctk.CTkFont(size=11),
                command=lambda val, s=spk: self.on_speaker_character_changed(s, val)
            )
            spk_combo.pack(side="left")
            spk_combo.set(spk)
            
            curr_val = self.speaker_voices[path].get(spk, "Use Main Config Setting")
            
            display_val = "Use Main Config Setting"
            for disp, val in voice_options_map.items():
                if isinstance(curr_val, dict):
                    if val == curr_val.get("voice"):
                        display_val = disp
                        break
                else:
                    if val == curr_val:
                        display_val = disp
                        break
                    
            if display_val == "Use Main Config Setting" and curr_val != "Use Main Config Setting":
                curr_val_str = curr_val.get("voice", "") if isinstance(curr_val, dict) else curr_val
                if not curr_val_str:
                    curr_val_str = "Use Main Config Setting"
                
                if curr_val_str != "Use Main Config Setting":
                    if isinstance(curr_val_str, str) and os.path.exists(curr_val_str):
                        disp_path = truncate_path(curr_val_str, max_len=25)
                        voice_options_map[disp_path] = curr_val
                        self.speaker_voice_path_map[(path, spk, disp_path)] = curr_val
                        display_val = disp_path
                        if disp_path not in dropdown_options:
                            dropdown_options.insert(1, disp_path)
                    else:
                        voice_options_map[curr_val_str] = curr_val
                        display_val = curr_val_str
                        if curr_val_str not in dropdown_options:
                            dropdown_options.insert(1, curr_val_str)
            
            # Gender Indicator
            gender_val = self.get_gender_for_voice(curr_val)
            lbl_gender = ctk.CTkLabel(row, text=f"({gender_val})", font=ctk.CTkFont(size=10, slant="italic"), text_color=TEXT_GRAY, width=50)
            lbl_gender.pack(side="left", padx=2)
            
            # Preview Button
            btn_preview = ctk.CTkButton(
                row, 
                text="▶ Preview", 
                width=65, 
                height=24, 
                font=ctk.CTkFont(size=10, weight="bold"),
                command=lambda s=spk, v=curr_val: self.preview_speaker_voice(s, v)
            )
            btn_preview.pack(side="left", padx=2)
                        
            opt_menu = ctk.CTkOptionMenu(
                row, 
                values=dropdown_options, 
                width=160, 
                command=lambda val, s=spk, p=path: self.on_speaker_voice_changed(p, s, val)
            )
            opt_menu.pack(side="left", padx=5)
            opt_menu.set(display_val)

    def on_speaker_voice_changed(self, video_path, speaker_name, value):
        if value == "Browse Reference Audio (.wav)...":
            filename = filedialog.askopenfilename(
                title="Select Reference Audio (.wav) for " + speaker_name,
                filetypes=[("WAV Audio Files", "*.wav")]
            )
            if filename:
                self.speaker_voices[video_path][speaker_name] = filename
                self.character_memory[speaker_name] = filename
                self.save_character_memory()
            else:
                self.speaker_voices[video_path][speaker_name] = "Use Main Config Setting"
            self.autosave_project()
            self.render_speaker_mapping()
            
        elif value == "Browse LoRA Checkpoint (.pth)...":
            filename = filedialog.askopenfilename(
                title="Select LoRA Checkpoint (.pth) for " + speaker_name,
                filetypes=[("PyTorch Checkpoints", "*.pth")]
            )
            if filename:
                self.speaker_voices[video_path][speaker_name] = filename
                self.character_memory[speaker_name] = filename
                self.save_character_memory()
            else:
                self.speaker_voices[video_path][speaker_name] = "Use Main Config Setting"
            self.autosave_project()
            self.render_speaker_mapping()
            
        else:
            if value == "Use Main Config Setting":
                if speaker_name in self.speaker_voices[video_path]:
                    del self.speaker_voices[video_path][speaker_name]
            elif value == "ElevenLabs (Main Voice ID)":
                el_voice = self.entry_elevenlabs_voice_id.get().strip()
                self.speaker_voices[video_path][speaker_name] = el_voice if el_voice else "ElevenLabs"
            elif value == "Local WAV Cloning Reference":
                self.speaker_voices[video_path][speaker_name] = self.clone_voice_wav_path
            elif value == "Local LoRA Model Checkpoint":
                self.speaker_voices[video_path][speaker_name] = self.lora_weights_path
            elif value.startswith("Edge:"):
                import re
                match = re.search(r'\(([^)]+)\)', value)
                if match:
                    self.speaker_voices[video_path][speaker_name] = match.group(1)
                else:
                    self.speaker_voices[video_path][speaker_name] = value
            else:
                actual_path = getattr(self, "speaker_voice_path_map", {}).get((video_path, speaker_name, value), value)
                self.speaker_voices[video_path][speaker_name] = actual_path
                
            # Update character memory
            if video_path in self.speaker_voices and speaker_name in self.speaker_voices[video_path]:
                val_to_save = self.speaker_voices[video_path][speaker_name]
                self.character_memory[speaker_name] = val_to_save
                self.save_character_memory()
            
            self.autosave_project()
            self.render_speaker_mapping()

    def open_character_studio(self):
        CharacterStudioWindow(self)

    def open_character_translation_table(self):
        path = self.get_active_video_path()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Warning", "Please select a video from the queue first.")
            return
            
        if path not in self.translated_cache or not self.translated_cache[path]:
            self.write_log("[ERROR] No dialogue data available. Please click 'Detect Speakers' first.")
            return
            
        CharacterTranslationTableWindow(self, path)


    def on_captions_toggle(self):
        is_enabled = self.captions_enabled_var.get()
        state = "normal" if is_enabled else "disabled"
        
        self.cb_gen_srt.configure(state=state)
        self.cb_gen_vtt.configure(state=state)
        self.cb_gen_ass.configure(state=state)
        self.rb_dubbed.configure(state=state)
        self.rb_dubbed_burned.configure(state=state)
        self.rb_burned_original.configure(state=state)
        self.rb_sub_only.configure(state=state)
        
        if is_enabled:
            # Auto-select SRT if none are selected
            if not self.generate_srt_var.get() and not self.generate_vtt_var.get() and not self.generate_ass_var.get():
                self.generate_srt_var.set(True)
        self.save_config()

    def on_export_mode_changed(self):
        mode = self.export_mode_var.get()
        if mode == "subtitles_only":
            self.subtitle_only_var.set(True)
            self.burn_subtitles_var.set(False)
            self.write_log("[INFO] SRT Only mode selected. Subtitle files only. Voice synthesis and video merging will be skipped.")
            from tkinter import messagebox
            messagebox.showwarning("Subtitles Info", "SRT is a separate subtitle file. Enable Burn Into Video to see subtitles inside MP4.")
        elif mode == "burned_original":
            self.subtitle_only_var.set(False)
            self.burn_subtitles_var.set(True)
            self.write_log("[INFO] Burn Subtitle Video mode selected. Captions will be burned into output video (original audio).")
        elif mode == "dubbed_burned":
            self.subtitle_only_var.set(False)
            self.burn_subtitles_var.set(True)
            self.write_log("[INFO] Dubbed Video + Burn Subtitle mode selected. Voice will be synthesized and mixed, and subtitles burned.")
        else: # "dubbed"
            self.subtitle_only_var.set(False)
            self.burn_subtitles_var.set(False)
            self.write_log("[INFO] Dubbed Video mode selected. Voice will be synthesized and mixed (no burned subtitles).")
            
        self.config["subtitle_only"] = self.subtitle_only_var.get()
        self.config["burn_subtitles"] = self.burn_subtitles_var.get()
        self.save_config()
        self.toggle_mode_widgets()

    def toggle_mode_widgets(self):
        mode = self.export_mode_var.get()
        if mode == "subtitles_only":
            if hasattr(self, 'cb_watermark'):
                self.cb_watermark.configure(state="disabled")
            if hasattr(self, 'cb_text_overlay'):
                self.cb_text_overlay.configure(state="disabled")
            if hasattr(self, 'cb_video_only'):
                self.cb_video_only.configure(state="disabled")
        else:
            if hasattr(self, 'cb_watermark'):
                self.cb_watermark.configure(state="normal")
            if hasattr(self, 'cb_text_overlay'):
                self.cb_text_overlay.configure(state="normal")
            if hasattr(self, 'cb_video_only'):
                self.cb_video_only.configure(state="normal")

    def on_subtitle_only_toggle(self):
        pass

    def on_burn_subtitles_toggle(self):
        pass

    def on_audio_profile_changed(self, profile):
        # Determine preset variables: (preserve_music, preserve_sfx, ducking, voice_norm, remove_dialogue)
        presets = {
            "Auto":                 (True,  True,  True,  True,  True),
            "Professional Dub Mode":(True,  True,  True,  True,  True),
            "Documentary":          (True,  True,  True,  True,  True),
            "Podcast":              (False, False, False, True,  True),
            "Music Video":          (True,  False, True,  True,  True),
            "Custom":               (None,  None,  None,  None,  None)
        }
        
        preset = presets.get(profile, presets["Auto"])
        
        # Lock/unlock state depending on profile
        state = "normal" if profile == "Custom" else "disabled"
        
        if preset[0] is not None:
            # Set checkbox variables
            if hasattr(self, 'preserve_music_var'): self.preserve_music_var.set(preset[0])
            if hasattr(self, 'preserve_sfx_var'): self.preserve_sfx_var.set(preset[1])
            if hasattr(self, 'ducking_var'): self.ducking_var.set(preset[2])
            if hasattr(self, 'voice_norm_var'): self.voice_norm_var.set(preset[3])
            if hasattr(self, 'remove_dialogue_var'): self.remove_dialogue_var.set(preset[4])

        # Enable or disable checkboxes
        checkboxes = ['cb_ducking', 'cb_preserve_music', 'cb_preserve_sfx', 'cb_voice_norm', 'cb_remove_dialogue']
        for cb_name in checkboxes:
            if hasattr(self, cb_name):
                getattr(self, cb_name).configure(state=state)
                
        # Handle background volume slider visibility
        has_bg = False
        if profile == "Custom":
            has_bg = (self.preserve_music_var.get() or self.preserve_sfx_var.get())
        elif profile != "Podcast":
            has_bg = True
            
        if has_bg:
            try:
                self.bg_volume_frame.pack(side="left", padx=5)
            except Exception:
                pass
        else:
            try:
                self.bg_volume_frame.pack_forget()
            except Exception:
                pass

        # Update description card
        if hasattr(self, 'lbl_profile_desc') and hasattr(self, 'lbl_profile_details'):
            descriptions = {
                "Auto": "Automatically select the best audio profile based on background analysis.",
                "Professional Dub Mode": "Keep music and sound effects. Replace only spoken dialogue.",
                "Documentary": "Balanced blend of original background and clear voiceover.",
                "Podcast": "Clean voice-only focus. Complete background removal.",
                "Music Video": "High-fidelity music focus. Keep original music, remove/duck effects.",
                "Custom": "Fully customizable audio mixing parameters."
            }
            
            music_state = "✓ Preserved" if (hasattr(self, 'preserve_music_var') and self.preserve_music_var.get()) else "✗ Removed"
            sfx_state = "✓ Preserved" if (hasattr(self, 'preserve_sfx_var') and self.preserve_sfx_var.get()) else "✗ Removed"
            dialogue_state = "✗ Removed" if (hasattr(self, 'remove_dialogue_var') and self.remove_dialogue_var.get()) else "✓ Kept"
            
            details = {
                "Auto": "Music: ✓ Preserved\nEffects: ✓ Preserved\nOriginal Dialogue: ✗ Removed\nDubbed Dialogue: ✓ Added",
                "Professional Dub Mode": "Music: ✓ Preserved\nEffects: ✓ Preserved\nOriginal Dialogue: ✗ Removed\nDubbed Dialogue: ✓ Added",
                "Documentary": "Music: ✓ Preserved\nEffects: ✓ Preserved\nOriginal Dialogue: ⚠ Attenuated\nDubbed Dialogue: ✓ Added",
                "Podcast": "Music: ✗ Removed\nEffects: ✗ Removed\nOriginal Dialogue: ✗ Removed\nDubbed Dialogue: ✓ Added",
                "Music Video": "Music: ✓ Preserved\nEffects: ✗ Removed\nOriginal Dialogue: ✗ Removed\nDubbed Dialogue: ✓ Added",
                "Custom": f"Music: {music_state}\nEffects: {sfx_state}\nOriginal Dialogue: {dialogue_state}\nDubbed Dialogue: ✓ Added"
            }
            
            self.lbl_profile_desc.configure(text=descriptions.get(profile, ""))
            self.lbl_profile_details.configure(text=details.get(profile, ""))

        self.config["bg_audio_mode"] = profile
        self.save_config()

    def on_custom_checkbox_changed(self):
        if self.bg_audio_mode_menu.get() == "Custom":
            has_bg = (self.preserve_music_var.get() or self.preserve_sfx_var.get())
            if has_bg:
                try:
                    self.bg_volume_frame.pack(side="left", padx=5)
                except Exception:
                    pass
            else:
                try:
                    self.bg_volume_frame.pack_forget()
                except Exception:
                    pass
            # Update custom description card details
            if hasattr(self, 'lbl_profile_details'):
                music_state = "✓ Preserved" if (hasattr(self, 'preserve_music_var') and self.preserve_music_var.get()) else "✗ Removed"
                sfx_state = "✓ Preserved" if (hasattr(self, 'preserve_sfx_var') and self.preserve_sfx_var.get()) else "✗ Removed"
                dialogue_state = "✗ Removed" if (hasattr(self, 'remove_dialogue_var') and self.remove_dialogue_var.get()) else "✓ Kept"
                self.lbl_profile_details.configure(text=f"Music: {music_state}\nEffects: {sfx_state}\nOriginal Dialogue: {dialogue_state}\nDubbed Dialogue: ✓ Added")
        self.save_config()

    def on_bg_volume_changed(self, val):
        pct = int(val)
        self.lbl_bg_volume.configure(text=f"Vol: {pct}%")
        self.config["bg_audio_volume_pct"] = pct
        # We don't save config on every tick to avoid IO, but we can do it if needed.
        

    def get_active_video_path(self):
        """Reliable active-video resolver with priority chain:
        1. selected_video_path (if valid)
        2. first checked queue item
        3. first item in queue
        4. None
        """
        # Priority 1: selected video if it still exists on disk
        path = getattr(self, "selected_video_path", "")
        if path and os.path.exists(path):
            return path

        # Priority 2: first checked/queued item
        for item in getattr(self, "queue", []):
            if item.get("status") in ("Queued", "Processing", "Completed"):
                p = item.get("path", "")
                if p and os.path.exists(p):
                    self.selected_video_path = p
                    self.write_log(f"[UI] Active video selected: {p}")
                    return p

        # Priority 3: first item in queue regardless of status
        for item in getattr(self, "queue", []):
            p = item.get("path", "")
            if p and os.path.exists(p):
                self.selected_video_path = p
                self.write_log(f"[UI] Active video selected: {p}")
                return p

        return None

    def _require_video(self, action_name="this action"):
        """Returns video path if valid, else shows warning and returns None."""
        video_path = self.get_active_video_path()
        if not video_path or not os.path.exists(video_path):
            messagebox.showwarning(
                "No Video Selected",
                f"Please add a video to the queue and select it before using {action_name}."
            )
            return None
        return video_path

    def load_pil_font_helper(self, font_name, size, bold=True, text="", writing_system=""):
        import os
        from PIL import ImageFont
        import font_manager
        
        if font_manager.has_khmer_text(text) or writing_system == "khmer":
            khmer_font = font_manager.get_khmer_font(font_name)
            path = font_manager.get_khmer_font_path(khmer_font)
            if path:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass

        # Search patterns for CJK and standard fonts
        font_files = []
        if writing_system in ("cjk", "hangul") or any(ord(c) > 0x3000 for c in text):
            font_files = [
                "NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf", 
                "NotoSansCJKjp-Regular.otf", "NotoSansCJKkr-Regular.otf",
                "msyh.ttc", "meiryo.ttc", "malgun.ttf", "simsun.ttc"
            ]
        else:
            font_files = ["arial.ttf", "NotoSans-Regular.ttf", "segoeui.ttf"]
            
        font_map = {
            "arial": "arialbd.ttf" if bold else "arial.ttf",
            "segoe ui": "segoeuib.ttf" if bold else "segoeui.ttf",
            "georgia": "georgiab.ttf" if bold else "georgia.ttf",
            "times new roman": "timesbd.ttf" if bold else "times.ttf",
            "courier new": "courbd.ttf" if bold else "cour.ttf",
            "impact": "impact.ttf",
            "verdana": "verdanab.ttf" if bold else "verdana.ttf"
        }
        
        # Insert requested font at top
        if font_name.lower() in font_map:
            font_files.insert(0, font_map[font_name.lower()])
        else:
            font_files.insert(0, font_name + ".ttf")
            font_files.insert(1, font_name + ".ttc")
            
        bundled_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
        font_paths = [bundled_dir, "C:\\Windows\\Fonts"]
        
        for path in font_paths:
            for f in font_files:
                p = os.path.join(path, f)
                if os.path.exists(p):
                    try:
                        return ImageFont.truetype(p, size)
                    except Exception:
                        pass
        try:
            return ImageFont.load_default()
        except Exception:
            return None

    def render_subtitle_on_frame(self, pil_img, text_val):
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
        import font_manager
        from language_registry import get_writing_system
        
        vw, vh = pil_img.size
        draw_pil = ImageDraw.Draw(pil_img)
        
        # Proportional scale factor based on standard 1280x720 video layout
        scale_factor = vw / 1280.0
        
        # Get settings from self.config
        font_family = self.config.get("sub_font_family", "Arial")
        font_size = int(self.config.get("sub_font_size", 20))
        fs_preview = max(8, int(font_size * scale_factor))
        padding = int(self.config.get("sub_bg_padding", 10))
        padding_preview = max(2, int(padding * scale_factor))
        
        align = self.config.get("sub_alignment", "Center").lower()
        pos = self.config.get("sub_position", "Bottom").lower()
        
        # Safe margins (5% margin)
        margin_x = int(vw * 0.05)
        margin_y = int(vh * 0.05)
        
        # Resolve writing system
        target_lang = self.language_menu.get()
        writing_system = get_writing_system(target_lang)
        is_cjk = writing_system in ("cjk", "hangul")
        
        # Load font
        font_pil = self.load_pil_font_helper(font_family, fs_preview, bold=True, text=text_val, writing_system=writing_system)
        
        def get_text_width(draw, text_v, font):
            if hasattr(draw, "textlength"):
                return draw.textlength(text_v, font=font)
            else:
                bbox = font.getbbox(text_v) if hasattr(font, "getbbox") else (0, 0, len(text_v)*6, 10)
                return bbox[2] - bbox[0]
                
        # Line wrapping estimation for preview
        if self.config.get("sub_anim_wrap", True):
            if is_cjk:
                words = list(text_val.strip())
            else:
                words = text_val.split()
            wrapped_lines = []
            current_line = []
            for w in words:
                current_line.append(w)
                if is_cjk:
                    # character limit for wrapping
                    limit_chars = int(self.config.get("sub_anim_max_words", 10))
                    if len(current_line) >= limit_chars:
                        wrapped_lines.append("".join(current_line))
                        current_line = []
                else:
                    if len(current_line) >= int(self.config.get("sub_anim_max_words", 10)) or len(" ".join(current_line)) > 42:
                        wrapped_lines.append(" ".join(current_line))
                        current_line = []
            if current_line:
                if is_cjk:
                    wrapped_lines.append("".join(current_line))
                else:
                    wrapped_lines.append(" ".join(current_line))
            preview_lines = wrapped_lines
        else:
            preview_lines = text_val.splitlines()
            if not preview_lines:
                preview_lines = [text_val]
                
        num_lines = len(preview_lines)
        
        max_line_width_px = 0
        if preview_lines:
            for l in preview_lines:
                w_px = get_text_width(draw_pil, l, font_pil)
                if w_px > max_line_width_px:
                    max_line_width_px = w_px
                    
        box_w = int(max_line_width_px) + 2 * padding_preview
        box_h = int(num_lines * fs_preview * 1.3) + 2 * padding_preview
        
        bg_width_mode = self.config.get("sub_bg_width", "Auto")
        bg_mode = self.config.get("sub_bg_mode", "None")
        
        if bg_width_mode == "Full Width" or bg_mode == "Full Width Blur Bar":
            box_w = vw - 2 * margin_x
            cx = vw / 2
        else:
            if align == "left":
                cx = margin_x + box_w / 2
            elif align == "right":
                cx = vw - margin_x - box_w / 2
            else:
                cx = vw / 2
                
        if pos == "top":
            cy = margin_y + box_h / 2
        elif pos == "middle":
            cy = vh / 2
        else:
            cy = vh - margin_y - box_h / 2
            
        x1 = max(10, int(cx - box_w / 2))
        x2 = min(vw - 10, int(cx + box_w / 2))
        y1 = max(10, int(cy - box_h / 2))
        y2 = min(vh - 10, int(cy + box_h / 2))
        
        opacity = int(self.config.get("sub_bg_opacity", 50)) / 100.0
        radius = int(self.config.get("sub_bg_radius", 10))
        radius_preview = max(0, int(radius * scale_factor))
        blur_strength = int(self.config.get("sub_bg_blur_strength", 15))
        blur_strength_preview = max(0, int(blur_strength * scale_factor))
        
        # 1. Preview background modes (Blur Box, Solid, Transparent, None)
        if bg_mode in ["Blur Box", "Full Width Blur Bar"] and blur_strength_preview > 0:
            box_region = pil_img.crop((x1, y1, x2, y2))
            box_region = box_region.filter(ImageFilter.GaussianBlur(radius=blur_strength_preview))
            tint_layer = Image.new("RGBA", box_region.size, (0, 0, 0, int(opacity * 255)))
            box_composite = Image.alpha_composite(box_region.convert("RGBA"), tint_layer)
            
            mask = Image.new("L", box_region.size, 0)
            mask_draw = ImageDraw.Draw(mask)
            mask_draw.rounded_rectangle([0, 0, box_region.size[0], box_region.size[1]], radius=radius_preview, fill=255)
            pil_img.paste(box_composite, (x1, y1), mask)
            
        elif bg_mode in ["Solid Box", "Transparent Box"] or (bg_mode in ["Blur Box", "Full Width Blur Bar"] and blur_strength_preview <= 0):
            overlay = Image.new("RGBA", (vw, vh))
            overlay_draw = ImageDraw.Draw(overlay)
            box_alpha = 255 if bg_mode == "Solid Box" else int(opacity * 255)
            overlay_draw.rounded_rectangle([x1, y1, x2, y2], radius=radius_preview, fill=(0, 0, 0, box_alpha), outline=(68, 68, 68, 255))
            pil_img.paste(overlay, (0, 0), overlay)
            
        # Draw subtitles
        draw_pil_subs = ImageDraw.Draw(pil_img)
        text_color_val = self.config.get("sub_text_color", "White")
        outline_color_val = self.config.get("sub_outline_color", "Black")
        
        c_fill = text_color_val if text_color_val.startswith("#") else text_color_val.lower()
        c_outline = outline_color_val if outline_color_val.startswith("#") else outline_color_val.lower()
        
        try:
            out_w = int(self.config.get("sub_outline_width", 2))
        except Exception:
            out_w = 0
        out_w_preview = max(0, int(out_w * scale_factor))
        
        try:
            shadow_d = int(self.config.get("sub_shadow", 1))
        except Exception:
            shadow_d = 0
        shadow_d_preview = max(0, int(shadow_d * scale_factor))
        
        # Render text lines
        y_offset_line = y1 + padding_preview
        for l in preview_lines:
            w_line = get_text_width(draw_pil_subs, l, font_pil)
            if align == "left":
                x_text = x1 + padding_preview
            elif align == "right":
                x_text = x2 - padding_preview - w_line
            else:
                x_text = cx - w_line / 2
                
            # Draw shadow
            if shadow_d_preview > 0:
                draw_pil_subs.text((x_text + shadow_d_preview, y_offset_line + shadow_d_preview), l, fill=(0,0,0,255), font=font_pil)
                
            # Draw outline and text
            if out_w_preview > 0:
                draw_pil_subs.text((x_text, y_offset_line), l, fill=c_fill, font=font_pil, stroke_width=out_w_preview, stroke_fill=c_outline)
            else:
                draw_pil_subs.text((x_text, y_offset_line), l, fill=c_fill, font=font_pil)
                
            y_offset_line += int(fs_preview * 1.3)

    def preview_subtitle(self):
        video_path = self._require_video("Preview Subtitle")
        if not video_path:
            return
        from PIL import Image, ImageTk
        import subprocess
        
        duration = self.get_video_duration(video_path)
        mid_time = duration / 2.0 if duration > 0 else 0.0
        
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
        os.makedirs(temp_dir, exist_ok=True)
        temp_frame_path = os.path.join(temp_dir, "preview_subtitle_frame.png")
        
        ffmpeg_p = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
        cmd = [ffmpeg_p, "-y", "-ss", f"{mid_time:.3f}", "-i", video_path, "-vframes", "1", temp_frame_path]
        
        ret = False
        try:
            res = process_manager.run_ffmpeg(cmd, log_callback=None, timeout=5)
            if res.returncode == 0 and os.path.exists(temp_frame_path):
                pil_img = Image.open(temp_frame_path).copy().convert("RGB")
                ret = True
        except Exception as e:
            self.write_log(f"[WARNING] FFmpeg frame extraction failed: {e}")
            
        if not ret:
            # Fallback to dark placeholder
            pil_img = Image.new("RGB", (1280, 720), (30, 30, 30))
        
        vw, vh = pil_img.size
        
        # Draw subtitles
        if self.captions_enabled_var.get():
            txt = "Sample Caption Text Layer"
            segments = self.translated_cache.get(video_path, [])
            if segments:
                # Find the segment closest to mid_time or first segment
                txt = segments[0].get("text", "Sample Caption Text Layer")
                for seg in segments:
                    if seg.get("start", 0.0) <= mid_time <= seg.get("end", 0.0):
                        txt = seg.get("text", "")
                        break
            self.render_subtitle_on_frame(pil_img, txt)
            
        # Show Window
        win = ctk.CTkToplevel(self)
        win.title("Preview Subtitle Style")
        win.geometry(f"{vw//2}x{vh//2}")
        
        pil_resized = pil_img.resize((vw//2, vh//2), Image.LANCZOS)
        ctk_img = ctk.CTkImage(light_image=pil_resized, size=(vw//2, vh//2))
        
        lbl = ctk.CTkLabel(win, image=ctk_img, text="")
        lbl.image = ctk_img
        lbl.pack(fill="both", expand=True)

    def preview_burn_in_main(self):
        video_path = self._require_video("Preview Burn-in")
        if not video_path:
            return
        
        segments = self.translated_cache.get(video_path, [])
        if not segments:
            # Try transcribing first
            self.write_log("[ERROR] Dialogue data is not yet loaded. Please run 'Detect Speakers' or transcribe first.")
            messagebox.showwarning("Warning", "Dialogue data is not yet loaded. Please run 'Detect Speakers' first.")
            return
            
        first_seg = None
        for s in segments:
            if s.get("text", "").strip():
                first_seg = s
                break
                
        if not first_seg:
            messagebox.showerror("Preview Error", "No dialogue lines available for burning subtitle.")
            return
            
        start_time = first_seg["start"]
        slice_start = max(0.0, start_time - 1.0)
        
        self.btn_preview_burn.configure(state="disabled", text="⏳ Rendering...")
        self.update()
        
        import threading
        import time
        def render_thread():
            try:
                temp_dir = "temp"
                os.makedirs(temp_dir, exist_ok=True)
                
                slice_subs = "temp/preview_burn_main_subs.ass"
                output_preview = f"temp/preview_burn_main_{int(time.time())}.mp4"
                
                shifted_segs = []
                for s in segments:
                    shifted_segs.append({
                        "start": max(0.0, s["start"] - slice_start),
                        "end": max(0.0, s["end"] - slice_start),
                        "text": s.get("text", "")
                    })
                
                from dubber_core import DubbingEngine
                dummy_engine = DubbingEngine(
                    api_key="dummy",
                    target_lang=self.language_menu.get(),
                    tts_voice="dummy",
                    sub_font_family=self.config.get("sub_font_family", "Arial"),
                    sub_font_size=int(self.config.get("sub_font_size", 20)),
                    sub_text_color=self.config.get("sub_text_color", "White"),
                    sub_outline_color=self.config.get("sub_outline_color", "Black"),
                    sub_outline_width=int(self.config.get("sub_outline_width", 2)),
                    sub_shadow=int(self.config.get("sub_shadow", 1)),
                    sub_bg_box=False,
                    sub_opacity=1.0,
                    sub_position=self.config.get("sub_position", "Bottom"),
                    sub_alignment=self.config.get("sub_alignment", "Center"),
                    generate_ass=True,
                    sub_bg_mode=self.config.get("sub_bg_mode", "None"),
                    sub_bg_blur_strength=int(self.config.get("sub_bg_blur_strength", 15)),
                    sub_bg_opacity=int(self.config.get("sub_bg_opacity", 50)),
                    sub_bg_radius=int(self.config.get("sub_bg_radius", 10)),
                    sub_bg_padding=int(self.config.get("sub_bg_padding", 10)),
                    sub_bg_width=self.config.get("sub_bg_width", "Auto"),
                    sub_anim_mode=self.config.get("sub_anim_mode", "Static"),
                    sub_anim_highlight_color=self.config.get("sub_anim_highlight_color", "Yellow"),
                    sub_anim_word_scale=int(self.config.get("sub_anim_word_scale", 100)),
                    sub_anim_speed=float(self.config.get("sub_anim_speed", 1.0)),
                    sub_anim_fade_duration=int(self.config.get("sub_anim_fade_duration", 300)),
                    sub_anim_max_words=int(self.config.get("sub_anim_max_words", 10)),
                    sub_anim_wrap=self.config.get("sub_anim_wrap", True)
                )
                
                dummy_engine.write_ass(shifted_segs, slice_subs)
                
                vw, vh = dummy_engine.get_video_resolution(video_path)
                blur_filter = dummy_engine.get_blur_overlay_filter(shifted_segs, vw, vh)
                
                escaped_path = slice_subs.replace("\\", "/").replace(":", "\\:")
                sub_filter = f"subtitles=filename='{escaped_path}'"
                
                ffmpeg_path = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
                
                cmd = [
                    ffmpeg_path, "-y",
                    "-ss", f"{slice_start:.3f}",
                    "-t", "10.0",
                    "-i", video_path
                ]
                
                if blur_filter:
                    cmd.extend(["-filter_complex", f"{blur_filter};[out_blur]{sub_filter}[out_v]", "-map", "[out_v]", "-map", "0:a?"])
                else:
                    cmd.extend(["-vf", sub_filter])
                    
                cmd.extend([
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-c:a", "aac",
                    output_preview
                ])
                
                result = process_manager.run_ffmpeg(cmd, log_callback=self.write_log)
                if result.returncode != 0:
                    raise RuntimeError(result.stdout)
                    
                self.after(0, lambda: BuiltInVideoPlayer(self, output_preview))
                
            except Exception as e:
                err_msg = str(e)
                self.after(0, lambda: messagebox.showerror("Render Error", f"Failed to generate subtitle preview video:\n\n{err_msg}"))
            finally:
                self.after(0, lambda: self.btn_preview_burn.configure(state="normal", text="⚡ Preview Burn-in"))
                
        threading.Thread(target=render_thread, daemon=True).start()

    def preview_all_layers(self):
        video_path = self._require_video("Preview All Layers")
        if not video_path:
            return
        from PIL import Image, ImageTk
        import subprocess
        
        duration = self.get_video_duration(video_path)
        mid_time = duration / 2.0 if duration > 0 else 0.0
        
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
        os.makedirs(temp_dir, exist_ok=True)
        temp_frame_path = os.path.join(temp_dir, "preview_all_layers_frame.png")
        
        ffmpeg_p = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
        cmd = [ffmpeg_p, "-y", "-ss", f"{mid_time:.3f}", "-i", video_path, "-vframes", "1", temp_frame_path]
        
        ret = False
        try:
            res = process_manager.run_ffmpeg(cmd, log_callback=None, timeout=5)
            if res.returncode == 0 and os.path.exists(temp_frame_path):
                pil_img = Image.open(temp_frame_path).copy().convert("RGB")
                ret = True
        except Exception as e:
            self.write_log(f"[WARNING] FFmpeg frame extraction failed: {e}")
            
        if not ret:
            # Fallback to dark placeholder
            pil_img = Image.new("RGB", (1280, 720), (30, 30, 30))
        
        vw, vh = pil_img.size
        
        # 1. Add Text Overlay
        if self.text_overlay_enabled_var.get():
            try:
                from overlay_renderer import VideoOverlayRenderer # assuming this exists or use manual
                # Just draw a placeholder
                from PIL import ImageDraw, ImageFont
                draw = ImageDraw.Draw(pil_img)
                font = ImageFont.load_default()
                draw.text((vw//2, 50), "[Text Overlay Preview]", fill=(200, 100, 255), font=font)
            except Exception as e:
                self.write_log(f"[WARNING] Overlay preview error: {e}")
                 
        # 2. Add Logo Watermark
        if self.watermark_enabled_var.get() and getattr(self, "watermark_path", None):
            try:
                wm_img = Image.open(self.watermark_path).convert("RGBA")
                scale_pct = self.size_slider.get() / 100.0
                new_w = int(vw * scale_pct)
                ratio = new_w / wm_img.width
                new_h = int(wm_img.height * ratio)
                wm_img = wm_img.resize((new_w, new_h), Image.LANCZOS)
                
                opacity = int((self.opacity_slider.get() / 100.0) * 255)
                alpha = wm_img.split()[3]
                alpha = alpha.point(lambda p: p * (opacity / 255.0))
                wm_img.putalpha(alpha)
                
                pos = self.watermark_pos_menu.get()
                pad = 20
                if pos == "Top Left": x, y = pad, pad
                elif pos == "Top Right": x, y = vw - new_w - pad, pad
                elif pos == "Bottom Left": x, y = pad, vh - new_h - pad
                elif pos == "Bottom Right": x, y = vw - new_w - pad, vh - new_h - pad
                else: x, y = (vw - new_w) // 2, (vh - new_h) // 2
                
                pil_img.paste(wm_img, (x, y), wm_img)
            except Exception as e:
                self.write_log(f"[WARNING] Logo preview error: {e}")
                 
        # 3. Add Captions (high-fidelity render)
        if self.captions_enabled_var.get():
            txt = "Sample Caption Text Layer"
            segments = self.translated_cache.get(video_path, [])
            if segments:
                # Find the segment closest to mid_time or first segment
                txt = segments[0].get("text", "Sample Caption Text Layer")
                for seg in segments:
                    if seg.get("start", 0.0) <= mid_time <= seg.get("end", 0.0):
                        txt = seg.get("text", "")
                        break
            self.render_subtitle_on_frame(pil_img, txt)

        # Show Window
        win = ctk.CTkToplevel(self)
        win.title("Preview All Layers")
        win.geometry(f"{vw//2}x{vh//2}")
        
        pil_resized = pil_img.resize((vw//2, vh//2), Image.LANCZOS)
        ctk_img = ctk.CTkImage(light_image=pil_resized, size=(vw//2, vh//2))
        
        lbl = ctk.CTkLabel(win, image=ctk_img, text="")
        lbl.image = ctk_img
        lbl.pack(fill="both", expand=True)

    def open_subtitle_studio(self):
        video_path = self.get_active_video_path()
        if not video_path or not os.path.exists(video_path):
            messagebox.showwarning("Warning", "Please select a video from the queue first.")
            return
            
        segments = self.translated_cache.get(video_path, [])
        if not segments:
            self.write_log("[ERROR] Dialogue data is not yet loaded. Please run 'Detect Speakers' or transcribe first.")
            return
            
        if hasattr(self, "subtitle_preview_window") and self.subtitle_preview_window:
            try:
                self.subtitle_preview_window.destroy()
            except Exception:
                pass
                
        self.subtitle_preview_window = SubtitleStudioWindow(self, video_path)

    def open_privacy_studio(self):
        """Open AI Blur & Privacy Studio for the active queue video."""
        video_path = self.get_active_video_path()
        if not video_path or not os.path.exists(video_path):
            messagebox.showwarning("Warning", "Please select a video from the queue first.")
            return

        if hasattr(self, "privacy_studio_window") and self.privacy_studio_window:
            try:
                if self.privacy_studio_window.winfo_exists():
                    self.privacy_studio_window.focus()
                    return
            except Exception:
                pass

        try:
            from privacy_studio import PrivacyStudioWindow
            self.privacy_studio_window = PrivacyStudioWindow(self, video_path)
            self.write_log(f"[PRIVACY] Opened Privacy Studio for: {os.path.basename(video_path)}")
        except Exception as e:
            messagebox.showerror("Privacy Studio", f"Failed to open Privacy Studio:\n\n{e}")
            self.write_log(f"[ERROR] Privacy Studio failed: {e}")

    def open_split_videos(self):
        """Open Split Videos studio for the active queue video (or browse if empty)."""
        video_path = self.get_active_video_path()
        if not video_path or not os.path.exists(video_path):
            video_path = filedialog.askopenfilename(
                title="Select Video to Split",
                filetypes=[("Video Files", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"), ("All Files", "*.*")],
            )
            if not video_path:
                return

        if hasattr(self, "split_videos_window") and self.split_videos_window:
            try:
                if self.split_videos_window.winfo_exists():
                    self.split_videos_window.focus()
                    return
            except Exception:
                pass

        try:
            from video_splitter import SplitVideosWindow
            self.split_videos_window = SplitVideosWindow(self, video_path)
            self.write_log(f"[SPLIT] Opened Split Videos for: {os.path.basename(video_path)}")
        except Exception as e:
            messagebox.showerror("Split Videos", f"Failed to open Split Videos:\n\n{e}")
            self.write_log(f"[ERROR] Split Videos failed: {e}")

    def _load_privacy_regions_for_video(self, video_path, project_dir=None):
        """Load blur_regions.json for a video (project folder or config fallback)."""
        candidates = []
        if project_dir:
            candidates.append(os.path.join(project_dir, "blur_regions.json"))
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        parent = os.path.dirname(video_path)
        candidates.append(os.path.join(parent, f"{base_name}_Project", "blur_regions.json"))
        for path in candidates:
            if path and os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        regions = json.load(f) or []
                    if regions:
                        return regions
                except Exception:
                    pass
        # Config-stored regions (last saved session)
        cfg_regions = self.config.get("privacy_blur_regions") or []
        return cfg_regions if cfg_regions else []

    def open_overlay_editor(self):
        video_path = self.get_active_video_path()
        if not video_path or not os.path.exists(video_path):
            messagebox.showwarning("Warning", "Please select a video from the queue first.")
            return
            
        if hasattr(self, "overlay_editor_window") and self.overlay_editor_window:
            try:
                self.overlay_editor_window.destroy()
            except Exception:
                pass
                
        self.overlay_editor_window = OverlayEditorWindow(self, video_path)


    def detect_speakers_action(self):
        path = self.get_active_video_path()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Warning", "Please select a video from the queue first.")
            return
            
        self.btn_detect_speakers.configure(state="disabled", text="🔍 DETECTING...")
        self.write_log(f"[DETECTION] Launching speaker detection for: {os.path.basename(path)}")
        
        thread = threading.Thread(target=self.run_speaker_detection_thread, args=(path,))
        thread.daemon = True
        thread.start()

    def run_speaker_detection_thread(self, video_path):
        import sys
        try:
            api_keys = self.config["gemini_pool"]
            if not api_keys:
                self.after(0, self.write_log, "[DETECTION ERROR] Gemini API Key is required to identify speakers!")
                self.after(0, self.reset_detect_button)
                return
                
            model_selection = self.config.get("model", "Gemini 3.5 Flash Lite")
            model_name = resolve_gemini_model_id(model_selection)
                
            target_lang = self.language_menu.get()
            
            def log_cb(msg):
                self.after(0, self.write_log, f"   -> {msg}")
                
            engine = DubbingEngine(
                api_key=api_keys,
                target_lang=target_lang,
                tts_voice="en-US-GuyNeural",
                model_name=model_name,
                progress_callback=log_cb
            )
            
            base_dir = os.path.dirname(os.path.abspath(__file__))
            temp_dir = os.path.join(base_dir, "temp")
            os.makedirs(temp_dir, exist_ok=True)
            temp_audio = os.path.join(temp_dir, f"temp_detect_{os.path.basename(video_path)}.wav")
            
            engine.extract_audio(video_path, temp_audio)
            
            self.after(0, self.write_log, "[DETECTION] Transcribing audio with Whisper...")
            segments = engine.transcribe(temp_audio)
            if not segments:
                raise ValueError("No speech segments detected in the video audio.")
                
            self.after(0, self.write_log, "[DETECTION] Detecting speakers and characters...")
            detected = engine.detect_speakers(segments)
            
            self.after(0, self.write_log, "[DETECTION] Translating character dialogues separately...")
            translated = engine.translate_by_character(detected)
            
            dir_name = os.path.dirname(video_path)
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            if self.dest_mode_var.get() == "auto":
                base_dir = dir_name
            else:
                base_dir = self.custom_output_folder_path if self.custom_output_folder_path else dir_name
            project_dir = os.path.join(base_dir, f"{base_name}_Project")
            project_file = os.path.join(project_dir, f"{base_name}.aztproj")
            os.makedirs(project_dir, exist_ok=True)
            
            # Set project file on engine and perform Voice Character System analysis
            self.after(0, self.write_log, "[DETECTION] Analyzing speaker voice profiles semantically...")
            engine.project_file = project_file
            engine.assign_speaker_genders(translated)
            
            unique_speakers = []
            for seg in translated:
                speaker = seg.get("speaker", "Default Speaker")
                if speaker not in unique_speakers:
                    unique_speakers.append(speaker)
                    
            self.detected_speakers[video_path] = unique_speakers
            self.translated_cache[video_path] = translated
            
            if video_path not in self.speaker_voices:
                self.speaker_voices[video_path] = {}
                
            # Populate speaker_voices mapping from engine's rebuilt voice_mapping.
            for spk in unique_speakers:
                if spk in engine.voice_mapping:
                    self.speaker_voices[video_path][spk] = engine.voice_mapping[spk]
                else:
                    default_v = self.get_default_voice_for_speaker(0, target_lang)
                    self.speaker_voices[video_path][spk] = default_v
            
            # Create/update project file with the speaker voice map
            try:
                dir_name = os.path.dirname(video_path)
                base_name = os.path.splitext(os.path.basename(video_path))[0]
                if self.dest_mode_var.get() == "auto":
                    base_dir = dir_name
                else:
                    base_dir = self.custom_output_folder_path if self.custom_output_folder_path else dir_name
                project_dir = os.path.join(base_dir, f"{base_name}_Project")
                os.makedirs(project_dir, exist_ok=True)
                
                project_file = os.path.join(project_dir, f"{base_name}.aztproj")
                project_data = {}
                if os.path.exists(project_file):
                    try:
                        with open(project_file, "r", encoding="utf-8") as pf:
                            project_data = json.load(pf)
                    except Exception:
                        pass
                project_data["project_name"] = base_name
                project_data["speaker_voice_map"] = self.speaker_voices[video_path]
                project_data["voice_assignments"] = self.speaker_voices[video_path]
                
                with open(project_file, "w", encoding="utf-8") as pf:
                    json.dump(project_data, pf, indent=4)
                self.after(0, self.write_log, f"   -> Saved speaker voice map to project: {os.path.basename(project_file)}")
            except Exception as pe:
                self.after(0, self.write_log, f"   -> [WARNING] Failed to save speaker voice map to project: {pe}")
            
            if os.path.exists(temp_audio):
                try:
                    os.remove(temp_audio)
                except Exception:
                    pass
                    
            self.after(0, self.write_log, f"[SUCCESS] Speaker detection complete for {os.path.basename(video_path)}. Detected: {', '.join(unique_speakers)}")
            self.after(0, self.autosave_project)
            self.after(0, self.render_speaker_mapping)
            
        except Exception as e:
            # Trim raw FFmpeg version banner from error — show only actionable lines
            err_str = str(e)
            if "ffmpeg version" in err_str and len(err_str) > 500:
                lines = err_str.splitlines()
                useful = [l for l in lines if l.startswith("[") or "Error" in l or "error" in l or "No such" in l or "Invalid" in l]
                err_str = "\n".join(useful[-5:]) if useful else err_str[-300:]
            self.after(0, self.write_log, f"[DETECTION ERROR] Failed: {err_str}")
        finally:
            self.after(0, self.reset_detect_button)

    def reset_detect_button(self):
        self.btn_detect_speakers.configure(state="normal", text="🔍 Detect Speakers (Pre-Process)")

    # =====================================================================
    # V3.1 UPGRADE METHODS AND CLASSES
    # =====================================================================
    def get_default_voice_for_speaker(self, idx, target_lang, assigned_voices=None):
        """Return a default voice for the Nth speaker, guaranteed unique or a variant if possible."""
        lang_voices = LANGUAGES_AND_VOICES.get(target_lang, {})
        genders = list(lang_voices.keys())
        if not genders:
            return "en-US-GuyNeural"
            
        gender = genders[idx % len(genders)]
        base_voice = lang_voices[gender]
        
        # Define variant styles (to make speakers sound distinct)
        variants = [
            {"rate": "+0%", "pitch": "+0Hz", "volume": "+0%"},
            {"rate": "-10%", "pitch": "+5Hz", "volume": "+0%"},
            {"rate": "+10%", "pitch": "-5Hz", "volume": "+0%"},
            {"rate": "-5%", "pitch": "-3Hz", "volume": "+0%"},
            {"rate": "+5%", "pitch": "+3Hz", "volume": "+0%"}
        ]
        variant_idx = (idx // len(genders)) % len(variants)
        style = variants[variant_idx]
        
        return {
            "voice": base_voice,
            "rate": style["rate"],
            "pitch": style["pitch"],
            "volume": style["volume"],
            "gender": gender
        }

    def load_character_memory(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.character_memory_path = os.path.join(base_dir, "characters", "character_memory.json")
        self.character_memory = {}
        if os.path.exists(self.character_memory_path):
            try:
                with open(self.character_memory_path, "r", encoding="utf-8") as f:
                    self.character_memory = json.load(f)
            except Exception as e:
                self.write_log(f"[WARNING] Failed to load character memory: {e}")

    def save_character_memory(self):
        try:
            os.makedirs(os.path.dirname(self.character_memory_path), exist_ok=True)
            with open(self.character_memory_path, "w", encoding="utf-8") as f:
                json.dump(self.character_memory, f, indent=4)
        except Exception as e:
            self.write_log(f"[WARNING] Failed to save character memory: {e}")

    def open_glossary_editor(self):
        """Open a dialog to edit the Relationship Glossary (source → translated term pairs)."""
        dlg = ctk.CTkToplevel(self)
        dlg.title("Relationship Glossary Editor")
        dlg.geometry("620x500")
        dlg.grab_set()
        dlg.resizable(True, True)

        # Header
        hdr = ctk.CTkFrame(dlg, fg_color="transparent")
        hdr.pack(fill="x", padx=15, pady=(12, 4))
        ctk.CTkLabel(hdr, text="Relationship Glossary", font=ctk.CTkFont(size=14, weight="bold"), text_color="#FFD700").pack(side="left")
        ctk.CTkLabel(
            hdr,
            text="Source term  →  Translated term (applied before every translation)",
            font=ctk.CTkFont(size=11), text_color="#888888"
        ).pack(side="left", padx=10)

        # Column headers
        col_hdr = ctk.CTkFrame(dlg, fg_color="transparent")
        col_hdr.pack(fill="x", padx=20, pady=(0, 2))
        ctk.CTkLabel(col_hdr, text="Source term", font=ctk.CTkFont(size=11, weight="bold"), text_color="#aaaaaa", width=240, anchor="w").pack(side="left")
        ctk.CTkLabel(col_hdr, text="Translated term", font=ctk.CTkFont(size=11, weight="bold"), text_color="#aaaaaa", anchor="w").pack(side="left", padx=(10, 0))

        # Scrollable rows area
        scroll = ctk.CTkScrollableFrame(dlg, fg_color="#1e1e1e", border_color="#333333", border_width=1, height=320)
        scroll.pack(fill="both", expand=True, padx=15, pady=4)

        glossary = dict(self.config.get("relationship_glossary", {}))
        row_widgets = []  # list of (src_entry, tgt_entry, row_frame)

        def add_row(src="", tgt=""):
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", pady=2)
            src_entry = ctk.CTkEntry(row, width=240, height=26, font=ctk.CTkFont(size=11),
                                     fg_color="#2a2a2a", border_color="#444444", border_width=1,
                                     placeholder_text="e.g. 父亲")
            src_entry.pack(side="left")
            if src:
                src_entry.insert(0, src)
            tgt_entry = ctk.CTkEntry(row, width=200, height=26, font=ctk.CTkFont(size=11),
                                     fg_color="#2a2a2a", border_color="#444444", border_width=1,
                                     placeholder_text="e.g. Daddy")
            tgt_entry.pack(side="left", padx=(10, 0))
            if tgt:
                tgt_entry.insert(0, tgt)

            def remove_row(r=row, sw=src_entry, tw=tgt_entry):
                r.pack_forget()
                r.destroy()
                row_widgets[:] = [(s, t, f) for s, t, f in row_widgets if f != r]

            ctk.CTkButton(row, text="✕", width=28, height=26, fg_color="#3a1a1a",
                          hover_color="#6b2828", font=ctk.CTkFont(size=11),
                          command=remove_row).pack(side="left", padx=(6, 0))
            row_widgets.append((src_entry, tgt_entry, row))

        # Pre-populate with existing entries
        for src, tgt in glossary.items():
            add_row(src, tgt)
        # Add one empty row if empty
        if not glossary:
            add_row()

        # Bottom controls
        btn_row = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_row.pack(fill="x", padx=15, pady=(4, 12))

        ctk.CTkButton(btn_row, text="+ Add Row", width=100, height=30,
                      fg_color="#2a4a2a", hover_color="#3a6a3a",
                      font=ctk.CTkFont(size=11), command=add_row).pack(side="left")

        def load_defaults():
            """Load Chinese defaults from translation_style.json."""
            import os, json as _json
            ts_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projects", "translation_style.json")
            if os.path.exists(ts_path):
                try:
                    db = _json.load(open(ts_path, encoding="utf-8"))
                    defaults = db.get("Chinese", {})
                    # Clear existing and reload
                    for _, _, f in list(row_widgets):
                        f.pack_forget()
                        f.destroy()
                    row_widgets.clear()
                    for src, tgt in defaults.items():
                        add_row(src, tgt)
                except Exception as ex:
                    self.write_log(f"[WARNING] Could not load defaults: {ex}")

        ctk.CTkButton(btn_row, text="Load Defaults (Chinese)", width=170, height=30,
                      fg_color="#2a2a4a", hover_color="#3a3a6a",
                      font=ctk.CTkFont(size=11), command=load_defaults).pack(side="left", padx=8)

        def save_and_close():
            new_glossary = {}
            for src_entry, tgt_entry, _ in row_widgets:
                try:
                    src = src_entry.get().strip()
                    tgt = tgt_entry.get().strip()
                    if src and tgt:
                        new_glossary[src] = tgt
                except Exception:
                    pass
            self.config["relationship_glossary"] = new_glossary
            self.save_config()
            # Update count label
            if hasattr(self, "_glossary_count_label"):
                try:
                    self._glossary_count_label.configure(text=f"{len(new_glossary)} entries")
                except Exception:
                    pass
            dlg.destroy()

        ctk.CTkButton(btn_row, text="Save & Close", width=120, height=30,
                      fg_color="#4a8a4a", hover_color="#5aaa5a",
                      font=ctk.CTkFont(size=12, weight="bold"),
                      command=save_and_close).pack(side="right")
        ctk.CTkButton(btn_row, text="Cancel", width=80, height=30,
                      fg_color="transparent", border_color="#555555", border_width=1,
                      font=ctk.CTkFont(size=11), command=dlg.destroy).pack(side="right", padx=6)

    def load_translation_memory(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.translation_memory_path = os.path.join(base_dir, "projects", "translation_memory.json")
        self.translation_memory = {}
        if os.path.exists(self.translation_memory_path):
            try:
                with open(self.translation_memory_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                
                is_flat = False
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(v, str):
                            is_flat = True
                            break
                
                if is_flat:
                    self.translation_memory = {"Default": loaded}
                    self.save_translation_memory()
                else:
                    self.translation_memory = loaded
            except Exception as e:
                self.write_log(f"[WARNING] Failed to load translation memory: {e}")

    def save_translation_memory(self):
        try:
            os.makedirs(os.path.dirname(self.translation_memory_path), exist_ok=True)
            with open(self.translation_memory_path, "w", encoding="utf-8") as f:
                json.dump(self.translation_memory, f, indent=4, ensure_ascii=False)
        except Exception as e:
            self.write_log(f"[WARNING] Failed to save translation memory: {e}")

    def add_to_translation_memory(self, orig, trans, target_lang=None):
        if not orig or not trans:
            return
        orig_clean = orig.strip()
        trans_clean = trans.strip()
        if orig_clean and trans_clean and orig_clean != trans_clean:
            if not target_lang:
                target_lang = self.language_menu.get() if hasattr(self, "language_menu") else "Default"
            target_lang = resolve_display_name(target_lang) or target_lang
            
            if not isinstance(self.translation_memory, dict):
                self.translation_memory = {}
            if target_lang not in self.translation_memory:
                self.translation_memory[target_lang] = {}
            elif not isinstance(self.translation_memory[target_lang], dict):
                self.translation_memory[target_lang] = {}
                
            self.translation_memory[target_lang][orig_clean] = trans_clean
            self.save_translation_memory()

    def get_gender_for_voice(self, voice_val):
        if isinstance(voice_val, dict):
            g = voice_val.get("gender")
            if g:
                return g
            voice_val = voice_val.get("voice", "")
            
        if isinstance(voice_val, str) and voice_val.startswith("Character: "):
            char_name = voice_val.split("Character: ")[1]
            char_path = os.path.join("characters", f"{char_name}.json")
            if os.path.exists(char_path):
                try:
                    with open(char_path, "r", encoding="utf-8") as f:
                        char_data = json.load(f)
                    return char_data.get("gender", "Unknown")
                except Exception:
                    pass
        for lang, voice_dict in LANGUAGES_AND_VOICES.items():
            for gender, voice_id in voice_dict.items():
                if voice_id == voice_val:
                    return gender
        v_lower = str(voice_val).lower()
        if any(f in v_lower for f in ["female", "hoaimy", "elvira", "aria", "denise", "nanami", "xiaoxiao", "amala", "sunhi", "svetlana", "elsa", "sreymom"]):
            return "Female"
        if any(m in v_lower for m in ["male", "namminh", "alvaro", "guy", "henri", "keita", "yunxi", "conrad", "injoon", "dmitry", "diego", "piseth"]):
            return "Male"
        return "Unknown"

    def preview_speaker_voice(self, speaker_name, voice_value):
        target_lang = self.language_menu.get()
        phrase = PREVIEW_PHRASES.get(target_lang, "Hello, this is my voice.")
        voice_disp = voice_value.get("voice", "") if isinstance(voice_value, dict) else voice_value
        self.write_log(f"[PREVIEW] Synthesizing preview for '{speaker_name}' using voice '{voice_disp}'...")
        self.preview_line_tts(phrase, voice_value)

    def preview_line_tts(self, text, voice):
        import subprocess
        def run():
            try:
                import asyncio
                import edge_tts
                
                base_dir = os.path.dirname(os.path.abspath(__file__))
                temp_dir = os.path.join(base_dir, "temp")
                os.makedirs(temp_dir, exist_ok=True)
                mp3_path = os.path.join(temp_dir, "preview.mp3")
                wav_path = os.path.join(temp_dir, "preview.wav")
                
                try:
                    import winsound
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass
                
                rate = self.config.get("tts_rate", "0% (Normal)").replace(" (Normal)", "").strip()
                pitch = self.config.get("tts_pitch", "0Hz (Normal)").replace(" (Normal)", "").strip()
                volume = self.config.get("tts_volume", "0% (Normal)").replace(" (Normal)", "").strip()
                
                current_voice = voice
                if isinstance(current_voice, dict):
                    rate = current_voice.get("rate") or current_voice.get("speed") or rate
                    pitch = current_voice.get("pitch") or pitch
                    volume = current_voice.get("volume") or volume
                    current_voice = current_voice.get("voice", "")
                elif isinstance(current_voice, str) and current_voice.startswith("Character: "):
                    char_name = current_voice.split("Character: ")[1]
                    char_dir = os.path.join(base_dir, "characters")
                    char_path = os.path.join(char_dir, f"{char_name}.json")
                    if os.path.exists(char_path):
                        try:
                            with open(char_path, "r", encoding="utf-8") as cf:
                                char_data = json.load(cf)
                            current_voice = char_data.get("voice", "")
                            rate = char_data.get("speed", rate)
                            pitch = char_data.get("pitch", pitch)
                            volume = char_data.get("volume", volume)
                        except Exception:
                            pass
                
                # STEP 3: Safe defaults in normal mode
                is_adv = self.advanced_frame.winfo_ismapped() if hasattr(self, 'advanced_frame') else False
                if not is_adv:
                    pitch = "+0Hz"
                    volume = "+0%"
                
                # Enforce safe defaults for Edge-TTS to avoid "No audio was received" errors
                safe_rate = rate
                if not (safe_rate.startswith("+") or safe_rate.startswith("-")):
                    safe_rate = "+" + safe_rate
                    
                safe_pitch = "+0Hz"
                if pitch:
                    pitch_clean = pitch.replace(" (Normal)", "").strip()
                    if not (pitch_clean.startswith("+") or pitch_clean.startswith("-")):
                        pitch_clean = "+" + pitch_clean
                    try:
                        val_str = ''.join(c for c in pitch_clean if c.isdigit() or c in ['-', '+'])
                        if val_str:
                            val = int(val_str)
                            if abs(val) >= 20:
                                safe_pitch = "+0Hz"
                            else:
                                safe_pitch = pitch_clean
                        else:
                            safe_pitch = "+0Hz"
                    except Exception:
                        safe_pitch = "+0Hz"
                
                safe_volume = "+0%"
                
                resolved_voice = current_voice
                if resolved_voice == "Use Main Config Setting" or resolved_voice == "Auto Detected Gender" or not resolved_voice:
                    target_lang = self.language_menu.get()
                    lang_voices = LANGUAGES_AND_VOICES.get(target_lang, {})
                    resolved_voice = lang_voices.get("Male", "en-US-GuyNeural")
                
                if isinstance(resolved_voice, str) and (resolved_voice.lower().endswith(".wav") or resolved_voice.lower().endswith(".pth") or "\\" in resolved_voice or "/" in resolved_voice):
                    target_lang = self.language_menu.get()
                    lang_voices = LANGUAGES_AND_VOICES.get(target_lang, {})
                    resolved_voice = lang_voices.get("Male", "en-US-GuyNeural")
                
                communicate = edge_tts.Communicate(
                    text, 
                    resolved_voice,
                    rate=safe_rate,
                    pitch=safe_pitch,
                    volume=safe_volume
                )
                
                async def do_save():
                    await communicate.save(mp3_path)
                
                try:
                    asyncio.run(do_save())
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(do_save())
                    loop.close()
                
                ffmpeg_path = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
                cmd = [ffmpeg_path, "-y", "-i", mp3_path, wav_path]
                process_manager.run_ffmpeg(cmd, log_callback=self.write_log)
                
                import winsound
                winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                
            except Exception as e:
                self.write_log(f"[PREVIEW ERROR] Failed to preview TTS: {e}")
                
        threading.Thread(target=run, daemon=True).start()

    def check_system_health(self):
        # Gemini API check
        keys = self.config.get("gemini_pool", [])
        if keys:
            self.update_health_badge("Gemini API", "● Ready", GREEN)
        else:
            self.update_health_badge("Gemini API", "● Error", RED)
            
        # FFmpeg check
        ffmpeg_exists = os.path.exists(DEFAULT_FFMPEG)
        if ffmpeg_exists:
            self.update_health_badge("FFmpeg", "● Ready", GREEN)
        else:
            import shutil
            if shutil.which("ffmpeg"):
                self.update_health_badge("FFmpeg", "● Ready", GREEN)
            else:
                self.update_health_badge("FFmpeg", "● Error", RED)
                
        # Whisper check
        try:
            import faster_whisper
            self.update_health_badge("Whisper", "● Ready", GREEN)
        except ImportError:
            self.update_health_badge("Whisper", "● Error", RED)
            
        # VoxCPM2 check
        try:
            import torch
            self.update_health_badge("VoxCPM2", "● Ready", GREEN)
        except ImportError:
            self.update_health_badge("VoxCPM2", "● Warning", GOLD)
            
        # GPU check
        try:
            import torch
            if torch.cuda.is_available():
                self.update_health_badge("GPU", "● Ready", GREEN)
            else:
                self.update_health_badge("GPU", "● CPU Mode", GOLD)
        except Exception:
            self.update_health_badge("GPU", "● CPU Mode", GOLD)
            
        # Output Folder check
        out_mode = self.config.get("output_mode", "Auto Sub-Folder")
        if out_mode == "Auto Sub-Folder":
            self.update_health_badge("Output Folder", "● Ready", GREEN)
        else:
            out_folder = self.custom_output_folder_path
            if out_folder and os.path.exists(out_folder) and os.access(out_folder, os.W_OK):
                self.update_health_badge("Output Folder", "● Ready", GREEN)
            else:
                self.update_health_badge("Output Folder", "● Warning", GOLD)

    def update_health_badge(self, name, text, color):
        if name in self.health_badges:
            self.health_badges[name].configure(text=text, text_color=color)

    def run_health_loop(self):
        try:
            self.check_system_health()
        except Exception:
            pass
        self.after(5000, self.run_health_loop)

    def quick_start_action(self):
        if self.processing:
            self.write_log("[ENGINE] Processing is already running.")
            return
            
        path = self.selected_video_path
        paths_to_run = []
        if not path:
            filenames = filedialog.askopenfilenames(
                title="Select Video File(s) to Quick Translate & Dub",
                filetypes=[("Video Files", "*.mp4 *.mkv *.avi *.mov")]
            )
            if not filenames:
                return
            
            for f in filenames:
                if f not in [item["path"] for item in self.queue]:
                    self.queue.append({
                        "name": os.path.basename(f),
                        "path": f,
                        "progress": 0.0,
                        "status": "Queued",
                        "type": "file",
                        "widgets": {}
                    })
            self.render_queue()
            
            self.selected_video_path = filenames[0]
            self.update_video_selector_values()
            paths_to_run = list(filenames)
        else:
            paths_to_run = [path]
            
        self.save_config()
        self.verify_keys_pool()
        
        # Show pre-flight validation dialog
        def callback():
            self.processing = True
            self.btn_start.configure(state="disabled", text="PROCESSING...")
            self.write_log("--- Starting Quick Start Translation & Dubbing ---")
            thread = threading.Thread(target=self.run_quick_start_thread, args=(paths_to_run,))
            thread.daemon = True
            thread.start()
            
        PreFlightValidationWindow(self, is_quick_start=True, callback=callback)

    def run_quick_start_thread(self, video_paths):
        if isinstance(video_paths, str):
            video_paths = [video_paths]

        import time
        import datetime
        import json
        import subprocess
        import sys
        
        try:
            api_keys = self.config["gemini_pool"]
            if not api_keys:
                self.after(0, self.write_log, "[ERROR] Gemini API Key is required!")
                return

            model_selection = self.config.get("model", "Gemini 3.5 Flash Lite")
            model_name = resolve_gemini_model_id(model_selection)
                
            target_lang = self.language_menu.get()
            
            def log_cb(msg):
                self.after(0, self.write_log, f"   -> {msg}")

            for idx, video_path in enumerate(video_paths):
                if not self.processing:
                    break
                    
                start_time = time.time()
                start_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.after(0, self.write_log, f"[QUICK START] ({idx+1}/{len(video_paths)}) Starting dubbing for: {os.path.basename(video_path)} (Start Time: {start_timestamp})")
                
                target_item = None
                for item in self.queue:
                    if item["path"] == video_path:
                        target_item = item
                        break
                        
                try:
                    # Guard: check file still exists
                    if not os.path.exists(video_path):
                        self.after(0, self.write_log, f"[ERROR] Video file not found: {video_path}")
                        if target_item:
                            target_item["status"] = "Error"
                            self.after(0, self.render_queue)
                        continue

                    if target_item:
                        target_item["status"] = "Processing"
                        self.after(0, self.render_queue)

                    self.after(0, self.write_log, "[QUICK START] Step 1/2: Extracting audio and detecting speakers...")
                    
                    engine_detect = DubbingEngine(
                        api_key=api_keys,
                        target_lang=target_lang,
                        tts_voice="en-US-GuyNeural",
                        model_name=model_name,
                        progress_callback=log_cb
                    )
                    
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    temp_dir = os.path.join(base_dir, "temp")
                    os.makedirs(temp_dir, exist_ok=True)
                    temp_audio = os.path.join(temp_dir, f"temp_detect_{os.path.basename(video_path)}.wav")
                    
                    engine_detect.extract_audio(video_path, temp_audio)
                    segments = engine_detect.transcribe(temp_audio)
                    
                    if not segments:
                        raise ValueError("No speech segments detected in the video audio.")
                        
                    detected = engine_detect.detect_speakers(segments)
                    translated = engine_detect.translate_by_character(detected)
                    
                    unique_speakers = []
                    for seg in translated:
                        speaker = seg.get("speaker", "Default Speaker")
                        if speaker not in unique_speakers:
                            unique_speakers.append(speaker)
                            
                    self.detected_speakers[video_path] = unique_speakers
                    self.translated_cache[video_path] = translated
                    
                    if os.path.exists(temp_audio):
                        try:
                            os.remove(temp_audio)
                        except Exception:
                            pass
                            
                    self.after(0, self.write_log, f"[QUICK START] Detected {len(unique_speakers)} speakers: {', '.join(unique_speakers)}")
                    
                    # Step 2: Assign voices
                    dir_name = os.path.dirname(video_path)
                    base_name = os.path.splitext(os.path.basename(video_path))[0]
                    if self.dest_mode_var.get() == "auto":
                        p_base_dir = dir_name
                    else:
                        p_base_dir = self.custom_output_folder_path if self.custom_output_folder_path else dir_name
                        
                    if video_path not in self.speaker_voices or not self.speaker_voices[video_path]:
                        self.speaker_voices[video_path] = {}
                        try:
                            project_dir = os.path.join(p_base_dir, f"{base_name}_Project")
                            project_file = os.path.join(project_dir, f"{base_name}.aztproj")
                            if os.path.exists(project_file):
                                with open(project_file, "r", encoding="utf-8") as pf:
                                    proj_data = json.load(pf)
                                v_map = proj_data.get("speaker_voice_map") or proj_data.get("voice_assignments") or {}
                                if v_map:
                                    self.speaker_voices[video_path] = v_map
                                    self.after(0, self.write_log, f"   -> Loaded speaker voice map from project: {base_name}.aztproj")
                        except Exception:
                            pass

                    for s_idx, spk in enumerate(unique_speakers):
                        if spk in self.speaker_voices[video_path] and self.speaker_voices[video_path][spk]:
                            self.after(0, self.write_log, f"   -> Preserving voice for '{spk}': {self.speaker_voices[video_path][spk]}")
                            continue
                        
                        matched_val = None
                        for mem_spk, mem_val in self.character_memory.items():
                            if mem_spk.lower() == spk.lower():
                                matched_val = mem_val
                                break
                        if matched_val:
                            self.speaker_voices[video_path][spk] = matched_val
                            self.after(0, self.write_log, f"   -> Auto-matched speaker '{spk}' from character memory.")
                        else:
                            default_v = self.get_default_voice_for_speaker(s_idx, target_lang)
                            self.speaker_voices[video_path][spk] = default_v
                            self.after(0, self.write_log, f"   -> Assigned default voice '{default_v}' to '{spk}'.")
                            
                    self.after(0, self.render_speaker_mapping)
                    
                    # Step 3: Run full dubbing pipeline
                    self.after(0, self.write_log, "[QUICK START] Step 2/2: Translating and dubbing video...")
                    
                    v_map = self.speaker_voices.get(video_path, {})
                    resolved_v_map = {}
                    for spk, v_val in v_map.items():
                        if isinstance(v_val, str) and v_val.startswith("Character: "):
                            char_name = v_val.split("Character: ")[1]
                            char_path = os.path.join(self.characters_dir, f"{char_name}.json")
                            if os.path.exists(char_path):
                                try:
                                    with open(char_path, "r", encoding="utf-8") as cf:
                                        char_data = json.load(cf)
                                    resolved_v_map[spk] = {
                                        "voice": char_data.get("voice", ""),
                                        "rate": char_data.get("speed", "+0%"),
                                        "pitch": char_data.get("pitch", "+0Hz"),
                                        "volume": char_data.get("volume", "+0%"),
                                        "gender": char_data.get("gender", "Unknown"),
                                        "age": char_data.get("age", "Adult"),
                                        "emotion": char_data.get("emotion", "Neutral"),
                                        "notes": char_data.get("notes", "")
                                    }
                                except Exception as ce:
                                    resolved_v_map[spk] = v_val
                            else:
                                resolved_v_map[spk] = v_val
                        else:
                            resolved_v_map[spk] = v_val
                            
                    project_dir = os.path.join(p_base_dir, f"{base_name}_Project")
                    sub_dir = os.path.join(project_dir, "subtitles")
                    voice_dir = os.path.join(project_dir, "voices")
                    export_dir = os.path.join(project_dir, "exports")
                    log_dir = os.path.join(project_dir, "logs")
                    
                    os.makedirs(project_dir, exist_ok=True)
                    os.makedirs(sub_dir, exist_ok=True)
                    os.makedirs(voice_dir, exist_ok=True)
                    os.makedirs(export_dir, exist_ok=True)
                    os.makedirs(log_dir, exist_ok=True)
                    
                    with open(os.path.join(project_dir, f"{base_name}.aztproj"), "w") as pf:
                        pf.write(json.dumps({"project_name": base_name}))
                    
                    output_path = os.path.join(export_dir, f"{base_name}_dubbed.mp4")
                    if target_item:
                        target_item["project_dir"] = project_dir
                        
                    gen_srt = self.generate_srt_var.get()
                    burn_subs = self.burn_subtitles_var.get()
                    enc_mode = self.encoder_menu.get()
                    rate = self.tts_rate_menu.get()
                    pitch = self.tts_pitch_menu.get()
                    vol = self.config.get("tts_volume", "0% (Normal)").replace(" (Normal)", "").strip()
                    voice_priority = self.voice_priority_menu.get()
                    bg_mode = self.bg_audio_mode_menu.get()
                    if self.export_mode_var.get() == "burned_original":
                        bg_mode = "Original Audio"
                    bg_vol = f"{int(self.bg_volume_slider.get())}%" if hasattr(self, "bg_volume_slider") else "20%"
                    tts_eng = self.tts_engine_menu.get()
                    
                    gender = self.voice_menu.get()
                    if gender == "Auto Detected Gender":
                        gender = "Male"
                    target_lang = resolve_display_name(target_lang) or target_lang
                    tts_voice = resolve_lang_tts_voice(target_lang, gender)
                    self.after(0, self.write_log, f"[VOICE] [LANG] Selected target voice: {tts_voice} for {target_lang} ({gender})")
                    
                    watermark_p = self.watermark_path if self.watermark_enabled_var.get() and self.watermark_path and os.path.exists(self.watermark_path) else ""
                    
                    is_sub_only = (self.export_mode_var.get() == "subtitles_only")

                    def make_progress_cb(q_item):
                        def cb(msg):
                            self.after(0, self.write_log, f"   -> {msg}")
                            if "Step " in msg and "/" in msg:
                                try:
                                    step_part = msg.split("Step ")[1].split(":")[0].strip()
                                    curr, total = map(int, step_part.split("/"))
                                    pct = (curr - 0.5) / total
                                    q_item["progress"] = pct
                                except Exception:
                                    pass
                        return cb
                        
                    engine = DubbingEngine(
                        api_key=api_keys,
                        target_lang=target_lang,
                        tts_voice=tts_voice,
                        model_name=model_name,
                        progress_callback=make_progress_cb(target_item) if target_item else log_cb,
                        generate_srt=gen_srt,
                        burn_subtitles=False if is_sub_only else burn_subs,
                        encoder_mode=enc_mode,
                        tts_rate=rate,
                        tts_pitch=pitch,
                        tts_volume=vol,
                        bg_audio_mode=bg_mode,
                        bg_audio_volume=bg_vol,
                        tts_engine=tts_eng,
                        preserve_music=self.preserve_music_var.get(),
                        preserve_sfx=self.preserve_sfx_var.get(),
                        remove_original_dialogue=self.remove_dialogue_var.get(),
                        smart_ducking=self.ducking_var.get(),
                        voice_normalization=self.voice_norm_var.get(),
                        demucs_model=self.demucs_model_menu.get() if hasattr(self, "demucs_model_menu") else self.config.get("demucs_model", "htdemucs_ft"),
                        # Transcript optional: controllable VoxCPM clone only needs a ref wav
                        clone_voice_enabled=bool(
                            self.clone_voice_enabled_var.get()
                            and (self.clone_voice_wav_path or self.config.get("clone_voice_wav", ""))
                        ),
                        clone_voice_wav=self.clone_voice_wav_path or self.config.get("clone_voice_wav", ""),
                        clone_voice_transcript=(
                            self.clone_voice_transcript_entry.get().strip()
                            if hasattr(self, "clone_voice_transcript_entry")
                            else self.config.get("clone_voice_transcript", "")
                        ),
                        voxcpm_voice_description=(
                            self.voxcpm_desc_entry.get().strip()
                            if hasattr(self, "voxcpm_desc_entry")
                            else self.config.get("voxcpm_voice_description", "")
                        ),
                        voxcpm_cfg_value=float(self.voxcpm_cfg_slider.get()) if hasattr(self, "voxcpm_cfg_slider") else float(self.config.get("voxcpm_cfg_value", 2.0)),
                        voxcpm_inference_timesteps=int(self.voxcpm_steps_slider.get()) if hasattr(self, "voxcpm_steps_slider") else int(self.config.get("voxcpm_inference_timesteps", 10)),
                        lora_weights_path=self.lora_weights_path if self.use_lora_voice_var.get() else "",
                        elevenlabs_api_key=self.entry_elevenlabs_key.get().strip(),
                        elevenlabs_voice_id=self.entry_elevenlabs_voice_id.get().strip(),
                        voxcpm2_optional=self.voxcpm2_optional_var.get(),
                        source_voice_match_required=self.source_voice_match_var.get(),
                        voice_mapping=resolved_v_map,
                        watermark_path="" if is_sub_only else watermark_p,
                        watermark_pos=self.watermark_position,
                        watermark_scale=self.watermark_scale,
                        watermark_opacity=self.watermark_opacity,
                        generate_vtt=self.generate_vtt_var.get(),
                        generate_ass=self.generate_ass_var.get(),
                        subtitle_only=is_sub_only,
                        sub_font_family=self.config.get("sub_font_family", "Arial"),
                        sub_font_size=int(self.config.get("sub_font_size", 20)),
                        sub_text_color=self.config.get("sub_text_color", "White"),
                        sub_outline_color=self.config.get("sub_outline_color", "Black"),
                        sub_outline_width=int(self.config.get("sub_outline_width", 2)),
                        sub_shadow=int(self.config.get("sub_shadow", 1)),
                        sub_bg_box=self.config.get("sub_bg_box", False),
                        sub_opacity=float(self.config.get("sub_opacity", 1.0)),
                        sub_position=self.config.get("sub_position", "Bottom"),
                        sub_alignment=self.config.get("sub_alignment", "Center"),
                        text_overlay_enabled=False if is_sub_only else self.text_overlay_enabled_var.get(),
                        overlays=self.config.get("overlays", []),
                        character_overlay_mode=self.config.get("character_overlay_mode", False),
                        character_overlay_duration=float(self.config.get("character_overlay_duration", 3.0)),
                        subtitles_dir=sub_dir,
                        voice_priority=voice_priority,
                        advanced_mode=self.advanced_frame.winfo_ismapped() if hasattr(self, 'advanced_frame') else False,
                        project_folder=project_dir,
                        privacy_blur_regions=self._load_privacy_regions_for_video(video_path, project_dir),
                        privacy_blur_enabled=bool(self._load_privacy_regions_for_video(video_path, project_dir)),
                    )
                    
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(engine.run_pipeline(video_path, output_path, translated_segments=translated))
                    loop.close()
                    
                    if target_item:
                        target_item["status"] = "Completed"
                        target_item["progress"] = 1.0
                        self.after(0, self.render_queue)
                        
                    # Move files to appropriate project directories
                    try:
                        import shutil
                        if not is_sub_only:
                            for ext in [".srt", ".vtt", ".ass"]:
                                sub_path = os.path.splitext(output_path)[0] + ext
                                if os.path.exists(sub_path):
                                    dest_sub_path = os.path.join(sub_dir, os.path.basename(sub_path))
                                    shutil.move(sub_path, dest_sub_path)
                                    
                        json_path = os.path.splitext(output_path)[0] + "_report.json"
                        if os.path.exists(json_path):
                            shutil.move(json_path, os.path.join(log_dir, os.path.basename(json_path)))
                            
                        # If video only mode is enabled, move output video to base_dir and delete project_dir
                        if not is_sub_only and self.video_only_var.get():
                            parent_dir = os.path.dirname(project_dir)
                            final_video_dest = os.path.join(parent_dir, os.path.basename(output_path))
                            if os.path.exists(output_path):
                                if os.path.exists(final_video_dest):
                                    os.remove(final_video_dest)
                                shutil.move(output_path, final_video_dest)
                                output_path = final_video_dest
                            shutil.rmtree(project_dir, ignore_errors=True)
                            self.after(0, self.write_log, f"[INFO] Video Only Mode: Cleaned up project folder and saved video to {final_video_dest}")
                    except Exception as clean_e:
                        self.after(0, self.write_log, f"[WARNING] Failed to organize project files or clean up: {clean_e}")

                    # Log final success logs based on mode
                    if is_sub_only:
                        if project_dir:
                            sub_dir = os.path.join(project_dir, "subtitles")
                            for ext in [".srt", ".vtt", ".ass"]:
                                final_sub_path = os.path.join(sub_dir, f"{base_name}_dubbed{ext}")
                                if os.path.exists(final_sub_path):
                                    self.after(0, self.write_log, f"[SUCCESS] Subtitle files saved: {final_sub_path}")
                    else:
                        if os.path.exists(output_path):
                            self.after(0, self.write_log, f"[SUCCESS] Final video saved: {output_path}")

                    end_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    elapsed_sec = int(time.time() - start_time)
                    elapsed_str = f"{elapsed_sec // 60}m {elapsed_sec % 60}s"
                    self.after(0, self.write_log, f"[SUCCESS] Quick Start Dubbing complete! (End Time: {end_timestamp}, Elapsed: {elapsed_str})")
                    
                    # Save all to translation memory
                    for seg in translated:
                        self.add_to_translation_memory(seg.get("original_text", seg["text"]), seg["text"], target_lang=target_lang)
                        
                    # Generate Report
                    engine.generate_export_report(video_path, output_path, translated, start_time)
                    
                    # Open folder automatically
                    if is_sub_only:
                        folder = os.path.join(project_dir, "subtitles")
                    else:
                        if self.video_only_var.get():
                            folder = os.path.dirname(output_path)
                        else:
                            folder = os.path.join(project_dir, "exports")
                    if os.path.exists(folder):
                        try:
                            if sys.platform == "win32":
                                os.startfile(folder)
                            elif sys.platform == "darwin":
                                subprocess.Popen(["open", folder])
                            else:
                                subprocess.Popen(["xdg-open", folder])
                        except Exception as e:
                            self.after(0, self.write_log, f"[WARNING] Failed to open folder {folder}: {e}")
                            
                    if is_sub_only:
                        from tkinter import messagebox
                        self.after(0, lambda: messagebox.showinfo("Subtitle Only Complete", "Subtitle Only complete. Files saved to subtitles folder."))
                    
                    # Clear recovery save
                    self.clear_autosave()
                    
                except Exception as e:
                    if target_item:
                        target_item["status"] = "Error"
                        self.after(0, self.render_queue)
                    self.after(0, self.write_log, f"[QUICK START ERROR] Failed {os.path.basename(video_path)}: {e}")
                    
        except Exception as e:
            self.after(0, self.write_log, f"[QUICK START ERROR] Process failed: {e}")
        finally:
            self.processing = False
            self.after(0, lambda: self.btn_start.configure(state="normal", text="START DUBBING"))

    def autosave_project(self):
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            save_path = os.path.join(base_dir, "projects", "autosave_project.json")
            
            clean_queue = []
            for item in self.queue:
                clean_item = {k: v for k, v in item.items() if k != "widgets"}
                clean_queue.append(clean_item)
                
            state = {
                "queue": clean_queue,
                "speaker_voices": self.speaker_voices,
                "detected_speakers": self.detected_speakers,
                "translated_cache": self.translated_cache,
                "selected_video_path": self.selected_video_path,
                "custom_output_folder_path": self.custom_output_folder_path
            }
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=4)
        except Exception:
            pass

    def clear_autosave(self):
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            save_path = os.path.join(base_dir, "projects", "autosave_project.json")
            if os.path.exists(save_path):
                os.remove(save_path)
        except Exception:
            pass

    def check_autosave_recovery(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        save_path = os.path.join(base_dir, "projects", "autosave_project.json")
        if os.path.exists(save_path):
            from tkinter import messagebox
            ans = messagebox.askyesno(
                "Autosave Recovery",
                "An unfinalized session from a previous run was found. Would you like to recover your project state?"
            )
            if ans:
                try:
                    with open(save_path, "r", encoding="utf-8") as f:
                        state = json.load(f)
                    
                    self.queue = state.get("queue", [])
                    self.speaker_voices = state.get("speaker_voices", {})
                    self.detected_speakers = state.get("detected_speakers", {})
                    self.translated_cache = state.get("translated_cache", {})
                    self.selected_video_path = state.get("selected_video_path", "")
                    self.custom_output_folder_path = state.get("custom_output_folder_path", "")
                    
                    self.render_queue()
                    self.update_video_selector_values()
                    self.render_speaker_mapping()
                    
                    self.write_log("[SYSTEM] Recovered previous session project state successfully.")
                except Exception as e:
                    self.write_log(f"[WARNING] Failed to recover autosaved state: {e}")

    def search_logs(self, event=None):
        search_query = self.log_search_entry.get().strip().lower()
        self.log_text.tag_remove("search_hl", "1.0", "end")
        if not search_query:
            return
            
        curr = "1.0"
        while True:
            pos = self.log_text.search(search_query, curr, stopindex="end", nocase=True)
            if not pos:
                break
            end_pos = f"{pos}+{len(search_query)}c"
            self.log_text.tag_add("search_hl", pos, end_pos)
            curr = end_pos
            
        self.log_text.tag_config("search_hl", background="#555500", foreground="white")

    def copy_last_error_log(self):
        log_content = self.log_text.get("1.0", "end").splitlines()
        for line in reversed(log_content):
            if "ERROR" in line:
                self.clipboard_clear()
                self.clipboard_append(line)
                self.write_log(f"[SYSTEM] Copied last error to clipboard.")
                return
        self.write_log("[SYSTEM] No error logs found to copy.")

    def export_logs_to_file(self):
        filename = filedialog.asksaveasfilename(
            title="Export Telemetry Logs",
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt")]
        )
        if filename:
            try:
                content = self.log_text.get("1.0", "end")
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(content)
                self.write_log(f"[SUCCESS] Logs exported to: {filename}")
            except Exception as e:
                self.write_log(f"[ERROR] Failed to export logs: {e}")

    def get_video_duration(self, video_path):
        try:
            ffmpeg_path = DEFAULT_FFPROBE if os.path.exists(DEFAULT_FFPROBE) else "ffprobe"
            cmd = [ffmpeg_path, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path]
            result = process_manager.run_ffprobe(cmd, log_callback=None)
            return float(result.stdout.strip())
        except Exception:
            return 0.0

    def on_speaker_character_changed(self, old_spk, new_val):
        path = self.get_active_video_path()
        if not path:
            return
        char_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "characters")
        if os.path.exists(os.path.join(char_dir, f"{new_val}.json")):
            self.speaker_voices[path][old_spk] = f"Character: {new_val}"
            self.character_memory[old_spk] = f"Character: {new_val}"
            self.save_character_memory()
            self.autosave_project()
        self.render_speaker_mapping()

class PreFlightValidationWindow(ctk.CTkToplevel):
    def __init__(self, parent, is_quick_start=False, callback=None):
        super().__init__(parent)
        self.parent = parent
        self.is_quick_start = is_quick_start
        self.callback = callback
        
        self.title("📋 PRE-FLIGHT VALIDATION")
        self.geometry("600x420")
        self.configure(fg_color=DARK_BG)
        self.transient(parent)
        self.grab_set()
        
        self.create_widgets()
        
    def create_widgets(self):
        lbl_title = ctk.CTkLabel(self, text="📋 PRE-FLIGHT VALIDATION", font=ctk.CTkFont(size=14, weight="bold"), text_color=GOLD)
        lbl_title.pack(pady=(15, 10))
        
        chk_frame = ctk.CTkFrame(self, fg_color=CARD_BG, border_color=BORDER_GRAY, border_width=1)
        chk_frame.pack(fill="x", padx=20, pady=5)
        
        video_path = self.parent.get_active_video_path()
        has_video = bool(video_path and os.path.exists(video_path))
        
        active_keys = len(self.parent.config.get("gemini_pool", []))
        has_keys = active_keys > 0
        
        target_lang = self.parent.language_menu.get()
        
        out_mode = self.parent.config.get("output_mode", "Auto Sub-Folder")
        if out_mode == "Auto Sub-Folder":
            has_writable = True
            out_folder_disp = "Source Directory (Dubbed_Output)"
        else:
            out_folder = self.parent.custom_output_folder_path
            has_writable = bool(out_folder and os.path.exists(out_folder) and os.access(out_folder, os.W_OK))
            out_folder_disp = truncate_path(out_folder) if out_folder else "Not Selected"
            
        import shutil
        ffmpeg_exists = os.path.exists(DEFAULT_FFMPEG) or bool(shutil.which("ffmpeg"))
        
        import torch
        gpu_avail = torch.cuda.is_available()
        gpu_disp = "Available" if gpu_avail else "Not Available (Using CPU)"
        
        checks = [
            ("Video Loaded", "Ready" if has_video else "No Video Selected", GREEN if has_video else RED),
            ("Gemini API Keys", f"{active_keys} Keys Loaded" if has_keys else "No Keys in Pool", GREEN if has_keys else RED),
            ("Target Language", target_lang, GREEN),
            ("Output Destination", out_folder_disp, GREEN if has_writable else RED),
            ("FFmpeg Status", "Available" if ffmpeg_exists else "Not Found", GREEN if ffmpeg_exists else RED),
            ("GPU Acceleration", gpu_disp, GREEN if gpu_avail else GOLD)
        ]
        
        for idx, (name, val, col) in enumerate(checks):
            row = ctk.CTkFrame(chk_frame, fg_color="transparent")
            row.pack(fill="x", padx=15, pady=4)
            lbl_name = ctk.CTkLabel(row, text=name + ":", font=ctk.CTkFont(size=11, weight="bold"), text_color="white", width=150, anchor="w")
            lbl_name.pack(side="left")
            lbl_val = ctk.CTkLabel(row, text=val, font=ctk.CTkFont(size=11), text_color=col, anchor="w")
            lbl_val.pack(side="left", fill="x", expand=True)
            
        has_errors = not (has_video and has_keys and has_writable and ffmpeg_exists)
        
        bot_frame = ctk.CTkFrame(self, fg_color="transparent")
        bot_frame.pack(fill="x", padx=20, pady=(15, 10))
        
        btn_cancel = ctk.CTkButton(bot_frame, text="Cancel", width=100, height=32, fg_color="transparent", border_color=BORDER_GRAY, border_width=1, text_color="white", command=self.destroy)
        btn_cancel.pack(side="left")
        
        if has_errors:
            lbl_err = ctk.CTkLabel(bot_frame, text="❌ Please resolve red validation errors above to proceed.", font=ctk.CTkFont(size=11, weight="bold"), text_color=RED)
            lbl_err.pack(side="right", padx=10)
        else:
            btn_proceed = ctk.CTkButton(bot_frame, text="Proceed with Dubbing ⚡", width=180, height=32, fg_color=GOLD, text_color="black", font=ctk.CTkFont(weight="bold"), command=self.proceed)
            btn_proceed.pack(side="right")
            
    def proceed(self):
        self.destroy()
        if self.callback:
            self.callback()

class SubtitleStudioWindow(ctk.CTkToplevel):

    def rebuild_segment_selector(self):
        pass

    def __init__(self, parent, video_path):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path
        self.title("🎬 SUBTITLE STUDIO & STYLE EDITOR")
        self.geometry("980x720")
        
        # Premium Slate & Indigo Palette
        self.studio_bg = "#0b0f19"
        self.studio_card = "#111827"
        self.studio_border = "#1f2937"
        self.studio_text = "#f8fafc"
        self.studio_muted = "#9ca3af"
        self.studio_accent = "#6366f1"
        self.studio_accent_hover = "#818cf8"
        self.studio_green = "#059669"
        self.studio_green_hover = "#10b981"
        self.studio_amber = "#d97706"
        self.studio_amber_hover = "#f59e0b"
        self.studio_red = "#ef4444"
        
        self.configure(fg_color=self.studio_bg)
        
        self.segments = self.parent.translated_cache.get(video_path, [])
        self.anim_active = False
        self.anim_word_idx = -1
        self.fade_progress = 1.0
        self.preview_blur_simulated = False
        self.current_seg_idx = 0
        self._style_change_timer = None
        self.extract_preview_frame()
        self.create_widgets()
        
    def extract_preview_frame(self):
        self.preview_base_image = None
        try:
            import av
            container = av.open(self.video_path)
            stream = container.streams.video[0]
            
            # Find the timestamp of the selected segment
            target_time = 0.0
            if self.segments and 0 <= self.current_seg_idx < len(self.segments):
                target_time = self.segments[self.current_seg_idx].get("start", 0.0)
            else:
                for s in self.segments:
                    if s.get("text", "").strip():
                        target_time = s["start"]
                        break
            
            # Seek to target time in microseconds
            container.seek(int(target_time * 1000000), stream=stream)
            for frame in container.decode(video=0):
                self.preview_base_image = frame.to_image()
                break
            container.close()
        except Exception as e:
            print(f"[PREVIEW FRAME] Failed to extract frame: {e}")

    def on_segment_select(self, val):
        try:
            idx_str = val.split(":")[0].replace("#", "")
            self.current_seg_idx = int(idx_str) - 1
        except Exception:
            self.current_seg_idx = 0
            
        self.extract_preview_frame()
        self.refresh_preview()
        
    def create_widgets(self):
        colors = ["White", "Yellow", "Green", "Cyan", "Red", "Magenta", "Black", "Gray", "#FFD700", "#FF5733", "#33FF57", "#3357FF"]
        
        # Left Panel (Style Settings Tabview + Preview buttons)
        self.left_panel = ctk.CTkFrame(self, fg_color=self.studio_card, border_color=self.studio_border, border_width=1, width=340)
        self.left_panel.pack(side="left", fill="y", padx=15, pady=15)
        self.left_panel.pack_propagate(False)
        
        lbl_style_title = ctk.CTkLabel(self.left_panel, text="🎨 SUBTITLE STYLE EDITOR", font=ctk.CTkFont(size=13, weight="bold"), text_color=self.studio_accent)
        lbl_style_title.pack(pady=10)
        
        # Tabview styled with premium slate/indigo parameters
        self.tabview = ctk.CTkTabview(
            self.left_panel,
            height=380,
            fg_color=self.studio_card,
            segmented_button_selected_color=self.studio_accent,
            segmented_button_selected_hover_color=self.studio_accent_hover,
            segmented_button_unselected_color=self.studio_bg,
            segmented_button_unselected_hover_color=self.studio_border
        )
        self.tabview.pack(fill="both", expand=True, padx=5, pady=5)
        
        tab_text = self.tabview.add("Text Style")
        tab_bg = self.tabview.add("Background Style")
        tab_anim = self.tabview.add("Animation Style")
        
        def add_style_row_to(parent_frame, label, widget_cls, **widget_kwargs):
            row = ctk.CTkFrame(parent_frame, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=4)
            ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=11), text_color=self.studio_text, width=100, anchor="w").pack(side="left")
            
            # Apply premium styling for OptionMenus and Checkboxes
            if widget_cls == ctk.CTkOptionMenu:
                widget_kwargs.setdefault("fg_color", self.studio_border)
                widget_kwargs.setdefault("button_color", self.studio_border)
                widget_kwargs.setdefault("button_hover_color", self.studio_muted)
                widget_kwargs.setdefault("dropdown_fg_color", self.studio_card)
                widget_kwargs.setdefault("dropdown_hover_color", self.studio_accent)
                widget_kwargs.setdefault("dropdown_text_color", self.studio_text)
                widget_kwargs.setdefault("text_color", self.studio_text)
                widget_kwargs.setdefault("corner_radius", 6)
                widget_kwargs.setdefault("height", 24)
                widget_kwargs.setdefault("font", ctk.CTkFont(size=11))
            elif widget_cls == ctk.CTkCheckBox:
                widget_kwargs.setdefault("fg_color", self.studio_accent)
                widget_kwargs.setdefault("hover_color", self.studio_accent_hover)
                widget_kwargs.setdefault("text_color", self.studio_text)
                widget_kwargs.setdefault("font", ctk.CTkFont(size=11))
                widget_kwargs.setdefault("corner_radius", 4)
                widget_kwargs.setdefault("border_width", 2)
                widget_kwargs.setdefault("border_color", self.studio_border)
                
            w = widget_cls(row, **widget_kwargs)
            w.pack(side="left", fill="x", expand=True)
            return w

        def add_slider_row_to(parent_frame, label, from_val, to_val, current_val, steps=20, is_int=False):
            row = ctk.CTkFrame(parent_frame, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=4)
            ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=11), text_color=self.studio_text, width=100, anchor="w").pack(side="left")
            val_lbl = ctk.CTkLabel(row, text=str(current_val), font=ctk.CTkFont(size=10), text_color=self.studio_accent, width=30)
            
            def on_slider_move(val):
                v = int(float(val)) if is_int else round(float(val), 2)
                val_lbl.configure(text=str(v))
                self.on_style_change()
                
            slider = ctk.CTkSlider(
                row,
                from_=from_val,
                to=to_val,
                number_of_steps=steps,
                command=on_slider_move,
                fg_color=self.studio_border,
                progress_color=self.studio_accent,
                button_color=self.studio_accent,
                button_hover_color=self.studio_accent_hover,
                height=14
            )
            val_lbl.pack(side="right", padx=5)
            slider.pack(side="left", fill="x", expand=True)
            slider.set(current_val)
            return slider, val_lbl

        # --- 1. Text Style Tab ---
        self.font_menu = add_style_row_to(tab_text, "Font Family:", ctk.CTkOptionMenu,
                                          values=["Arial", "Segoe UI", "Georgia", "Times New Roman", "Courier New", "Impact", "Verdana"],
                                          command=self.on_style_change)
        self.font_menu.set(self.parent.config.get("sub_font_family", "Arial"))
        
        self.size_menu = add_style_row_to(tab_text, "Font Size:", ctk.CTkOptionMenu,
                                          values=["12", "14", "16", "18", "20", "24", "28", "32", "36", "40", "48"],
                                          command=self.on_style_change)
        self.size_menu.set(str(self.parent.config.get("sub_font_size", 20)))
        
        self.color_menu = add_style_row_to(tab_text, "Text Color:", ctk.CTkOptionMenu,
                                           values=colors,
                                           command=self.on_style_change)
        self.color_menu.set(self.parent.config.get("sub_text_color", "White"))
        
        self.outline_color_menu = add_style_row_to(tab_text, "Outline Color:", ctk.CTkOptionMenu,
                                                   values=colors,
                                                   command=self.on_style_change)
        self.outline_color_menu.set(self.parent.config.get("sub_outline_color", "Black"))
        
        self.outline_width_menu = add_style_row_to(tab_text, "Outline Width:", ctk.CTkOptionMenu,
                                                   values=["0", "1", "2", "3", "4", "5"],
                                                   command=self.on_style_change)
        self.outline_width_menu.set(str(self.parent.config.get("sub_outline_width", 2)))
        
        self.shadow_menu = add_style_row_to(tab_text, "Shadow Depth:", ctk.CTkOptionMenu,
                                            values=["0", "1", "2", "3", "4", "5"],
                                            command=self.on_style_change)
        self.shadow_menu.set(str(self.parent.config.get("sub_shadow", 1)))
        
        self.pos_menu = add_style_row_to(tab_text, "Position:", ctk.CTkOptionMenu,
                                         values=["Bottom", "Middle", "Top"],
                                         command=self.on_style_change)
        self.pos_menu.set(self.parent.config.get("sub_position", "Bottom"))
        
        self.align_menu = add_style_row_to(tab_text, "Alignment:", ctk.CTkOptionMenu,
                                           values=["Left", "Center", "Right"],
                                           command=self.on_style_change)
        self.align_menu.set(self.parent.config.get("sub_alignment", "Center"))

        # --- 2. Background Style Tab ---
        self.bg_mode_menu = add_style_row_to(tab_bg, "Bg Mode:", ctk.CTkOptionMenu,
                                             values=["None", "Solid Box", "Transparent Box", "Blur Box", "Full Width Blur Bar"],
                                             command=self.on_style_change)
        self.bg_mode_menu.set(self.parent.config.get("sub_bg_mode", "None"))
        
        self.bg_blur_slider, _ = add_slider_row_to(tab_bg, "Blur Strength:", 0, 30,
                                                   self.parent.config.get("sub_bg_blur_strength", 15), steps=30, is_int=True)
                                                   
        self.bg_opacity_slider, _ = add_slider_row_to(tab_bg, "Bg Opacity %:", 0, 100,
                                                       self.parent.config.get("sub_bg_opacity", 50), steps=20, is_int=True)
                                                       
        self.bg_radius_slider, _ = add_slider_row_to(tab_bg, "Corner Radius:", 0, 30,
                                                     self.parent.config.get("sub_bg_radius", 10), steps=30, is_int=True)
                                                     
        self.bg_padding_slider, _ = add_slider_row_to(tab_bg, "Box Padding:", 0, 40,
                                                      self.parent.config.get("sub_bg_padding", 10), steps=40, is_int=True)
                                                      
        self.bg_width_menu = add_style_row_to(tab_bg, "Box Width:", ctk.CTkOptionMenu,
                                              values=["Auto", "Full Width"],
                                              command=self.on_style_change)
        self.bg_width_menu.set(self.parent.config.get("sub_bg_width", "Auto"))

        # --- 3. Animation Style Tab ---
        self.anim_mode_menu = add_style_row_to(tab_anim, "Anim Mode:", ctk.CTkOptionMenu,
                                               values=["Static", "Line Fade In", "Word Highlight", "Word Reveal", "Karaoke Mode"],
                                               command=self.on_style_change)
        self.anim_mode_menu.set(self.parent.config.get("sub_anim_mode", "Static"))
        
        self.anim_hl_color_menu = add_style_row_to(tab_anim, "Highlight Color:", ctk.CTkOptionMenu,
                                                   values=colors,
                                                   command=self.on_style_change)
        self.anim_hl_color_menu.set(self.parent.config.get("sub_anim_highlight_color", "Yellow"))
        
        self.anim_scale_slider, _ = add_slider_row_to(tab_anim, "Word Scale %:", 100, 140,
                                                      self.parent.config.get("sub_anim_word_scale", 100), steps=40, is_int=True)
                                                      
        self.anim_speed_slider, _ = add_slider_row_to(tab_anim, "Anim Speed:", 0.5, 2.0,
                                                      self.parent.config.get("sub_anim_speed", 1.0), steps=15, is_int=False)
                                                      
        self.anim_fade_slider, _ = add_slider_row_to(tab_anim, "Fade Dur ms:", 100, 1000,
                                                     self.parent.config.get("sub_anim_fade_duration", 300), steps=18, is_int=True)
                                                     
        self.anim_max_words_slider, _ = add_slider_row_to(tab_anim, "Max Words/Line:", 5, 20,
                                                           self.parent.config.get("sub_anim_max_words", 10), steps=15, is_int=True)
                                                           
        self.anim_wrap_var = ctk.BooleanVar(value=self.parent.config.get("sub_anim_wrap", True))
        self.cb_anim_wrap = add_style_row_to(tab_anim, "Auto Wrap:", ctk.CTkCheckBox,
                                             text="Wrap Exceeding Lines", variable=self.anim_wrap_var,
                                             command=self.on_style_change)

        # --- 4. Preview & Actions Section (Bottom of Left Panel) ---
        preview_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        preview_frame.pack(fill="x", padx=10, pady=(10, 5))
        
        btn_grid = ctk.CTkFrame(preview_frame, fg_color="transparent")
        btn_grid.pack(fill="x", pady=2)
        btn_grid.grid_columnconfigure(0, weight=1)
        btn_grid.grid_columnconfigure(1, weight=1)
        
        self.btn_prev_static = ctk.CTkButton(
            btn_grid,
            text="👁 Preview Static",
            font=ctk.CTkFont(size=10, weight="bold"),
            height=26,
            fg_color=self.studio_border,
            hover_color=self.studio_muted,
            border_color=self.studio_border,
            border_width=1,
            text_color=self.studio_text,
            command=self.preview_static_action
        )
        self.btn_prev_static.grid(row=0, column=0, padx=2, pady=2, sticky="ew")
        
        self.btn_prev_blur = ctk.CTkButton(
            btn_grid,
            text="💧 Preview Blur",
            font=ctk.CTkFont(size=10, weight="bold"),
            height=26,
            fg_color=self.studio_border,
            hover_color=self.studio_muted,
            border_color=self.studio_border,
            border_width=1,
            text_color=self.studio_text,
            command=self.preview_blur_action
        )
        self.btn_prev_blur.grid(row=0, column=1, padx=2, pady=2, sticky="ew")
        
        self.btn_prev_anim = ctk.CTkButton(
            btn_grid,
            text="🎬 Preview Anim",
            font=ctk.CTkFont(size=10, weight="bold"),
            height=26,
            fg_color=self.studio_accent,
            hover_color=self.studio_accent_hover,
            text_color=self.studio_text,
            command=self.preview_anim_action
        )
        self.btn_prev_anim.grid(row=1, column=0, padx=2, pady=2, sticky="ew")
        
        self.btn_preview_burn = ctk.CTkButton(
            btn_grid,
            text="⚡ Preview Burn-In Video",
            font=ctk.CTkFont(size=10, weight="bold"),
            height=26,
            fg_color=self.studio_amber,
            hover_color=self.studio_amber_hover,
            text_color=self.studio_text,
            command=self.preview_burn_in
        )
        self.btn_preview_burn.grid(row=1, column=1, padx=2, pady=2, sticky="ew")
        
        self.btn_save_close = ctk.CTkButton(
            preview_frame,
            text="Save & Close Settings",
            font=ctk.CTkFont(size=11, weight="bold"),
            height=28,
            fg_color=self.studio_green,
            hover_color=self.studio_green_hover,
            text_color=self.studio_text,
            command=self.save_and_close
        )
        self.btn_save_close.pack(fill="x", pady=(5, 0))

        # Right Panel (Preview & Schema)
        self.right_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.right_panel.pack(side="right", fill="both", expand=True, padx=(0, 15), pady=15)
        
        # 1. Safe Area Preview Schematic - Expanded height to 380 to fit the diagnostics bar
        self.safe_frame = ctk.CTkFrame(self.right_panel, fg_color=self.studio_card, border_color=self.studio_border, border_width=1, height=380)
        self.safe_frame.pack(side="top", fill="both", expand=True, pady=(0, 10))
        self.safe_frame.pack_propagate(False)
        
        hdr_row = ctk.CTkFrame(self.safe_frame, fg_color="transparent")
        hdr_row.pack(fill="x", padx=15, pady=8)
        
        ctk.CTkLabel(hdr_row, text="📺 SAFE AREA PLACEMENT GUIDE", font=ctk.CTkFont(size=12, weight="bold"), text_color=self.studio_accent).pack(side="left")
        
        # Segment dropdown selector
        seg_options = []
        for idx, seg in enumerate(self.segments):
            text_preview = seg.get("text", "").strip().replace("\n", " ")
            if len(text_preview) > 20:
                text_preview = text_preview[:17] + "..."
            seg_options.append(f"#{idx+1}: {text_preview}")
            
        if not seg_options:
            seg_options = ["No Segments"]
            
        self.seg_selector = ctk.CTkOptionMenu(
            hdr_row,
            values=seg_options,
            font=ctk.CTkFont(size=10),
            width=160,
            height=24,
            command=self.on_segment_select,
            fg_color=self.studio_border,
            button_color=self.studio_border,
            button_hover_color=self.studio_muted,
            dropdown_fg_color=self.studio_card,
            dropdown_hover_color=self.studio_accent,
            dropdown_text_color=self.studio_text,
            text_color=self.studio_text
        )
        self.seg_selector.pack(side="right", padx=(5, 0))
        
        self.safe_canvas = ctk.CTkCanvas(self.safe_frame, bg=self.studio_bg, highlightthickness=1, highlightbackground=self.studio_border)
        self.safe_canvas.pack(fill="both", expand=True, padx=15, pady=(0, 10))
        

        # 2. Bottom Grid holding Timeline (left) and Quality Check (right)
        self.bottom_grid = ctk.CTkFrame(self.right_panel, fg_color="transparent", height=290)
        self.bottom_grid.pack(side="bottom", fill="x", pady=0)
        self.bottom_grid.pack_propagate(False)
        
        # Timeline preview on the left side of bottom grid
        self.preview_box_frame = ctk.CTkFrame(self.bottom_grid, fg_color=self.studio_card, border_color=self.studio_border, border_width=1)
        self.preview_box_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self.preview_box_frame.pack_propagate(False)
        
        timeline_header = ctk.CTkFrame(self.preview_box_frame, fg_color="transparent")
        timeline_header.pack(fill="x", side="top", padx=15, pady=(5, 2))
        
        ctk.CTkLabel(timeline_header, text="📝 SUBTITLE PREVIEW & TIMELINE LINES", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.studio_accent).pack(side="left")
        
        # Subtitle Action Toolbar — Edit only
        self.timeline_toolbar = ctk.CTkFrame(self.preview_box_frame, fg_color="transparent")
        self.timeline_toolbar.pack(fill="x", side="top", padx=15, pady=(2, 5))
        
        self.btn_edit_line = ctk.CTkButton(
            self.timeline_toolbar,
            text="📝 Edit",
            font=ctk.CTkFont(size=10, weight="bold"),
            width=60,
            height=22,
            fg_color=self.studio_border,
            hover_color=self.studio_muted,
            text_color=self.studio_text,
            command=self.edit_selected_line
        )
        self.btn_edit_line.pack(side="left", padx=2)

        self.btn_overlays = ctk.CTkButton(
            self.timeline_toolbar,
            text="⚙ Overlays",
            font=ctk.CTkFont(size=10, weight="bold"),
            width=80,
            height=22,
            fg_color=self.studio_accent,
            hover_color=self.studio_accent_hover,
            text_color=self.studio_text,
            command=self.parent.open_overlay_editor
        )
        self.btn_overlays.pack(side="left", padx=2)

        
        self.txt_preview = ctk.CTkTextbox(self.preview_box_frame, fg_color=self.studio_bg, text_color=self.studio_text, border_color=self.studio_border, border_width=1, font=ctk.CTkFont(size=11))
        self.txt_preview.pack(fill="both", expand=True, padx=15, pady=(0, 5))
        
        # Subtitle Statistics Bar (Point 8)
        self.stats_bar = ctk.CTkFrame(self.preview_box_frame, fg_color=self.studio_bg, height=26)
        self.stats_bar.pack(fill="x", side="bottom", padx=15, pady=(0, 10))
        self.stats_bar.pack_propagate(False)
        
        self.lbl_stat_lines = ctk.CTkLabel(self.stats_bar, text="Lines: 0", font=ctk.CTkFont(size=10), text_color=self.studio_text)
        self.lbl_stat_lines.pack(side="left", padx=10)
        
        self.lbl_stat_avg_dur = ctk.CTkLabel(self.stats_bar, text="Avg Dur: 0.0s", font=ctk.CTkFont(size=10), text_color=self.studio_text)
        self.lbl_stat_avg_dur.pack(side="left", padx=10)
        
        self.lbl_stat_avg_wpl = ctk.CTkLabel(self.stats_bar, text="Avg Words: 0.0", font=ctk.CTkFont(size=10), text_color=self.studio_text)
        self.lbl_stat_avg_wpl.pack(side="left", padx=10)
        
        self.lbl_stat_readability = ctk.CTkLabel(self.stats_bar, text="Readability: N/A", font=ctk.CTkFont(size=10, weight="bold"), text_color=self.studio_green)
        self.lbl_stat_readability.pack(side="right", padx=10)
        
        # Quality Check warnings on the right side of bottom grid
        self.qc_frame = ctk.CTkFrame(self.bottom_grid, fg_color=self.studio_card, border_color=self.studio_border, border_width=1)
        self.qc_frame.pack(side="right", fill="both", expand=True)
        self.qc_frame.pack_propagate(False)
        
        ctk.CTkLabel(self.qc_frame, text="🔍 DUBBING SUBTITLE QUALITY CHECK", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.studio_accent).pack(anchor="w", padx=15, pady=5)
        
        self.txt_qc = ctk.CTkTextbox(self.qc_frame, fg_color=self.studio_bg, text_color=self.studio_text, border_color=self.studio_border, border_width=1, font=ctk.CTkFont(size=10))
        self.txt_qc.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        
        self.refresh_preview()
        
    def edit_selected_line(self):
        if not self.segments or not (0 <= self.current_seg_idx < len(self.segments)):
            return
        seg = self.segments[self.current_seg_idx]
        initial_text = seg.get("text", "")
        
        def save_callback(new_text):
            self.segments[self.current_seg_idx]["text"] = new_text
            if hasattr(self, "rebuild_segment_selector"): self.rebuild_segment_selector()
            self.refresh_preview()
            
        dialog = EditTextDialog(self, "Edit Subtitle Line", initial_text, save_callback)
        

    def preview_static_action(self):
        self.anim_active = False
        self.preview_blur_simulated = False
        self.refresh_preview(active_word_idx=-1)
        
    def preview_blur_action(self):
        self.anim_active = False
        self.preview_blur_simulated = True
        self.refresh_preview(active_word_idx=-1)
        
    def preview_anim_action(self):
        self.anim_active = True
        self.anim_word_idx = 0
        self.fade_progress = 0.0
        self.preview_blur_simulated = True
        self.step_canvas_animation()

    def step_canvas_animation(self):
        if not self.winfo_exists() or not self.anim_active:
            return
            
        if not self.segments or not (0 <= self.current_seg_idx < len(self.segments)):
            self.anim_active = False
            return
            
        seg = self.segments[self.current_seg_idx]
        preview_text = seg.get("text", "").strip()
        words = preview_text.split()
        anim_mode = self.anim_mode_menu.get()
        
        speed = float(self.anim_speed_slider.get())
        
        if anim_mode == "Line Fade In":
            self.refresh_preview(active_word_idx=-1)
            self.fade_progress += 0.1
            if self.fade_progress > 1.0:
                self.fade_progress = 0.0
            # Fade duration ms configured by user divided by speed, divided into 10 steps
            fade_dur = int(self.anim_fade_slider.get())
            delay = int((fade_dur / 10.0) / speed)
            delay = max(20, min(500, delay))
        else:
            if not words:
                self.anim_active = False
                return
                
            self.refresh_preview(active_word_idx=self.anim_word_idx)
            
            self.anim_word_idx += 1
            if self.anim_word_idx >= len(words):
                self.anim_word_idx = 0
                
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            dur = max(0.5, end - start)
            word_dur = dur / len(words)
            delay = int((word_dur * 1000) / speed)
            delay = max(100, min(2000, delay))
            
        self.after(delay, self.step_canvas_animation)

    def on_style_change(self, *args):
        if hasattr(self, "_style_change_timer") and self._style_change_timer is not None:
            try:
                self.after_cancel(self._style_change_timer)
            except Exception:
                pass
            self._style_change_timer = None
        self._style_change_timer = self.after(150, self._execute_style_change)

    def _execute_style_change(self):
        self._style_change_timer = None
        if not self.winfo_exists():
            return
            
        self.parent.config["sub_font_family"] = self.font_menu.get()
        self.parent.config["sub_font_size"] = int(self.size_menu.get())
        self.parent.config["sub_text_color"] = self.color_menu.get()
        self.parent.config["sub_outline_color"] = self.outline_color_menu.get()
        self.parent.config["sub_outline_width"] = int(self.outline_width_menu.get())
        self.parent.config["sub_shadow"] = int(self.shadow_menu.get())
        self.parent.config["sub_position"] = self.pos_menu.get()
        self.parent.config["sub_alignment"] = self.align_menu.get()
        
        self.parent.config["sub_bg_mode"] = self.bg_mode_menu.get()
        self.parent.config["sub_bg_blur_strength"] = int(self.bg_blur_slider.get())
        self.parent.config["sub_bg_opacity"] = int(self.bg_opacity_slider.get())
        self.parent.config["sub_bg_radius"] = int(self.bg_radius_slider.get())
        self.parent.config["sub_bg_padding"] = int(self.bg_padding_slider.get())
        self.parent.config["sub_bg_width"] = self.bg_width_menu.get()
        
        self.parent.config["sub_anim_mode"] = self.anim_mode_menu.get()
        self.parent.config["sub_anim_highlight_color"] = self.anim_hl_color_menu.get()
        self.parent.config["sub_anim_word_scale"] = int(self.anim_scale_slider.get())
        self.parent.config["sub_anim_speed"] = float(self.anim_speed_slider.get())
        self.parent.config["sub_anim_fade_duration"] = int(self.anim_fade_slider.get())
        self.parent.config["sub_anim_max_words"] = int(self.anim_max_words_slider.get())
        self.parent.config["sub_anim_wrap"] = self.anim_wrap_var.get()
        
        self.parent.save_config()
        self.refresh_preview()
        
    def refresh_preview(self, active_word_idx=-1):
        if not self.winfo_exists():
            return
            
        # Configure tags on the underlying Tkinter text widget for Timeline Preview
        try:
            self.txt_preview._textbox.tag_config("timecode", foreground="#818cf8", font=("Segoe UI", 10, "bold"))
            self.txt_preview._textbox.tag_config("speaker", foreground="#9ca3af", font=("Segoe UI", 9))
            self.txt_preview._textbox.tag_config("original", foreground="#64748b", font=("Segoe UI", 9, "italic"))
            self.txt_preview._textbox.tag_config("translated", foreground="#f8fafc", font=("Segoe UI", 10, "bold"))
            self.txt_preview._textbox.tag_config("separator", foreground="#334155", font=("Segoe UI", 9))
        except Exception:
            pass
            
        self.txt_preview.configure(state="normal")
        self.txt_preview.delete("1.0", "end")
        
        from dubber_core import format_vtt_time
        for idx, seg in enumerate(self.segments):
            start_str = format_vtt_time(seg["start"])
            end_str = format_vtt_time(seg["end"])
            speaker = seg.get("speaker", "Unknown")
            orig = seg.get("original_text", "").strip()
            trans = seg.get("text", "").strip()
            
            try:
                self.txt_preview._textbox.insert("end", f"[{idx+1}] {start_str} --> {end_str}\n", "timecode")
                self.txt_preview._textbox.insert("end", f"  Speaker: {speaker}\n", "speaker")
                self.txt_preview._textbox.insert("end", f"  Original: \"{orig}\"\n", "original")
                self.txt_preview._textbox.insert("end", f"  Translated: \"{trans}\"\n", "translated")
                self.txt_preview._textbox.insert("end", f"  {'-' * 45}\n", "separator")
            except Exception:
                # Fallback to plain insertion if tag config fails
                self.txt_preview.insert("end", f"[{idx+1}] {start_str} --> {end_str}\n")
                self.txt_preview.insert("end", f"  Speaker: {speaker}\n")
                self.txt_preview.insert("end", f"  Original: \"{orig}\"\n")
                self.txt_preview.insert("end", f"  Translated: \"{trans}\"\n")
                self.txt_preview.insert("end", f"  {'-' * 45}\n")
            
        self.txt_preview.configure(state="disabled")
        
        # Calculate statistics
        total_lines = len(self.segments)
        total_duration = 0.0
        total_words = 0
        total_chars = 0
        for seg in self.segments:
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)
            total_duration += max(0.0, end - start)
            text = seg.get("text", "").strip()
            total_words += len(text.split())
            total_chars += len(text)
            
        avg_dur = (total_duration / total_lines) if total_lines > 0 else 0.0
        avg_wpl = (total_words / total_lines) if total_lines > 0 else 0.0
        avg_cps = (total_chars / total_duration) if total_duration > 0 else 0.0
        
        # Update statistics labels safely
        try:
            if self.winfo_exists():
                self.lbl_stat_lines.configure(text=f"Lines: {total_lines}")
                self.lbl_stat_avg_dur.configure(text=f"Avg Dur: {avg_dur:.1f}s")
                self.lbl_stat_avg_wpl.configure(text=f"Avg Words: {avg_wpl:.1f}")
                
                if avg_cps == 0:
                    self.lbl_stat_readability.configure(text="Readability: N/A", text_color=self.studio_text)
                elif avg_cps <= 12:
                    self.lbl_stat_readability.configure(text="Readability: Easy (Comfortable)", text_color=self.studio_green)
                elif avg_cps <= 16:
                    self.lbl_stat_readability.configure(text="Readability: Moderate (Normal)", text_color=self.studio_amber)
                else:
                    self.lbl_stat_readability.configure(text="Readability: Hard (Too Fast)", text_color=self.studio_red)
        except Exception:
            pass
            
        self.safe_canvas.delete("all")
        self.safe_canvas.update()
        cw = self.safe_canvas.winfo_width()
        ch = self.safe_canvas.winfo_height()
        if cw < 10: cw = 580
        if ch < 10: ch = 280
        
        from PIL import Image, ImageDraw, ImageFilter, ImageTk, ImageFont
        
        # Load extracted video frame as preview background, or fallback to studio background
        if hasattr(self, "preview_base_image") and self.preview_base_image:
            bg_pil = self.preview_base_image.copy().resize((cw, ch), Image.Resampling.LANCZOS)
        else:
            bg_pil = Image.new("RGBA", (cw, ch), (15, 23, 42, 255))
        draw_pil = ImageDraw.Draw(bg_pil)
        
        # Proportional scale factor based on standard 1280x720 video layout
        scale_factor = cw / 1280.0
        
        # Draw elegant, subtle safe area boundary guides (5% margin)
        margin_x = int(cw * 0.05)
        margin_y = int(ch * 0.05)
        draw_pil.rectangle([margin_x, margin_y, cw - margin_x, ch - margin_y], outline=(71, 85, 105, 120), width=1)
        
        # Subtle indigo alignment reticle (crosshair center lines)
        reticle_color = (99, 102, 241, 60) # Indigo with 24% opacity
        # Horizontal center line
        for x in range(margin_x, cw - margin_x, 8):
            if (x // 8) % 2 == 0:
                draw_pil.line([x, ch // 2, x + 4, ch // 2], fill=reticle_color, width=1)
        # Vertical center line
        for y in range(margin_y, ch - margin_y, 8):
            if (y // 8) % 2 == 0:
                draw_pil.line([cw // 2, y, cw // 2, y + 4], fill=reticle_color, width=1)
                
        align = self.align_menu.get().lower()
        pos = self.pos_menu.get().lower()
        
        font_family = self.font_menu.get()
        font_size = int(self.size_menu.get())
        fs_preview = max(8, int(font_size * scale_factor))
        padding = int(self.bg_padding_slider.get())
        padding_preview = max(2, int(padding * scale_factor))
        
        # Get active segment text for rendering
        if self.segments and 0 <= self.current_seg_idx < len(self.segments):
            seg = self.segments[self.current_seg_idx]
            preview_text = seg.get("text", "").strip()
            start_time = seg.get("start", 0.0)
            end_time = seg.get("end", 0.0)
        else:
            preview_text = "Vương quốc đang sụp đổ."
            start_time = 0.0
            end_time = 2.0
            
        dur = end_time - start_time
        
        # Line wrapping estimation for preview
        if self.anim_wrap_var.get():
            words = preview_text.split()
            wrapped_lines = []
            current_line = []
            for w in words:
                current_line.append(w)
                if len(current_line) >= int(self.anim_max_words_slider.get()) or len(" ".join(current_line)) > 42:
                    wrapped_lines.append(" ".join(current_line))
                    current_line = []
            if current_line:
                wrapped_lines.append(" ".join(current_line))
            preview_lines = wrapped_lines
        else:
            preview_lines = preview_text.splitlines()
            if not preview_lines:
                preview_lines = [preview_text]
                
        num_lines = len(preview_lines)
        
        # Helpers for PIL text measurement and loading
        def load_pil_font(font_name, size, bold=True, text=""):
            from language_registry import get_writing_system
            writing_sys = get_writing_system(self.parent.language_menu.get())
            return self.parent.load_pil_font_helper(font_name, size, bold, text, writing_sys)
 
        font_pil = load_pil_font(font_family, fs_preview, bold=True, text=preview_text)
        
        def get_text_width(draw, text_val, font):
            if hasattr(draw, "textlength"):
                return draw.textlength(text_val, font=font)
            else:
                bbox = font.getbbox(text_val) if hasattr(font, "getbbox") else (0, 0, len(text_val)*6, 10)
                return bbox[2] - bbox[0]
 
        max_line_len_chars = max(len(l) for l in preview_lines) if preview_lines else 0
        
        # Calculate actual rendered width of the longest line in PIL
        max_line_width_px = 0
        if preview_lines:
            for l in preview_lines:
                w_px = get_text_width(draw_pil, l, font_pil)
                if w_px > max_line_width_px:
                    max_line_width_px = w_px
                    
        box_w = int(max_line_width_px) + 2 * padding_preview
        box_h = int(num_lines * fs_preview * 1.3) + 2 * padding_preview
        
        if self.bg_width_menu.get() == "Full Width" or self.bg_mode_menu.get() == "Full Width Blur Bar":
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
            
        x1 = max(10, int(cx - box_w / 2))
        x2 = min(cw - 10, int(cx + box_w / 2))
        y1 = max(10, int(cy - box_h / 2))
        y2 = min(ch - 10, int(cy + box_h / 2))
        
        bg_mode = self.bg_mode_menu.get()
        opacity = int(self.bg_opacity_slider.get()) / 100.0
        radius = int(self.bg_radius_slider.get())
        radius_preview = max(0, int(radius * scale_factor))
        blur_strength = int(self.bg_blur_slider.get())
        blur_strength_preview = max(0, int(blur_strength * scale_factor))
        
        # 1. Preview background modes (Blur Box, Solid, Transparent, None)
        # Always simulate blur when Blur Box or Full Width Blur Bar is selected, so previews synchronize instantly
        if bg_mode in ["Blur Box", "Full Width Blur Bar"] and blur_strength_preview > 0:
            box_region = bg_pil.crop((x1, y1, x2, y2))
            box_region = box_region.filter(ImageFilter.GaussianBlur(radius=blur_strength_preview))
            tint_layer = Image.new("RGBA", box_region.size, (0, 0, 0, int(opacity * 255)))
            box_composite = Image.alpha_composite(box_region.convert("RGBA"), tint_layer)
            
            mask = Image.new("L", box_region.size, 0)
            mask_draw = ImageDraw.Draw(mask)
            mask_draw.rounded_rectangle([0, 0, box_region.size[0], box_region.size[1]], radius=radius_preview, fill=255)
            bg_pil.paste(box_composite, (x1, y1), mask)
            
        elif bg_mode in ["Solid Box", "Transparent Box"] or (bg_mode in ["Blur Box", "Full Width Blur Bar"] and blur_strength_preview <= 0):
            overlay = Image.new("RGBA", (cw, ch))
            overlay_draw = ImageDraw.Draw(overlay)
            box_alpha = 255 if bg_mode == "Solid Box" else int(opacity * 255)
            overlay_draw.rounded_rectangle([x1, y1, x2, y2], radius=radius_preview, fill=(0, 0, 0, box_alpha), outline=(68, 68, 68, 255))
            bg_pil = bg_pil.convert("RGBA")
            overlay = overlay.convert("RGBA")
            bg_pil = Image.alpha_composite(bg_pil, overlay)
            
        # Color parsing
        text_color_val = self.color_menu.get()
        hl_color_val = self.anim_hl_color_menu.get()
        anim_mode = self.anim_mode_menu.get()
        
        c_fill = text_color_val if text_color_val.startswith("#") else text_color_val.lower()
        hl_fill = hl_color_val if hl_color_val.startswith("#") else hl_color_val.lower()
        
        # Color interpolation for Line Fade In
        def interpolate_color(color1_hex, color2_hex, pct):
            def parse_hex(c):
                c = c.lstrip('#')
                if len(c) == 3:
                    c = "".join(x*2 for x in c)
                return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
            try:
                r1, g1, b1 = parse_hex(color1_hex)
                r2, g2, b2 = parse_hex(color2_hex)
                r = int(r1 + (r2 - r1) * pct)
                g = int(g1 + (g2 - g1) * pct)
                b = int(b1 + (b2 - b1) * pct)
                return f"#{r:02x}{g:02x}{b:02x}"
            except Exception:
                return color2_hex
                
        if anim_mode == "Line Fade In" and self.anim_active:
            c_fill = interpolate_color("#1a1a1a", c_fill, self.fade_progress)
            
        # Draw subtitles directly in PIL to use the same renderer structure as export
        draw_pil_subs = ImageDraw.Draw(bg_pil)
        
        # Outline and Shadow settings (scaled)
        try:
            out_w = int(self.outline_width_menu.get())
        except Exception:
            out_w = 0
        out_w_preview = max(0, int(out_w * scale_factor))
        out_c = self.outline_color_menu.get()
        out_c = out_c.lower() if not out_c.startswith("#") else out_c
        try:
            sh_d = int(self.shadow_menu.get())
        except Exception:
            sh_d = 0
        sh_d_preview = max(0, int(sh_d * scale_factor))
 
        # Subtitle drawing helper
        def draw_pil_text_with_effects(draw, x, y, text_val, font, fill_color, stroke_width, stroke_fill, shadow_depth, anchor):
            try:
                if shadow_depth > 0:
                    draw.text((x + shadow_depth, y + shadow_depth), text_val, font=font, fill=stroke_fill, 
                              stroke_width=stroke_width, stroke_fill=stroke_fill, anchor=anchor)
                draw.text((x, y), text_val, font=font, fill=fill_color, 
                          stroke_width=stroke_width, stroke_fill=stroke_fill, anchor=anchor)
            except Exception:
                # Bbox-based manual alignment fallback for default fonts
                bbox = font.getbbox(text_val) if hasattr(font, "getbbox") else (0, 0, len(text_val)*6, 10)
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                if anchor[0] == 'm': x = x - w / 2
                elif anchor[0] == 'r': x = x - w
                if anchor[1] == 'm': y = y - h / 2
                elif anchor[1] == 'b': y = y - h
                if shadow_depth > 0:
                    draw.text((x + shadow_depth, y + shadow_depth), text_val, font=font, fill=stroke_fill)
                draw.text((x, y), text_val, font=font, fill=fill_color)
 
        words = preview_text.split()
        
        # 2. Preview animation modes (Word Highlight, Reveal, Karaoke, Static)
        if active_word_idx >= 0 and anim_mode in ["Word Highlight", "Karaoke Mode", "Word Reveal"]:
            space_w = get_text_width(draw_pil_subs, " ", font_pil)
            
            # Precompute drawn words and fonts so we can measure exact total width
            drawn_words = []
            word_fonts = []
            for i, w in enumerate(words):
                is_active = (i == active_word_idx)
                if is_active and anim_mode in ["Word Highlight", "Karaoke Mode"]:
                    scale_pct = int(self.anim_scale_slider.get()) / 100.0
                    fs_val = int(fs_preview * scale_pct)
                    f_w = load_pil_font(font_family, fs_val, bold=True)
                    w_d = w
                else:
                    f_w = font_pil
                    w_d = w
                drawn_words.append(w_d)
                word_fonts.append(f_w)
                
            if anim_mode == "Word Reveal":
                visible_words = drawn_words[:active_word_idx+1]
                visible_fonts = word_fonts[:active_word_idx+1]
            else:
                visible_words = drawn_words
                visible_fonts = word_fonts
                
            word_widths = [get_text_width(draw_pil_subs, visible_words[i], visible_fonts[i]) for i in range(len(visible_words))]
            total_w = sum(word_widths) + space_w * (len(visible_words) - 1)
            
            if align == "left":
                current_x = x1 + padding_preview
            elif align == "right":
                current_x = x2 - padding_preview - total_w
            else:
                current_x = cx - total_w / 2
                
            for i in range(len(visible_words)):
                w_d = visible_words[i]
                font_word = visible_fonts[i]
                is_active = (i == active_word_idx)
                color = hl_fill if is_active else c_fill
                
                draw_pil_text_with_effects(
                    draw_pil_subs, current_x, cy, w_d, font_word, color,
                    out_w_preview, out_c, sh_d_preview, "lm"
                )
                current_x += word_widths[i] + space_w
        else:
            for line_idx, line_text in enumerate(preview_lines):
                line_y = cy - (num_lines - 1) * fs_preview * 0.65 + line_idx * fs_preview * 1.3
                tx = cx
                if align == "left":
                    tx = x1 + padding_preview
                    anchor_type = "lm"
                elif align == "right":
                    tx = x2 - padding_preview
                    anchor_type = "rm"
                else:
                    tx = cx
                    anchor_type = "mm"
                
                draw_pil_text_with_effects(
                    draw_pil_subs, tx, line_y, line_text, font_pil, c_fill,
                    out_w_preview, out_c, sh_d_preview, anchor_type
                )
                
        # Draw active overlays on subtitle studio preview
        if self.parent.config.get("text_overlay_enabled", False):
            draw_overlays_on_pil(bg_pil, start_time, cw, ch, scale_factor, self.parent.config, segments=self.segments)

        self.preview_bg_photo = ImageTk.PhotoImage(bg_pil)
        self.safe_canvas.create_image(0, 0, image=self.preview_bg_photo, anchor="nw")

        
        # Verify generated ASS subtitle tags exist (ISSUE 6)
        def verify_ass_generation(anim_mode, text, start, end, primary_color, secondary_color):
            try:
                if not text or start is None or end is None or start >= end:
                    return False
                words_list = text.split()
                if not words_list:
                    return False
                if anim_mode == "Static" or anim_mode == "Line Fade In":
                    return True
                elif anim_mode == "Karaoke Mode":
                    dur_sec = end - start
                    word_dur_cs = int((dur_sec * 100) // len(words_list))
                    return word_dur_cs > 0
                elif anim_mode == "Word Highlight":
                    return len(secondary_color) > 0
                elif anim_mode == "Word Reveal":
                    return len(words_list) > 0
                return False
            except Exception:
                return False
 
        ass_valid = verify_ass_generation(anim_mode, preview_text, start_time, end_time, c_fill, hl_fill)
        

        # 3. Validation and Quality Checks Panel Calculations (ISSUE 4)
        qc_warnings = []
        total_chars = 0
        total_duration = 0.0
        max_line_len = 0
        overlap_count = 0
        missing_translation_count = 0
        long_line_count = 0
        karaoke_timing_count = 0
        karaoke_timing_warning_count = 0
        max_cps = 0.0
        
        for idx, seg in enumerate(self.segments):
            text = seg.get("text", "").strip()
            orig = seg.get("original_text", "").strip()
            start = seg.get("start", None)
            end = seg.get("end", None)
            
            # 1) Check empty translation
            if not text:
                missing_translation_count += 1
                qc_warnings.append(f"Seg {idx+1}: Empty translation")
                continue
                
            # 2) Check missing timestamp
            if start is None or end is None:
                qc_warnings.append(f"Seg {idx+1}: Missing timestamp")
                continue
                
            dur = end - start
            if dur > 0:
                total_duration += dur
                cps = len(text) / dur
                if cps > max_cps:
                    max_cps = cps
                
            total_chars += len(text)
            lines_in_seg = text.splitlines()
            
            # 3) Check line too long
            for l in lines_in_seg:
                max_line_len = max(max_line_len, len(l))
                if len(l) > 42:
                    long_line_count += 1
                    if not self.anim_wrap_var.get():
                        qc_warnings.append(f"Seg {idx+1}: Line too long ({len(l)} chars)")
                    
            # 4) Check subtitle overlap
            if idx > 0:
                prev_end = self.segments[idx-1].get("end", None)
                if prev_end is not None and start < prev_end and (prev_end - start) >= 0.01:
                    overlap_count += 1
                    qc_warnings.append(f"Seg {idx+1}: Subtitle overlap with previous segment by {(prev_end - start):.2f}s")
                    
            # 5) Check reading speed too fast
            words_count = len(text.split())
            if dur > 0 and words_count / dur > 6.0:
                qc_warnings.append(f"Seg {idx+1}: Reading speed too fast ({words_count/dur:.1f} words/sec)")
                
            # 6) Check animation timing too fast
            if words_count > 0 and dur > 0:
                karaoke_timing_count += 1
                sec_per_word = dur / words_count
                if anim_mode != "Static" and sec_per_word < 0.15:
                    karaoke_timing_warning_count += 1
                    qc_warnings.append(f"Seg {idx+1}: Animation timing too fast ({sec_per_word:.2f}s per word)")
                    
            # 7) Check unsafe subtitle position
            # Use safety margins margin_x, margin_y
            seg_w = int(len(text) * fs_preview * 0.58) + 2 * padding_preview
            seg_h = fs_preview + 2 * padding_preview
            if self.bg_width_menu.get() == "Full Width":
                seg_w = cw - 2 * margin_x
                seg_cx = cw / 2
            else:
                if align == "left":
                    seg_cx = margin_x + seg_w / 2
                elif align == "right":
                    seg_cx = cw - margin_x - seg_w / 2
                else:
                    seg_cx = cw / 2
            if pos == "top":
                seg_cy = margin_y + seg_h / 2
            elif pos == "middle":
                seg_cy = ch / 2
            else:
                seg_cy = ch - margin_y - seg_h / 2
                
            sx1 = int(seg_cx - seg_w / 2)
            sx2 = int(seg_cx + seg_w / 2)
            sy1 = int(seg_cy - seg_h / 2)
            sy2 = int(seg_cy + seg_h / 2)
            if sx1 < margin_x or sx2 > cw - margin_x or sy1 < margin_y or sy2 > ch - margin_y:
                qc_warnings.append(f"Seg {idx+1}: Unsafe subtitle position (exceeds safety margins)")
                
        # Global style level checks
        if text_color_val.lower() == hl_color_val.lower():
            qc_warnings.append("Global: Highlight color matches primary text color. Highlighting will be unreadable.")
            
        avg_cps = (total_chars / total_duration) if total_duration > 0 else 0.0
        
        # Populate Quality Check panel with green/yellow/red status
        self.txt_qc.configure(state="normal")
        self.txt_qc.delete("1.0", "end")
        
        try:
            self.txt_qc._textbox.tag_config("green", foreground="#10b981")
            self.txt_qc._textbox.tag_config("yellow", foreground="#f59e0b")
            self.txt_qc._textbox.tag_config("red", foreground="#ef4444")
            self.txt_qc._textbox.tag_config("header", foreground="#f8fafc", font=("Segoe UI", 10, "bold"))
            self.txt_qc._textbox.tag_config("bold", font=("Segoe UI", 9, "bold"))
        except Exception:
            pass
        
        try:
            self.txt_qc._textbox.insert("end", "=== DUBBING SUBTITLE QUALITY CHECK ===\n\n", "header")
            
            # 1) Subtitle Count
            self.txt_qc._textbox.insert("end", "  • Subtitle Count: ")
            self.txt_qc._textbox.insert("end", f"{len(self.segments)} ", "bold")
            self.txt_qc._textbox.insert("end", "[🟢 OK]\n", "green")
            
            # 2) Average Reading Speed
            self.txt_qc._textbox.insert("end", "  • Average Reading Speed: ")
            avg_cps_str = f"{avg_cps:.1f} cps"
            if avg_cps == 0:
                self.txt_qc._textbox.insert("end", f"{avg_cps_str} (N/A) [🟢 OK]\n", "green")
            elif avg_cps > 17:
                self.txt_qc._textbox.insert("end", f"{avg_cps_str} (Too Fast!) [🔴 CRITICAL]\n", "red")
            elif avg_cps > 14:
                self.txt_qc._textbox.insert("end", f"{avg_cps_str} (Fast) [🟡 WARNING]\n", "yellow")
            else:
                self.txt_qc._textbox.insert("end", f"{avg_cps_str} (Comfortable) [🟢 OK]\n", "green")
                
            # 3) Max Reading Speed
            self.txt_qc._textbox.insert("end", "  • Max Reading Speed: ")
            max_cps_str = f"{max_cps:.1f} cps"
            if max_cps == 0:
                self.txt_qc._textbox.insert("end", f"{max_cps_str} (N/A) [🟢 OK]\n", "green")
            elif max_cps > 20:
                self.txt_qc._textbox.insert("end", f"{max_cps_str} (Extreme!) [🔴 CRITICAL]\n", "red")
            elif max_cps > 17:
                self.txt_qc._textbox.insert("end", f"{max_cps_str} (Very Fast) [🟡 WARNING]\n", "yellow")
            else:
                self.txt_qc._textbox.insert("end", f"{max_cps_str} (Comfortable) [🟢 OK]\n", "green")
                
            # 4) Overlap Count
            self.txt_qc._textbox.insert("end", "  • Overlap Count: ")
            if overlap_count > 0:
                self.txt_qc._textbox.insert("end", f"{overlap_count} overlapping segments [🔴 CRITICAL]\n", "red")
            else:
                self.txt_qc._textbox.insert("end", "0 overlaps [🟢 OK]\n", "green")
                
            # 5) Missing Translation Count
            self.txt_qc._textbox.insert("end", "  • Missing Translation Count: ")
            if missing_translation_count > 0:
                self.txt_qc._textbox.insert("end", f"{missing_translation_count} empty lines [🔴 CRITICAL]\n", "red")
            else:
                self.txt_qc._textbox.insert("end", "0 empty lines [🟢 OK]\n", "green")
                
            # 6) Long Line Count
            self.txt_qc._textbox.insert("end", "  • Long Line Count: ")
            if long_line_count > 0:
                if self.anim_wrap_var.get():
                    self.txt_qc._textbox.insert("end", f"{long_line_count} long lines (Auto-Wrap Enabled) [🟡 WARNING]\n", "yellow")
                else:
                    self.txt_qc._textbox.insert("end", f"{long_line_count} long lines (>42 chars, Wrap Disabled) [🔴 CRITICAL]\n", "red")
            else:
                self.txt_qc._textbox.insert("end", "0 long lines [🟢 OK]\n", "green")
                
            # 7) Karaoke Timing Count
            self.txt_qc._textbox.insert("end", "  • Karaoke Timing Count: ")
            if karaoke_timing_warning_count > 0:
                self.txt_qc._textbox.insert("end", f"{karaoke_timing_count} generated, {karaoke_timing_warning_count} too fast [🟡 WARNING]\n", "yellow")
            else:
                self.txt_qc._textbox.insert("end", f"{karaoke_timing_count} generated [🟢 OK]\n", "green")
                
            # List validation warnings explicitly
            if qc_warnings:
                self.txt_qc._textbox.insert("end", "\n\n⚠️ ISSUES DETECTED:\n", "yellow")
                for w in qc_warnings:
                    self.txt_qc._textbox.insert("end", f"  • {w}\n", "yellow")
            else:
                self.txt_qc._textbox.insert("end", "\n\n🎉 ALL SUBTITLE CHECKS PASSED [🟢 OK]\n", "green")
                
            self.txt_qc._textbox.insert("end", "\n======================================")
        except Exception:
            # Safe fallback if underlying textbox insert fails
            self.txt_qc.insert("end", "=== DUBBING SUBTITLE QUALITY CHECK ===\n\n")
            self.txt_qc.insert("end", f"  • Subtitle Count: {len(self.segments)} [OK]\n")
            self.txt_qc.insert("end", f"  • Average Reading Speed: {avg_cps:.1f} cps\n")
            self.txt_qc.insert("end", f"  • Max Reading Speed: {max_cps:.1f} cps\n")
            self.txt_qc.insert("end", f"  • Overlap Count: {overlap_count}\n")
            self.txt_qc.insert("end", f"  • Missing Translation Count: {missing_translation_count}\n")
            self.txt_qc.insert("end", f"  • Long Line Count: {long_line_count}\n")
            if qc_warnings:
                self.txt_qc.insert("end", "\nIssues Detected:\n")
                for w in qc_warnings:
                    self.txt_qc.insert("end", f"  - {w}\n")
            self.txt_qc.insert("end", "\n======================================")
            
        self.txt_qc.configure(state="disabled")

    def preview_burn_in(self):
        # Compare Preview Settings vs Export Settings (mismatch check) (ISSUE 7)
        mismatch_warnings = []
        if not self.parent.burn_subtitles_var.get():
            mismatch_warnings.append("- final export video will NOT burn in subtitles (main window 'Burn' is unchecked).")
        if self.anim_mode_menu.get() != "Static" and not self.parent.generate_ass_var.get():
            mismatch_warnings.append(f"- final export will NOT generate advanced subtitles (animation mode '{self.anim_mode_menu.get()}' is selected but main window 'ASS' is unchecked).")
        if self.bg_mode_menu.get() != "None" and not self.parent.generate_ass_var.get():
            mismatch_warnings.append(f"- final export will NOT burn background box styles (background mode '{self.bg_mode_menu.get()}' is selected but main window 'ASS' is unchecked).")
            
        if mismatch_warnings:
            warn_msg = "⚠️ PREVIEW MATCH WARNING:\n\nThere is a mismatch between your Subtitle Studio settings and main window settings:\n\n" + "\n".join(mismatch_warnings) + "\n\nDo you want to proceed anyway?"
            if not messagebox.askyesno("Settings Mismatch", warn_msg):
                return

        first_seg = None
        for s in self.segments:
            if s.get("text", "").strip():
                first_seg = s
                break
                
        if not first_seg:
            messagebox.showerror("Preview Error", "No dialogue lines available for burning subtitle.")
            return
            
        start_time = first_seg["start"]
        slice_start = max(0.0, start_time - 1.0)
        
        self.btn_preview_burn.configure(state="disabled", text="⏳ Rendering Preview...")
        self.update()
        
        # Guard: verify the source video file still exists before starting render
        if not self.video_path or not os.path.exists(self.video_path):
            friendly_path = self.video_path if self.video_path else "(none)"
            messagebox.showerror(
                "Video File Not Found",
                f"The original video file could not be found:\n\n{friendly_path}\n\n"
                "Please re-open Subtitle Studio after loading a new video."
            )
            return

        def render_thread():
            try:
                temp_dir = "temp"
                os.makedirs(temp_dir, exist_ok=True)
                
                slice_subs = "temp/preview_subs.ass"
                output_preview = f"temp/preview_burn_{int(time.time())}.mp4"
                
                shifted_segs = []
                for s in self.segments:
                    shifted_segs.append({
                        "start": max(0.0, s["start"] - slice_start),
                        "end": max(0.0, s["end"] - slice_start),
                        "text": s.get("text", "")
                    })
                
                from dubber_core import DubbingEngine
                dummy_engine = DubbingEngine(
                    api_key="dummy",
                    target_lang=self.parent.language_menu.get(),
                    tts_voice="dummy",
                    sub_font_family=self.font_menu.get(),
                    sub_font_size=int(self.size_menu.get()),
                    sub_text_color=self.color_menu.get(),
                    sub_outline_color=self.outline_color_menu.get(),
                    sub_outline_width=int(self.outline_width_menu.get()),
                    sub_shadow=int(self.shadow_menu.get()),
                    sub_bg_box=False,
                    sub_opacity=1.0,
                    sub_position=self.pos_menu.get(),
                    sub_alignment=self.align_menu.get(),
                    generate_ass=True,
                    sub_bg_mode=self.bg_mode_menu.get(),
                    sub_bg_blur_strength=int(self.bg_blur_slider.get()),
                    sub_bg_opacity=int(self.bg_opacity_slider.get()),
                    sub_bg_radius=int(self.bg_radius_slider.get()),
                    sub_bg_padding=int(self.bg_padding_slider.get()),
                    sub_bg_width=self.bg_width_menu.get(),
                    sub_anim_mode=self.anim_mode_menu.get(),
                    sub_anim_highlight_color=self.anim_hl_color_menu.get(),
                    sub_anim_word_scale=int(self.anim_scale_slider.get()),
                    sub_anim_speed=float(self.anim_speed_slider.get()),
                    sub_anim_fade_duration=int(self.anim_fade_slider.get()),
                    sub_anim_max_words=int(self.anim_max_words_slider.get()),
                    sub_anim_wrap=self.anim_wrap_var.get()
                )
                
                dummy_engine.write_ass(shifted_segs, slice_subs)
                
                vw, vh = dummy_engine.get_video_resolution(self.video_path)
                blur_filter = dummy_engine.get_blur_overlay_filter(shifted_segs, vw, vh)
                
                escaped_path = slice_subs.replace("\\", "/").replace(":", "\\:")
                sub_filter = f"subtitles=filename='{escaped_path}'"
                
                ffmpeg_path = DEFAULT_FFMPEG if os.path.exists(DEFAULT_FFMPEG) else "ffmpeg"
                
                cmd = [
                    ffmpeg_path, "-y",
                    "-ss", f"{slice_start:.3f}",
                    "-t", "10.0",
                    "-i", self.video_path
                ]
                
                if blur_filter:
                    cmd.extend(["-filter_complex", f"{blur_filter};[out_blur]{sub_filter}[out_v]", "-map", "[out_v]", "-map", "0:a?"])
                else:
                    cmd.extend(["-vf", sub_filter])
                    
                cmd.extend([
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-c:a", "aac",
                    output_preview
                ])
                
                result = process_manager.run_ffmpeg(cmd, log_callback=self.write_log)
                if result.returncode != 0:
                    # Extract only the actionable error lines (skip FFmpeg version banner)
                    stderr_lines = result.stdout.strip().splitlines()
                    error_lines = [l for l in stderr_lines if l.startswith("[") or "Error" in l or "error" in l or "No such" in l or "Invalid" in l]
                    short_err = "\n".join(error_lines[-6:]) if error_lines else result.stdout[-400:]
                    raise RuntimeError(short_err)
                    
                self.after(0, lambda: BuiltInVideoPlayer(self, output_preview))
                
            except Exception as e:
                err_msg = str(e)
                self.after(0, lambda: messagebox.showerror("Render Error", f"Failed to generate subtitle preview video:\n\n{err_msg}"))
            finally:
                self.after(0, lambda: self.btn_preview_burn.configure(state="normal", text="\u26a1 Preview Burn-In Video"))
                
        threading.Thread(target=render_thread, daemon=True).start()

        
    def save_and_close(self):
        self.parent.save_config()
        self.destroy()
        
    def destroy(self):
        self.anim_active = False
        if hasattr(self, "_style_change_timer") and self._style_change_timer is not None:
            try:
                self.after_cancel(self._style_change_timer)
            except Exception:
                pass
            self._style_change_timer = None
        self.parent.save_config()
        if hasattr(self.parent, "subtitle_preview_window") and self.parent.subtitle_preview_window == self:
            self.parent.subtitle_preview_window = None
        super().destroy()

import av
from PIL import Image, ImageTk

class BuiltInVideoPlayer(ctk.CTkToplevel):
    def __init__(self, parent, video_path):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path
        self.title("Built-In Video Player - Subtitle Preview")
        self.geometry("720x520")
        self.configure(fg_color=DARK_BG)
        
        self.playing = True
        self.current_frame = 0
        self.frames = []
        self.fps = 30
        self.loop_delay = 33
        
        lbl_info = ctk.CTkLabel(self, text="▶ Subtitle Burn-in Sample Video (10 Seconds)", font=ctk.CTkFont(size=12, weight="bold"), text_color=GOLD)
        lbl_info.pack(pady=5)
        
        self.canvas = ctk.CTkCanvas(self, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=20, pady=5)
        
        ctrl_frame = ctk.CTkFrame(self, fg_color="transparent")
        ctrl_frame.pack(fill="x", padx=20, pady=(5, 15))
        
        self.btn_play = ctk.CTkButton(ctrl_frame, text="⏸ Pause", width=80, height=28, command=self.toggle_play)
        self.btn_play.pack(side="left", padx=5)
        
        self.btn_restart = ctk.CTkButton(ctrl_frame, text="🔄 Replay", width=80, height=28, command=self.restart)
        self.btn_restart.pack(side="left", padx=5)
        
        self.lbl_time = ctk.CTkLabel(ctrl_frame, text="0.00s / 10.00s", font=ctk.CTkFont(size=11), text_color="white")
        self.lbl_time.pack(side="right", padx=10)
        
        self.slider = ctk.CTkSlider(ctrl_frame, from_=0, to=100, number_of_steps=100, command=self.scrub)
        self.slider.pack(side="right", fill="x", expand=True, padx=10)
        self.slider.set(0)
        
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        
        self.decode_thread = threading.Thread(target=self.load_frames, daemon=True)
        self.decode_thread.start()
        
    def load_frames(self):
        try:
            container = av.open(self.video_path)
            stream = container.streams.video[0]
            self.fps = float(stream.average_rate)
            self.loop_delay = int(1000 / self.fps) if self.fps > 0 else 33
            
            decoded_frames = []
            for frame in container.decode(video=0):
                img = frame.to_image()
                decoded_frames.append(img)
                
            self.frames = decoded_frames
            self.after(0, self.play_loop)
        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda: messagebox.showerror("Playback Error", f"Could not load preview video: {err_msg}"))
            
    def play_loop(self):
        if not self.winfo_exists():
            return
            
        if self.playing and self.frames:
            self.current_frame = (self.current_frame + 1) % len(self.frames)
            self.update_canvas()
            
        self.after(self.loop_delay, self.play_loop)
        
    def update_canvas(self):
        if not self.frames:
            return
            
        img = self.frames[self.current_frame]
        
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 10: canvas_w = 680
        if canvas_h < 10: canvas_h = 380
        
        img_w, img_h = img.size
        ratio = min(canvas_w / img_w, canvas_h / img_h)
        new_w = int(img_w * ratio)
        new_h = int(img_h * ratio)
        
        resized_img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized_img)
        
        self.canvas.delete("all")
        self.canvas.create_image(canvas_w / 2, canvas_h / 2, image=self.photo, anchor="center")
        
        total = len(self.frames)
        progress = (self.current_frame / total) if total > 0 else 0.0
        self.slider.set(progress * 100)
        
        current_time = (self.current_frame / self.fps) if self.fps > 0 else 0
        self.lbl_time.configure(text=f"{current_time:.2f}s / 10.00s")
        
    def toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            self.btn_play.configure(text="⏸ Pause")
        else:
            self.btn_play.configure(text="▶ Play")
            
    def restart(self):
        self.current_frame = 0
        self.playing = True
        self.btn_play.configure(text="⏸ Pause")
        self.update_canvas()
        
    def scrub(self, value):
        if not self.frames:
            return
        progress = float(value) / 100.0
        total = len(self.frames)
        self.current_frame = min(total - 1, int(progress * total))
        self.update_canvas()
        
    def on_close(self):
        self.playing = False
        try:
            if os.path.exists(self.video_path):
                os.remove(self.video_path)
        except Exception:
            pass
        self.destroy()

# =====================================================================
# PROFESSIONAL TEXT OVERLAYS SYSTEM HELPER FUNCTIONS & CLASSES
# =====================================================================

def draw_overlays_on_pil(bg_pil, t, cw, ch, scale_factor, config, segments=None, is_anim_preview=False, anim_elapsed=0.0, anim_dur=0.0, active_overlay_id=None):
    from PIL import Image, ImageDraw, ImageFont
    
    # Parse color mapping
    def get_color_rgb(c):
        c_map = {
            "white": (255, 255, 255), "yellow": (255, 255, 0), "green": (0, 255, 0),
            "cyan": (0, 255, 255), "red": (255, 0, 0), "magenta": (255, 0, 255),
            "black": (0, 0, 0), "gray": (128, 128, 128), "dark gray": (40, 40, 40),
            "blue": (0, 0, 255)
        }
        c_str = c.strip()
        if c_str.startswith("#"):
            try:
                hex_val = c_str.replace("#", "")
                return tuple(int(hex_val[i:i+2], 16) for i in (0, 2, 4))
            except Exception:
                return (255, 255, 255)
        return c_map.get(c_str.lower(), (255, 255, 255))

    def load_font(font_name, size):
        import os
        fname_map = {
            "arial": "arialbd.ttf", "segoe ui": "segoeuib.ttf",
            "georgia": "georgiab.ttf", "times new roman": "timesbd.ttf",
            "courier new": "courbd.ttf", "impact": "impact.ttf",
            "verdana": "verdanab.ttf"
        }
        fname = fname_map.get(font_name.lower(), "arialbd.ttf")
        paths = [
            os.path.join("C:\\Windows\\Fonts", fname),
            os.path.join("C:\\Windows\\Fonts", fname.lower()),
            fname
        ]
        for path in paths:
            try:
                if os.path.exists(path) or path == fname:
                    return ImageFont.truetype(path, size)
            except Exception:
                pass
        try:
            return ImageFont.load_default()
        except Exception:
            return None

    # Overlay layer drawing
    overlay_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay_img)
    
    # 1. Dynamic speaker name overlay (Character Mode)
    char_mode = config.get("character_overlay_mode", False)
    char_dur = config.get("character_overlay_duration", 3.0)
    if char_mode and segments:
        active_speaker = None
        for seg in segments:
            s_start = seg.get("start", 0.0)
            s_end = seg.get("end", 0.0)
            if s_start <= t <= min(s_end, s_start + char_dur):
                active_speaker = seg.get("speaker", "").strip()
                if active_speaker and active_speaker.lower() not in ["unknown", "default speaker"]:
                    break
        if active_speaker:
            font = load_font("Georgia", max(8, int(18 * scale_factor)))
            if font:
                text = f"🎙️ {active_speaker}"
                bbox = font.getbbox(text) if hasattr(font, "getbbox") else (0, 0, len(text)*8, 12)
                w_w = bbox[2] - bbox[0]
                w_h = bbox[3] - bbox[1]
                m_x = int(cw * 0.05)
                m_y = int(ch * 0.05)
                tx = m_x
                ty = ch - m_y - w_h - int(24 * scale_factor)
                
                # Shadow
                overlay_draw.text((tx+2, ty+2), text, font=font, fill=(0, 0, 0, 160))
                # Text
                overlay_draw.text((tx, ty), text, font=font, fill=(34, 211, 238, 255))
                
    # 2. Manual Overlays
    overlays_list = config.get("overlays", [])
    for o in overlays_list:
        o_start = o.get("start", 0.0)
        o_end = o.get("end", 0.0)
        if o_start <= t <= o_end:
            text = o.get("text", "").strip()
            if not text:
                continue
                
            opacity = o.get("opacity", 100) / 100.0
            scale = 1.0
            offset_x = 0
            offset_y = 0
            
            # Animation state calculations
            anim = o.get("animation", "None")
            if is_anim_preview and o.get("id") == active_overlay_id and anim != "None":
                elapsed = anim_elapsed
                dur = anim_dur
                if anim == "Fade":
                    if elapsed < 0.5:
                        opacity *= (elapsed / 0.5)
                    elif elapsed > dur - 0.5:
                        opacity *= ((dur - elapsed) / 0.5)
                elif anim == "Slide":
                    if elapsed < 0.5:
                        pct = elapsed / 0.5
                        offset_x = int(-50 * scale_factor * (1.0 - pct))
                elif anim == "Zoom":
                    if elapsed < 0.5:
                        scale = elapsed / 0.5
                elif anim == "Typewriter":
                    if elapsed < 1.0:
                        pct = elapsed / 1.0
                        chars = int(len(text) * pct)
                        text = text[:chars]
                        
            # Coordinates
            m_x = int(cw * 0.05)
            m_y = int(ch * 0.05)
            pos = o.get("position", "Top Left")
            
            if pos == "Top Left":
                x, y = m_x, m_y
            elif pos == "Top Right":
                x, y = cw - m_x, m_y
            elif pos == "Bottom Left":
                x, y = m_x, ch - m_y
            elif pos == "Bottom Right":
                x, y = cw - m_x, ch - m_y
            elif pos == "Bottom Center":
                x, y = cw / 2, ch - m_y
            else: # Center
                x, y = cw / 2, ch / 2
                
            f_size = max(6, int(o.get("size", 24) * scale_factor * scale))
            font = load_font(o.get("font", "Arial"), f_size)
            if not font:
                continue
                
            # Text size measurement
            lines = text.split('\n')
            max_w = 0
            total_h = 0
            line_heights = []
            for line in lines:
                bbox = font.getbbox(line) if hasattr(font, "getbbox") else (0, 0, len(line)*f_size*0.6, f_size)
                w_w = bbox[2] - bbox[0]
                w_h = bbox[3] - bbox[1]
                max_w = max(max_w, w_w)
                line_heights.append(w_h)
                total_h += w_h
            
            spacing = int(f_size * 0.2)
            total_h += spacing * (len(lines) - 1)
            
            if pos == "Top Left":
                bx, by = x, y
            elif pos == "Top Right":
                bx, by = x - max_w, y
            elif pos == "Bottom Left":
                bx, by = x, y - total_h
            elif pos == "Bottom Right":
                bx, by = x - max_w, y - total_h
            elif pos == "Bottom Center":
                bx, by = x - max_w / 2, y - total_h
            else: # Center
                bx, by = x - max_w / 2, y - total_h / 2
                
            bx += offset_x
            by += offset_y
            
            text_color = get_color_rgb(o.get("color", "White"))
            bg_color_name = o.get("bg_color", "Black")
            bg_color_rgb = get_color_rgb(bg_color_name)
            
            alpha_int = int(opacity * 255)
            text_rgba = text_color + (alpha_int,)
            bg_rgba = bg_color_rgb + (int(opacity * 160),)
            shadow_rgba = (0, 0, 0, int(opacity * 180))
            
            bg_mode = o.get("bg_mode", "None")
            if bg_mode == "Solid Box":
                overlay_draw.rounded_rectangle([bx - 8, by - 6, bx + max_w + 8, by + total_h + 6], radius=4, fill=bg_rgba)
                
            curr_y = by
            for i, line in enumerate(lines):
                bbox_line = font.getbbox(line) if hasattr(font, "getbbox") else (0, 0, len(line)*f_size*0.6, f_size)
                w_line = bbox_line[2] - bbox_line[0]
                
                if pos in ["Top Right", "Bottom Right"]:
                    lx = bx + (max_w - w_line)
                elif pos in ["Center", "Bottom Center"]:
                    lx = bx + (max_w - w_line) / 2
                else:
                    lx = bx
                    
                if bg_mode == "Shadow":
                    overlay_draw.text((lx + 2, curr_y + 2), line, font=font, fill=shadow_rgba)
                overlay_draw.text((lx, curr_y), line, font=font, fill=text_rgba)
                curr_y += line_heights[i] + spacing
                
    bg_pil.paste(Image.alpha_composite(bg_pil.convert("RGBA"), overlay_img), (0, 0))

def draw_subtitles_on_preview(bg_pil, t, cw, ch, scale_factor, segments, config):
    from PIL import ImageDraw, ImageFont, ImageFilter, Image
    if not segments:
        return
        
    active_seg = None
    for seg in segments:
        if seg.get("start", 0.0) <= t <= seg.get("end", 0.0):
            active_seg = seg
            break
            
    if not active_seg:
        return
        
    preview_text = active_seg.get("text", "").strip()
    if not preview_text:
        return
        
    align = config.get("sub_alignment", "Center").lower()
    pos = config.get("sub_position", "Bottom").lower()
    font_family = config.get("sub_font_family", "Arial")
    font_size = int(config.get("sub_font_size", 20))
    fs_preview = max(8, int(font_size * scale_factor))
    padding = int(config.get("sub_bg_padding", 10))
    padding_preview = max(2, int(padding * scale_factor))
    
    def load_font(font_name, size):
        import os
        import font_manager
        if font_manager.has_khmer_text(preview_text):
            khmer_font = font_manager.get_khmer_font(font_name)
            path = font_manager.get_khmer_font_path(khmer_font)
            if path:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass

        fname_map = {
            "arial": "arialbd.ttf", "segoe ui": "segoeuib.ttf",
            "georgia": "georgiab.ttf", "times new roman": "timesbd.ttf",
            "courier new": "courbd.ttf", "impact": "impact.ttf",
            "verdana": "verdanab.ttf"
        }
        fname = fname_map.get(font_name.lower(), "arialbd.ttf")
        paths = [
            os.path.join("C:\\Windows\\Fonts", fname),
            os.path.join("C:\\Windows\\Fonts", fname.lower()),
            fname
        ]
        for path in paths:
            try:
                if os.path.exists(path) or path == fname:
                    return ImageFont.truetype(path, size)
            except Exception:
                pass
        return ImageFont.load_default()

    def get_text_width(draw, text_val, font):
        if hasattr(draw, "textlength"):
            return draw.textlength(text_val, font=font)
        else:
            bbox = font.getbbox(text_val) if hasattr(font, "getbbox") else (0, 0, len(text_val)*6, 10)
            return bbox[2] - bbox[0]

    draw_pil = ImageDraw.Draw(bg_pil)
    margin_x = int(cw * 0.05)
    max_safe_width = cw - 2 * margin_x
    
    current_fs = fs_preview
    font_pil = load_font(font_family, current_fs)
    
    if config.get("sub_anim_wrap", True):
        def wrap_text_to_width(text, max_w, fnt):
            if " " not in text:
                chars = list(text)
                lines = []
                curr_line = ""
                for c in chars:
                    if get_text_width(draw_pil, curr_line + c, fnt) <= max_w:
                        curr_line += c
                    else:
                        if curr_line: lines.append(curr_line)
                        curr_line = c
                if curr_line: lines.append(curr_line)
                return lines
            else:
                words = text.split()
                lines = []
                curr_line = []
                for w in words:
                    test_line = " ".join(curr_line + [w])
                    if get_text_width(draw_pil, test_line, fnt) <= max_w:
                        curr_line.append(w)
                    else:
                        if curr_line: lines.append(" ".join(curr_line))
                        curr_line = [w]
                if curr_line: lines.append(" ".join(curr_line))
                return lines

        preview_lines = wrap_text_to_width(preview_text, max_safe_width, font_pil)
        
        while len(preview_lines) > 3 and current_fs > 12:
            current_fs -= 2
            font_pil = load_font(font_family, current_fs)
            preview_lines = wrap_text_to_width(preview_text, max_safe_width, font_pil)
            
    else:
        preview_lines = preview_text.splitlines()
        if not preview_lines:
            preview_lines = [preview_text]
            
    fs_preview = current_fs
    num_lines = len(preview_lines)

    max_line_width_px = 0
    if preview_lines:
        for l in preview_lines:
            w_px = get_text_width(draw_pil, l, font_pil)
            if w_px > max_line_width_px:
                max_line_width_px = w_px
                
    box_w = int(max_line_width_px) + 2 * padding_preview
    box_h = int(num_lines * fs_preview * 1.3) + 2 * padding_preview
    
    margin_x = int(cw * 0.05)
    margin_y = int(ch * 0.05)
    
    if config.get("sub_bg_width", "Auto") == "Full Width" or config.get("sub_bg_mode", "None") == "Full Width Blur Bar":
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
        
    x1 = max(10, int(cx - box_w / 2))
    x2 = min(cw - 10, int(cx + box_w / 2))
    y1 = max(10, int(cy - box_h / 2))
    y2 = min(ch - 10, int(cy + box_h / 2))
    
    bg_mode = config.get("sub_bg_mode", "None")
    opacity = int(config.get("sub_bg_opacity", 50)) / 100.0
    radius = int(config.get("sub_bg_radius", 10))
    radius_preview = max(0, int(radius * scale_factor))
    blur_strength = int(config.get("sub_bg_blur_strength", 15))
    blur_strength_preview = max(0, int(blur_strength * scale_factor))
    
    if bg_mode in ["Blur Box", "Full Width Blur Bar"] and blur_strength_preview > 0:
        try:
            box_region = bg_pil.crop((x1, y1, x2, y2))
            box_region = box_region.filter(ImageFilter.GaussianBlur(radius=blur_strength_preview))
            tint_layer = Image.new("RGBA", box_region.size, (0, 0, 0, int(opacity * 255)))
            box_composite = Image.alpha_composite(box_region.convert("RGBA"), tint_layer)
            mask = Image.new("L", box_region.size, 0)
            mask_draw = ImageDraw.Draw(mask)
            mask_draw.rounded_rectangle([0, 0, box_region.size[0], box_region.size[1]], radius=radius_preview, fill=255)
            bg_pil.paste(box_composite, (x1, y1), mask)
        except Exception:
            pass
    elif bg_mode in ["Solid Box", "Transparent Box"] or (bg_mode in ["Blur Box", "Full Width Blur Bar"] and blur_strength_preview <= 0):
        overlay = Image.new("RGBA", (cw, ch))
        overlay_draw = ImageDraw.Draw(overlay)
        box_alpha = 255 if bg_mode == "Solid Box" else int(opacity * 255)
        overlay_draw.rounded_rectangle([x1, y1, x2, y2], radius=radius_preview, fill=(0, 0, 0, box_alpha), outline=(68, 68, 68, 255))
        bg_pil.paste(Image.alpha_composite(bg_pil.convert("RGBA"), overlay), (0, 0))
        
    text_color_val = config.get("sub_text_color", "White")
    c_fill = text_color_val.lower() if not text_color_val.startswith("#") else text_color_val
    
    try:
        out_w = int(config.get("sub_outline_width", 2))
    except Exception:
        out_w = 0
    out_w_preview = max(0, int(out_w * scale_factor))
    out_c = config.get("sub_outline_color", "Black").lower()
    
    try:
        sh_d = int(config.get("sub_shadow", 1))
    except Exception:
        sh_d = 0
    sh_d_preview = max(0, int(sh_d * scale_factor))
    
    draw_pil_subs = ImageDraw.Draw(bg_pil)
    
    def draw_pil_text_with_effects(draw, x, y, text_val, font, fill_color, stroke_width, stroke_fill, shadow_depth, anchor):
        try:
            if shadow_depth > 0:
                draw.text((x + shadow_depth, y + shadow_depth), text_val, font=font, fill=stroke_fill, 
                          stroke_width=stroke_width, stroke_fill=stroke_fill, anchor=anchor)
            draw.text((x, y), text_val, font=font, fill=fill_color, 
                      stroke_width=stroke_width, stroke_fill=stroke_fill, anchor=anchor)
        except Exception:
            bbox = font.getbbox(text_val) if hasattr(font, "getbbox") else (0, 0, len(text_val)*6, 10)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            if anchor[0] == 'm': x = x - w / 2
            elif anchor[0] == 'r': x = x - w
            if anchor[1] == 'm': y = y - h / 2
            elif anchor[1] == 'b': y = y - h
            if shadow_depth > 0:
                draw.text((x + shadow_depth, y + shadow_depth), text_val, font=font, fill=stroke_fill)
            draw.text((x, y), text_val, font=font, fill=fill_color)

    for line_idx, line_text in enumerate(preview_lines):
        line_y = cy - (num_lines - 1) * fs_preview * 0.65 + line_idx * fs_preview * 1.3
        tx = cx
        if align == "left":
            tx = x1 + padding_preview
            anchor_type = "lm"
        elif align == "right":
            tx = x2 - padding_preview
            anchor_type = "rm"
        else:
            tx = cx
            anchor_type = "mm"
        
        draw_pil_text_with_effects(
            draw_pil_subs, tx, line_y, line_text, font_pil, c_fill,
            out_w_preview, out_c, sh_d_preview, anchor_type
        )

class OverlayEditorWindow(ctk.CTkToplevel):
    def __init__(self, parent, video_path):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path
        self.title("🎬 PROFESSIONAL VIDEO OVERLAY STUDIO")
        self.geometry("1100x700")
        self.configure(fg_color="#0b0f19")
        
        self.transient(parent)
        self.grab_set()
        
        self.studio_bg = "#0b0f19"
        self.studio_card = "#111827"
        self.studio_border = "#1f2937"
        self.studio_text = "#f8fafc"
        self.studio_muted = "#9ca3af"
        self.studio_accent = "#6366f1"
        self.studio_accent_hover = "#818cf8"
        self.studio_green = "#059669"
        self.studio_green_hover = "#10b981"
        self.studio_amber = "#d97706"
        self.studio_amber_hover = "#f59e0b"
        self.studio_red = "#ef4444"
        
        if "overlays" not in self.parent.config:
            self.parent.config["overlays"] = []
        self.overlays = self.parent.config["overlays"]
        
        self.video_duration = 10.0
        try:
            self.video_duration = float(self.parent.get_video_duration(video_path))
            if self.video_duration <= 0:
                self.video_duration = 10.0
        except Exception:
            pass
            
        self.segments = self.parent.translated_cache.get(video_path, [])
        
        self.selected_idx = 0 if self.overlays else -1
        self.scrub_time = 0.0
        self.is_playing_anim = False
        self.anim_t = 0.0
        self.anim_timer_id = None
        
        self.cached_frame = None
        self.cached_frame_time = -999.0
        
        self.extract_frame(0.0)
        self.create_widgets()
        self.update_list()
        self.load_active_to_form()
        self.validate_safe_area()

    def extract_frame(self, t):
        if abs(t - self.cached_frame_time) < 0.1 and self.cached_frame is not None:
            return self.cached_frame
            
        self.cached_frame = None
        try:
            import av
            container = av.open(self.video_path)
            stream = container.streams.video[0]
            container.seek(int(t * 1000000), stream=stream)
            for frame in container.decode(video=0):
                self.cached_frame = frame.to_image()
                self.cached_frame_time = t
                break
            container.close()
        except Exception as e:
            print(f"[OVERLAY PREVIEW] Frame seek failed: {e}")
            
        if self.cached_frame is None:
            from PIL import Image
            self.cached_frame = Image.new("RGBA", (1280, 720), (15, 23, 42, 255))
            self.cached_frame_time = t
        return self.cached_frame

    def create_widgets(self):
        top_bar = ctk.CTkFrame(self, fg_color=self.studio_card, border_color=self.studio_border, border_width=1, height=60)
        top_bar.pack(fill="x", padx=15, pady=(15, 10))
        top_bar.pack_propagate(False)
        
        lbl_title = ctk.CTkLabel(top_bar, text="🎥 OVERLAYS CONFIG", font=ctk.CTkFont(size=13, weight="bold"), text_color=self.studio_accent)
        lbl_title.pack(side="left", padx=15)
        
        self.char_overlay_var = ctk.BooleanVar(value=self.parent.config.get("character_overlay_mode", False))
        cb_char = ctk.CTkCheckBox(
            top_bar, text="Character Overlay Mode",
            variable=self.char_overlay_var,
            text_color=self.studio_text,
            fg_color=self.studio_accent,
            hover_color=self.studio_accent_hover,
            border_color=self.studio_border,
            font=ctk.CTkFont(size=11),
            command=self.toggle_character_mode
        )
        cb_char.pack(side="left", padx=15)
        
        ctk.CTkLabel(top_bar, text="Duration:", font=ctk.CTkFont(size=10), text_color=self.studio_muted).pack(side="left", padx=(5, 2))
        self.lbl_char_dur = ctk.CTkLabel(top_bar, text=f"{self.parent.config.get('character_overlay_duration', 3.0):.1f}s", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.studio_accent)
        self.lbl_char_dur.pack(side="left", padx=(0, 5))
        
        self.char_dur_slider = ctk.CTkSlider(
            top_bar, from_=1.0, to=5.0,
            number_of_steps=40,
            width=100,
            progress_color=self.studio_accent,
            button_color=self.studio_accent,
            button_hover_color=self.studio_accent_hover,
            command=self.on_char_dur_slider
        )
        self.char_dur_slider.set(self.parent.config.get('character_overlay_duration', 3.0))
        self.char_dur_slider.pack(side="left", padx=5)
        
        ctk.CTkLabel(top_bar, text="Template:", font=ctk.CTkFont(size=11), text_color=self.studio_text).pack(side="left", padx=(25, 5))
        self.template_menu = ctk.CTkOptionMenu(
            top_bar,
            values=["YouTube", "Documentary", "News", "Storytelling"],
            width=120, height=24,
            font=ctk.CTkFont(size=11),
            fg_color=self.studio_border,
            button_color=self.studio_border,
            button_hover_color=self.studio_muted,
            dropdown_fg_color=self.studio_card,
            dropdown_hover_color=self.studio_accent,
            dropdown_text_color=self.studio_text,
            text_color=self.studio_text
        )
        self.template_menu.set(self.parent.config.get("overlay_template", "YouTube"))
        self.template_menu.pack(side="left", padx=5)
        
        btn_apply_template = ctk.CTkButton(
            top_bar, text="🪄 Apply Template",
            width=120, height=24,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=self.studio_amber,
            hover_color=self.studio_amber_hover,
            text_color=self.studio_text,
            command=self.apply_template_action
        )
        btn_apply_template.pack(side="left", padx=10)
        
        work_panel = ctk.CTkFrame(self, fg_color="transparent")
        work_panel.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        
        self.left_panel = ctk.CTkFrame(work_panel, fg_color=self.studio_card, border_color=self.studio_border, border_width=1, width=240)
        self.left_panel.pack(side="left", fill="y", padx=(0, 10))
        self.left_panel.pack_propagate(False)
        
        lbl_list_hdr = ctk.CTkLabel(self.left_panel, text="📝 OVERLAYS TIMELINE", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.studio_accent)
        lbl_list_hdr.pack(pady=10)
        
        self.list_frame = ctk.CTkScrollableFrame(self.left_panel, fg_color="transparent")
        self.list_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        btn_box = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        btn_box.pack(fill="x", pady=10, padx=10)
        
        btn_add = ctk.CTkButton(
            btn_box, text="➕ Add Custom",
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=self.studio_green,
            hover_color=self.studio_green_hover,
            text_color=self.studio_text,
            height=26,
            command=self.add_overlay
        )
        btn_add.pack(fill="x", pady=2)
        
        btn_del = ctk.CTkButton(
            btn_box, text="❌ Delete Selected",
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=self.studio_red,
            hover_color="#dc2626",
            text_color=self.studio_text,
            height=26,
            command=self.delete_overlay
        )
        btn_del.pack(fill="x", pady=2)
        
        btn_clear = ctk.CTkButton(
            btn_box, text="🗑 Clear All",
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=self.studio_border,
            hover_color=self.studio_muted,
            text_color=self.studio_text,
            height=26,
            command=self.clear_all
        )
        btn_clear.pack(fill="x", pady=2)
        
        self.center_panel = ctk.CTkFrame(work_panel, fg_color=self.studio_card, border_color=self.studio_border, border_width=1, width=320)
        self.center_panel.pack(side="left", fill="y", padx=(0, 10))
        self.center_panel.pack_propagate(False)
        
        lbl_form_hdr = ctk.CTkLabel(self.center_panel, text="⚙ PROPERTIES EDITOR", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.studio_accent)
        lbl_form_hdr.pack(pady=10)
        
        form_scroll = ctk.CTkScrollableFrame(self.center_panel, fg_color="transparent")
        form_scroll.pack(fill="both", expand=True, padx=5, pady=5)
        
        def add_form_row(label, widget_cls, **kwargs):
            row = ctk.CTkFrame(form_scroll, fg_color="transparent")
            row.pack(fill="x", padx=5, pady=4)
            ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=10), text_color=self.studio_text, width=80, anchor="w").pack(side="left")
            w = widget_cls(row, **kwargs)
            w.pack(side="left", fill="x", expand=True)
            return w
            
        self.entry_text = add_form_row("Text Content:", ctk.CTkEntry, placeholder_text="Overlay Text", height=24)
        self.entry_text.bind("<KeyRelease>", self.on_field_changed)
        
        self.preset_menu = add_form_row("Preset Type:", ctk.CTkOptionMenu,
                                         values=["Channel Name", "Episode Title", "Character Name", "Location Tag", "Watermark", "Custom Text"],
                                         command=self.on_preset_menu_changed)
        
        self.opt_pos = add_form_row("Position:", ctk.CTkOptionMenu,
                                    values=["Top Left", "Top Right", "Bottom Left", "Bottom Right", "Center", "Bottom Center"],
                                    command=self.on_field_changed)
                                    
        self.opt_anim = add_form_row("Animation:", ctk.CTkOptionMenu,
                                     values=["None", "Fade", "Slide", "Zoom", "Typewriter"],
                                     command=self.on_field_changed)
                                     
        row_time = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_time.pack(fill="x", padx=5, pady=4)
        ctk.CTkLabel(row_time, text="Timing (s):", font=ctk.CTkFont(size=10), text_color=self.studio_text, width=80, anchor="w").pack(side="left")
        
        self.entry_start = ctk.CTkEntry(row_time, placeholder_text="Start", height=24, width=50)
        self.entry_start.pack(side="left", padx=2)
        self.entry_start.bind("<KeyRelease>", self.on_field_changed)
        
        ctk.CTkLabel(row_time, text="to", font=ctk.CTkFont(size=10), text_color=self.studio_text).pack(side="left", padx=2)
        
        self.entry_end = ctk.CTkEntry(row_time, placeholder_text="End", height=24, width=50)
        self.entry_end.pack(side="left", padx=2)
        self.entry_end.bind("<KeyRelease>", self.on_field_changed)
        
        self.opt_font = add_form_row("Font Family:", ctk.CTkOptionMenu,
                                     values=["Arial", "Segoe UI", "Georgia", "Times New Roman", "Courier New", "Impact", "Verdana"],
                                     command=self.on_field_changed)
                                     
        self.opt_size = add_form_row("Font Size:", ctk.CTkOptionMenu,
                                     values=["12", "14", "16", "18", "20", "24", "28", "32", "36", "40", "48", "64"],
                                     command=self.on_field_changed)
                                     
        colors = ["White", "Yellow", "Green", "Cyan", "Red", "Magenta", "Black", "Gray", "#FFD700", "#FF5733", "#33FF57", "#3357FF"]
        self.opt_color = add_form_row("Text Color:", ctk.CTkOptionMenu, values=colors, command=self.on_field_changed)
        self.opt_bg = add_form_row("Bg Mode:", ctk.CTkOptionMenu, values=["None", "Solid Box", "Shadow"], command=self.on_field_changed)
        self.opt_bg_color = add_form_row("Bg Color:", ctk.CTkOptionMenu, values=["Black", "Dark Gray", "Red", "Blue", "Gray"], command=self.on_field_changed)
        
        row_op = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_op.pack(fill="x", padx=5, pady=4)
        ctk.CTkLabel(row_op, text="Opacity:", font=ctk.CTkFont(size=10), text_color=self.studio_text, width=80, anchor="w").pack(side="left")
        self.lbl_op_val = ctk.CTkLabel(row_op, text="100%", font=ctk.CTkFont(size=10), text_color=self.studio_accent)
        self.lbl_op_val.pack(side="right", padx=5)
        self.slider_opacity = ctk.CTkSlider(
            row_op, from_=0, to=100, number_of_steps=20, height=14,
            progress_color=self.studio_accent, button_color=self.studio_accent, button_hover_color=self.studio_accent_hover,
            command=self.on_opacity_changed
        )
        self.slider_opacity.pack(side="left", fill="x", expand=True)
        
        btn_close = ctk.CTkButton(
            self.center_panel, text="💾 Save & Close Editor",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=self.studio_green,
            hover_color=self.studio_green_hover,
            text_color=self.studio_text,
            height=30,
            command=self.save_and_close
        )
        btn_close.pack(fill="x", padx=15, pady=15)
        
        self.right_panel = ctk.CTkFrame(work_panel, fg_color=self.studio_card, border_color=self.studio_border, border_width=1)
        self.right_panel.pack(side="right", fill="both", expand=True)
        self.right_panel.pack_propagate(False)
        
        lbl_prev_hdr = ctk.CTkLabel(self.right_panel, text="📺 LIVE TIMELINE PREVIEW", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.studio_accent)
        lbl_prev_hdr.pack(pady=10)
        
        self.preview_canvas = ctk.CTkCanvas(self.right_panel, bg=self.studio_bg, highlightthickness=1, highlightbackground=self.studio_border)
        self.preview_canvas.pack(fill="both", expand=True, padx=15, pady=(0, 5))
        
        row_scrub = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        row_scrub.pack(fill="x", padx=15, pady=2)
        
        self.btn_play_anim = ctk.CTkButton(
            row_scrub, text="▶ Play Anim",
            width=80, height=22,
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=self.studio_accent,
            hover_color=self.studio_accent_hover,
            command=self.toggle_anim_play
        )
        self.btn_play_anim.pack(side="left", padx=(0, 5))
        
        self.lbl_scrub_time = ctk.CTkLabel(row_scrub, text="Playhead: 0.00s", font=ctk.CTkFont(size=10), text_color=self.studio_text)
        self.lbl_scrub_time.pack(side="left", padx=5)
        
        self.scrub_slider = ctk.CTkSlider(
            row_scrub, from_=0.0, to=self.video_duration,
            number_of_steps=100, height=14,
            progress_color=self.studio_accent, button_color=self.studio_accent, button_hover_color=self.studio_accent_hover,
            command=self.on_scrub_slider
        )
        self.scrub_slider.pack(side="left", fill="x", expand=True, padx=5)
        self.scrub_slider.set(0.0)
        
        validation_frame = ctk.CTkFrame(self.right_panel, fg_color=self.studio_bg, height=110, border_color=self.studio_border, border_width=1)
        validation_frame.pack(fill="x", padx=15, pady=(5, 15))
        validation_frame.pack_propagate(False)
        
        ctk.CTkLabel(validation_frame, text="🔍 SAFE AREA VALIDATION DIAGNOSTICS", font=ctk.CTkFont(size=10, weight="bold"), text_color=self.studio_accent).pack(anchor="w", padx=10, pady=2)
        
        self.txt_validation = ctk.CTkTextbox(validation_frame, fg_color="transparent", text_color=self.studio_text, font=ctk.CTkFont(size=9))
        self.txt_validation.pack(fill="both", expand=True, padx=10, pady=(0, 5))
        self.txt_validation.configure(state="disabled")

    def toggle_character_mode(self):
        self.parent.config["character_overlay_mode"] = self.char_overlay_var.get()
        self.parent.save_config()
        self.refresh_preview()
        self.validate_safe_area()

    def on_char_dur_slider(self, val):
        v = round(float(val), 1)
        self.lbl_char_dur.configure(text=f"{v:.1f}s")
        self.parent.config["character_overlay_duration"] = v
        self.parent.save_config()
        self.refresh_preview()

    def on_preset_menu_changed(self, preset_type):
        self.apply_preset(preset_type)

    def apply_preset(self, preset_type):
        if self.selected_idx < 0 or self.selected_idx >= len(self.overlays):
            return
        o = self.overlays[self.selected_idx]
        o["type"] = preset_type
        if preset_type == "Channel Name":
            o["text"] = "AZT Studio"
            o["position"] = "Top Left"
            o["animation"] = "Slide"
            o["size"] = 18
            o["color"] = "White"
            o["bg_mode"] = "Shadow"
            o["opacity"] = 100
        elif preset_type == "Episode Title":
            o["text"] = "EPISODE 1: The Beginning"
            o["position"] = "Center"
            o["animation"] = "Fade"
            o["size"] = 28
            o["color"] = "Yellow"
            o["bg_mode"] = "Solid Box"
            o["bg_color"] = "Black"
            o["opacity"] = 90
        elif preset_type == "Character Name":
            o["text"] = "Speaker Name"
            o["position"] = "Bottom Left"
            o["animation"] = "Fade"
            o["size"] = 18
            o["color"] = "Cyan"
            o["bg_mode"] = "Shadow"
            o["opacity"] = 100
        elif preset_type == "Location Tag":
            o["text"] = "NEW YORK CITY"
            o["position"] = "Top Left"
            o["animation"] = "Slide"
            o["size"] = 16
            o["color"] = "White"
            o["bg_mode"] = "Solid Box"
            o["bg_color"] = "Red"
            o["opacity"] = 100
        elif preset_type == "Watermark":
            o["text"] = "AZT-Tools.com"
            o["position"] = "Top Right"
            o["animation"] = "None"
            o["size"] = 14
            o["color"] = "White"
            o["bg_mode"] = "None"
            o["opacity"] = 40
        else:
            o["text"] = "Custom Text"
            o["position"] = "Center"
            o["animation"] = "None"
            o["size"] = 24
            o["color"] = "White"
            o["bg_mode"] = "None"
            o["opacity"] = 100
        
        self.load_active_to_form()
        self.on_field_changed()

    def apply_template_action(self):
        template = self.template_menu.get()
        self.parent.config["overlay_template"] = template
        self.overlays.clear()
        
        if template == "YouTube":
            self.overlays.append({
                "id": "yt_watermark",
                "type": "Watermark",
                "text": "SUBSCRIBE",
                "start": 0.0,
                "end": self.video_duration,
                "position": "Top Right",
                "animation": "None",
                "font": "Arial",
                "size": 14,
                "color": "White",
                "bg_mode": "None",
                "bg_color": "Black",
                "opacity": 40
            })
            self.overlays.append({
                "id": "yt_channel",
                "type": "Channel Name",
                "text": "AZT Studio",
                "start": 0.0,
                "end": min(5.0, self.video_duration),
                "position": "Bottom Left",
                "animation": "Slide",
                "font": "Segoe UI",
                "size": 18,
                "color": "White",
                "bg_mode": "Shadow",
                "bg_color": "Black",
                "opacity": 100
            })
        elif template == "Documentary":
            self.overlays.append({
                "id": "doc_location",
                "type": "Location Tag",
                "text": "AMAZON BASIN",
                "start": 1.0,
                "end": min(6.0, self.video_duration),
                "position": "Top Left",
                "animation": "Fade",
                "font": "Georgia",
                "size": 16,
                "color": "White",
                "bg_mode": "Solid Box",
                "bg_color": "Dark Gray",
                "opacity": 90
            })
            self.overlays.append({
                "id": "doc_speaker",
                "type": "Character Name",
                "text": "Dr. Elena Rostova\nLead Biologist",
                "start": 2.0,
                "end": min(8.0, self.video_duration),
                "position": "Bottom Left",
                "animation": "Fade",
                "font": "Georgia",
                "size": 20,
                "color": "Cyan",
                "bg_mode": "Shadow",
                "bg_color": "Black",
                "opacity": 100
            })
        elif template == "News":
            self.overlays.append({
                "id": "news_location",
                "type": "Location Tag",
                "text": "LIVE - LONDON",
                "start": 0.0,
                "end": min(10.0, self.video_duration),
                "position": "Top Left",
                "animation": "Slide",
                "font": "Arial",
                "size": 16,
                "color": "White",
                "bg_mode": "Solid Box",
                "bg_color": "Red",
                "opacity": 100
            })
            self.overlays.append({
                "id": "news_title",
                "type": "Episode Title",
                "text": "BREAKING NEWS: Global Climate Summit Begins",
                "start": 0.0,
                "end": self.video_duration,
                "position": "Bottom Center",
                "animation": "None",
                "font": "Arial",
                "size": 24,
                "color": "Yellow",
                "bg_mode": "Solid Box",
                "bg_color": "Black",
                "opacity": 100
            })
        elif template == "Storytelling":
            self.overlays.append({
                "id": "story_title",
                "type": "Episode Title",
                "text": "CHAPTER ONE\nThe Long Journey Home",
                "start": 0.0,
                "end": min(4.0, self.video_duration),
                "position": "Center",
                "animation": "Zoom",
                "font": "Times New Roman",
                "size": 36,
                "color": "Yellow",
                "bg_mode": "None",
                "bg_color": "Black",
                "opacity": 100
            })
        
        self.selected_idx = 0 if self.overlays else -1
        self.update_list()
        self.load_active_to_form()
        self.refresh_preview()
        self.validate_safe_area()

    def update_list(self):
        for w in self.list_frame.winfo_children():
            w.destroy()
            
        for idx, o in enumerate(self.overlays):
            name = f"{o['type']}: {o['text']}"
            if len(name) > 25:
                name = name[:22] + "..."
            time_str = f"[{o['start']:.1f}s - {o['end']:.1f}s]"
            
            card = ctk.CTkFrame(self.list_frame, fg_color=self.studio_card if idx != self.selected_idx else self.studio_border, 
                                 border_color=self.studio_border, border_width=1, height=45)
            card.pack(fill="x", pady=2, padx=2)
            card.pack_propagate(False)
            
            lbl_n = ctk.CTkLabel(card, text=name, font=ctk.CTkFont(size=10, weight="bold"), text_color=self.studio_text, anchor="w")
            lbl_n.pack(fill="x", padx=5, pady=(2, 0))
            
            lbl_t = ctk.CTkLabel(card, text=time_str, font=ctk.CTkFont(size=9), text_color=self.studio_muted, anchor="w")
            lbl_t.pack(fill="x", padx=5, pady=(0, 2))
            
            def make_click(i):
                return lambda e: self.select_overlay(i)
            card.bind("<Button-1>", make_click(idx))
            lbl_n.bind("<Button-1>", make_click(idx))
            lbl_t.bind("<Button-1>", make_click(idx))

    def select_overlay(self, idx):
        self.selected_idx = idx
        self.update_list()
        self.load_active_to_form()
        self.refresh_preview()
        self.validate_safe_area()

    def load_active_to_form(self):
        if self.selected_idx < 0 or self.selected_idx >= len(self.overlays):
            self.entry_text.delete(0, "end")
            self.entry_start.delete(0, "end")
            self.entry_end.delete(0, "end")
            return
            
        o = self.overlays[self.selected_idx]
        
        self.entry_text.delete(0, "end")
        self.entry_text.insert(0, o["text"])
        
        self.preset_menu.set(o.get("type", "Custom Text"))
        self.opt_pos.set(o.get("position", "Top Left"))
        self.opt_anim.set(o.get("animation", "None"))
        
        self.entry_start.delete(0, "end")
        self.entry_start.insert(0, f"{o.get('start', 0.0):.1f}")
        
        self.entry_end.delete(0, "end")
        self.entry_end.insert(0, f"{o.get('end', 5.0):.1f}")
        
        self.opt_font.set(o.get("font", "Arial"))
        self.opt_size.set(str(o.get("size", 24)))
        self.opt_color.set(o.get("color", "White"))
        self.opt_bg.set(o.get("bg_mode", "None"))
        self.opt_bg_color.set(o.get("bg_color", "Black"))
        
        op = o.get("opacity", 100)
        self.slider_opacity.set(op)
        self.lbl_op_val.configure(text=f"{op}%")

    def on_field_changed(self, *args):
        if self.selected_idx < 0 or self.selected_idx >= len(self.overlays):
            return
        o = self.overlays[self.selected_idx]
        
        o["text"] = self.entry_text.get()
        o["position"] = self.opt_pos.get()
        o["animation"] = self.opt_anim.get()
        
        try:
            o["start"] = float(self.entry_start.get())
        except ValueError:
            o["start"] = 0.0
            
        try:
            o["end"] = float(self.entry_end.get())
        except ValueError:
            o["end"] = 5.0
            
        if o["start"] < 0: o["start"] = 0.0
        if o["end"] > self.video_duration: o["end"] = self.video_duration
        if o["start"] > o["end"]: o["start"] = o["end"]
        
        o["font"] = self.opt_font.get()
        try:
            o["size"] = int(self.opt_size.get())
        except ValueError:
            o["size"] = 24
            
        o["color"] = self.opt_color.get()
        o["bg_mode"] = self.opt_bg.get()
        o["bg_color"] = self.opt_bg_color.get()
        
        self.update_list()
        self.refresh_preview()
        self.validate_safe_area()

    def on_opacity_changed(self, val):
        op = int(float(val))
        self.lbl_op_val.configure(text=f"{op}%")
        if self.selected_idx >= 0 and self.selected_idx < len(self.overlays):
            self.overlays[self.selected_idx]["opacity"] = op
            self.refresh_preview()

    def add_overlay(self):
        import uuid
        new_ov = {
            "id": str(uuid.uuid4())[:8],
            "type": "Custom Text",
            "text": "New Overlay",
            "start": max(0.0, self.scrub_time),
            "end": min(self.video_duration, self.scrub_time + 4.0),
            "position": "Center",
            "animation": "None",
            "font": "Arial",
            "size": 24,
            "color": "White",
            "bg_mode": "None",
            "bg_color": "Black",
            "opacity": 100
        }
        self.overlays.append(new_ov)
        self.selected_idx = len(self.overlays) - 1
        self.update_list()
        self.load_active_to_form()
        self.refresh_preview()
        self.validate_safe_area()

    def delete_overlay(self):
        if self.selected_idx >= 0 and self.selected_idx < len(self.overlays):
            del self.overlays[self.selected_idx]
            self.selected_idx = min(self.selected_idx, len(self.overlays) - 1)
            self.update_list()
            self.load_active_to_form()
            self.refresh_preview()
            self.validate_safe_area()

    def clear_all(self):
        self.overlays.clear()
        self.selected_idx = -1
        self.update_list()
        self.load_active_to_form()
        self.refresh_preview()
        self.validate_safe_area()

    def on_scrub_slider(self, val):
        self.scrub_time = float(val)
        self.lbl_scrub_time.configure(text=f"Playhead: {self.scrub_time:.2f}s")
        if self.is_playing_anim:
            self.toggle_anim_play()
        self.refresh_preview()
        self.validate_safe_area()

    def toggle_anim_play(self):
        if self.is_playing_anim:
            self.is_playing_anim = False
            self.btn_play_anim.configure(text="▶ Play Anim")
            if self.anim_timer_id is not None:
                self.after_cancel(self.anim_timer_id)
                self.anim_timer_id = None
            self.refresh_preview()
        else:
            if self.selected_idx < 0:
                return
            o = self.overlays[self.selected_idx]
            self.is_playing_anim = True
            self.btn_play_anim.configure(text="⏸ Pause")
            self.anim_t = o["start"]
            self.run_animation_step()
            
    def run_animation_step(self):
        if not self.winfo_exists() or not self.is_playing_anim:
            return
        if self.selected_idx < 0:
            self.toggle_anim_play()
            return
        o = self.overlays[self.selected_idx]
        if self.anim_t > o["end"]:
            self.anim_t = o["start"]
            
        self.scrub_slider.set(self.anim_t)
        self.lbl_scrub_time.configure(text=f"Playhead: {self.anim_t:.2f}s")
        self.refresh_preview()
        self.validate_safe_area()
        
        self.anim_t += 0.05
        self.anim_timer_id = self.after(50, self.run_animation_step)

    def validate_safe_area(self):
        warnings = []
        
        active_overlays = []
        for o in self.overlays:
            if o.get("start", 0.0) <= self.scrub_time <= o.get("end", 0.0):
                active_overlays.append(o)
                
        has_active_sub = False
        for s in self.segments:
            if s.get("start", 0.0) <= self.scrub_time <= s.get("end", 0.0):
                has_active_sub = True
                break
                
        for o in active_overlays:
            text = o.get("text", "").strip()
            pos = o.get("position", "Top Left")
            bg = o.get("bg_mode", "None")
            color = o.get("color", "White").lower()
            size = o.get("size", 24)
            
            if o.get("start", 0.0) >= o.get("end", 0.0):
                warnings.append(f"❌ ERROR: [{o['type']}] Start time must be before end time.")
            elif o.get("end", 0.0) - o.get("start", 0.0) < 0.5:
                warnings.append(f"⚠️ WARNING: [{o['type']}] Duration is very short (< 0.5s).")
                
            if has_active_sub and pos in ["Bottom Center", "Bottom Left", "Bottom Right"]:
                warnings.append(f"⚠️ OVERLAP: [{o['type']}] positioned at {pos} may overlap with bottom subtitles.")
                
            if bg == "None" and color in ["white", "yellow", "cyan", "#ffffff", "#ffff00", "#00ffff"]:
                warnings.append(f"ℹ️ READABILITY: [{o['type']}] light color text without background box/shadow may be hard to read.")
                
            if size < 12:
                warnings.append(f"ℹ️ READABILITY: [{o['type']}] font size ({size}) is very small.")
                
            if len(text) > 40:
                warnings.append(f"⚠️ BOUNDARY: [{o['type']}] text is very long and might exceed screen boundaries.")

        self.txt_validation.configure(state="normal")
        self.txt_validation.delete("1.0", "end")
        
        try:
            self.txt_validation._textbox.tag_config("red", foreground="#ef4444")
            self.txt_validation._textbox.tag_config("yellow", foreground="#f59e0b")
            self.txt_validation._textbox.tag_config("green", foreground="#10b981")
        except Exception:
            pass
            
        if not active_overlays:
            self.txt_validation.insert("end", "💤 No active overlays at the current playhead timestamp.\n")
        elif not warnings:
            self.txt_validation.insert("end", "🎉 ALL OVERLAY CHECKS PASSED [🟢 OK]\n", "green")
            self.txt_validation.insert("end", "Placement is safe and contrast diagnostics look good.")
        else:
            self.txt_validation.insert("end", f"⚠️ {len(warnings)} ISSUES DETECTED:\n\n", "yellow")
            for w in warnings:
                tag = "red" if "ERROR" in w or "OVERLAP" in w else "yellow"
                self.txt_validation.insert("end", f"  • {w}\n", tag)
                
        self.txt_validation.configure(state="disabled")

    def refresh_preview(self):
        if not self.winfo_exists():
            return
            
        cw = self.preview_canvas.winfo_width()
        ch = self.preview_canvas.winfo_height()
        if cw < 10: cw = 580
        if ch < 10: ch = 280
        
        from PIL import ImageTk
        
        t_preview = self.anim_t if self.is_playing_anim else self.scrub_time
        bg_pil = self.extract_frame(t_preview).copy()
        
        scale_factor = cw / 1280.0
        
        draw_subtitles_on_preview(bg_pil, t_preview, cw, ch, scale_factor, self.segments, self.parent.config)
        
        draw_overlays_on_pil(
            bg_pil, t_preview, cw, ch, scale_factor,
            self.parent.config, segments=self.segments,
            is_anim_preview=self.is_playing_anim,
            anim_elapsed=(t_preview - self.overlays[self.selected_idx]["start"] if self.selected_idx >= 0 else 0.0),
            anim_dur=(self.overlays[self.selected_idx]["end"] - self.overlays[self.selected_idx]["start"] if self.selected_idx >= 0 else 0.0),
            active_overlay_id=(self.overlays[self.selected_idx]["id"] if self.selected_idx >= 0 else None)
        )
        
        from PIL import ImageDraw
        draw_margin = ImageDraw.Draw(bg_pil)
        margin_x = int(cw * 0.05)
        margin_y = int(ch * 0.05)
        draw_margin.rectangle([margin_x, margin_y, cw - margin_x, ch - margin_y], outline=(99, 102, 241, 100), width=1)
        
        self.preview_bg_photo = ImageTk.PhotoImage(bg_pil)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, image=self.preview_bg_photo, anchor="nw")

    def save_and_close(self):
        self.parent.config["overlays"] = self.overlays
        self.parent.config["character_overlay_mode"] = self.char_overlay_var.get()
        self.parent.save_config()
        
        if hasattr(self.parent, "subtitle_preview_window") and self.parent.subtitle_preview_window:
            try:
                self.parent.subtitle_preview_window.refresh_preview()
            except Exception:
                pass
                
        self.destroy()

import sys
import traceback
import datetime

def global_excepthook(exc_type, exc_value, exc_tb):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    try:
        with open("crash_log.txt", "a", encoding="utf-8") as f:
            f.write(f"\n--- Crash at {datetime.datetime.now()} ---\n")
            traceback.print_exception(exc_type, exc_value, exc_tb, file=f)
    except Exception:
        pass
    sys.__excepthook__(exc_type, exc_value, exc_tb)

sys.excepthook = global_excepthook

# Back-compat alias for scripts that do `from main import App`
App = AutoDubberApp


_INSTANCE_MUTEX_HANDLE = None


def run_frozen_internal_command() -> bool:
    """Run a private frozen worker command without constructing the GUI."""
    if not getattr(sys, "frozen", False) or len(sys.argv) < 2:
        return False
    if sys.argv[1] == "--internal-demucs":
        from demucs.separate import main as demucs_main
        demucs_main(sys.argv[2:])
        return True
    return False


def acquire_single_instance() -> bool:
    """Allow one interactive OpenAutoDubber window per Windows session."""
    global _INSTANCE_MUTEX_HANDLE
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        handle = kernel32.CreateMutexW(None, False, "Local\\OpenAutoDubber-AZT-v2.1")
        if not handle:
            return True
        if kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            kernel32.CloseHandle(handle)
            return False
        _INSTANCE_MUTEX_HANDLE = handle
        return True
    except Exception:
        # A mutex failure must not prevent the application from starting.
        return True


def show_already_running_notice() -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            0,
            "AZT Auto Dubber is already running. Check the taskbar for the existing window.",
            "AZT Auto Dubber",
            0x40,
        )
    except Exception:
        pass


def require_valid_license(parent) -> bool:
    """Validate the installed key or display a blocking activation dialog."""
    current = validate_installed_license()
    if current.valid:
        return True

    result = {"activated": False}
    parent.withdraw()
    dialog = ctk.CTkToplevel(parent)
    dialog.title("OpenAutoDubber Activation")
    dialog.geometry("500x315")
    dialog.resizable(False, False)
    dialog.configure(fg_color=DARK_BG)
    dialog.transient(parent)
    dialog.grab_set()

    ctk.CTkLabel(
        dialog,
        text="LICENSE ACTIVATION",
        font=ctk.CTkFont(size=22, weight="bold"),
        text_color=GOLD,
    ).pack(pady=(28, 8))
    ctk.CTkLabel(
        dialog,
        text="Enter your OpenAutoDubber license key to continue.",
        text_color=TEXT_GRAY,
    ).pack(pady=(0, 18))
    key_entry = ctk.CTkEntry(dialog, width=420, height=38, show="•", placeholder_text="License key")
    key_entry.pack(padx=35)
    status_label = ctk.CTkLabel(dialog, text=current.message, text_color=RED, wraplength=420)
    status_label.pack(pady=12)

    def activate():
        status = activate_license(key_entry.get())
        if status.valid:
            result["activated"] = True
            dialog.destroy()
        else:
            status_label.configure(text=status.message, text_color=RED)

    def cancel():
        dialog.destroy()

    button_row = ctk.CTkFrame(dialog, fg_color="transparent")
    button_row.pack(pady=5)
    ctk.CTkButton(button_row, text="ACTIVATE", command=activate, fg_color=GOLD, text_color="black").pack(side="left", padx=6)
    ctk.CTkButton(button_row, text="EXIT", command=cancel, fg_color=BORDER_GRAY).pack(side="left", padx=6)
    dialog.protocol("WM_DELETE_WINDOW", cancel)
    dialog.after(100, key_entry.focus_set)
    parent.wait_window(dialog)
    if result["activated"]:
        parent.deiconify()
    return result["activated"]


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    if run_frozen_internal_command():
        raise SystemExit(0)

    if not acquire_single_instance():
        show_already_running_notice()
        raise SystemExit(0)

    print("[BOOT] Running:", __file__)

    app = AutoDubberApp()
    if require_valid_license(app):
        app.mainloop()
    else:
        app.destroy()


