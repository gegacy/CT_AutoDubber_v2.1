import os
import json
import uuid

class CharacterManager:
    """
    Handles scanning the character library, analyzing speakers, and dynamically 
    assigning or generating character profiles.
    """
    
    DEFAULT_POOLS = {
        "Male Adult": ["en-US-GuyNeural", "en-US-DavisNeural", "en-US-ChristopherNeural", "en-US-EricNeural"],
        "Female Adult": ["en-US-AriaNeural", "en-US-JennyNeural", "en-US-SaraNeural", "en-US-MichelleNeural"],
        "Young": ["en-US-AnaNeural", "en-US-ChristopherNeural"], # Soft/Young
        "Narrator": ["en-US-SteffanNeural", "en-US-MichelleNeural"],
        "Unknown": ["en-US-SteffanNeural"]
    }
    
    def __init__(self, base_dir: str, project_folder: str = None, target_lang: str = "English"):
        self.base_dir = base_dir
        self.project_folder = project_folder
        self.target_lang = target_lang or "English"
        self.char_dir = os.path.join(base_dir, "characters")
        self.auto_char_dir = os.path.join(self.char_dir, "auto_generated")
        os.makedirs(self.auto_char_dir, exist_ok=True)
        self.library = {}
        # Language-aware pools for multi-character casting
        try:
            from multi_cast import get_voice_pool
            male = get_voice_pool(self.target_lang, "Male")
            female = get_voice_pool(self.target_lang, "Female")
            self.DEFAULT_POOLS = {
                "Male Adult": male,
                "Female Adult": female,
                "Young": female[:2] + male[:1],
                "Narrator": male[:1] + female[:1],
                "Unknown": male[:1] or ["en-US-GuyNeural"],
            }
        except Exception:
            pass
        
    def scan_library(self):
        """Scans characters/ and characters/auto_generated/ for .json profiles"""
        self.library = {}
        
        def _scan_dir(d):
            if not os.path.exists(d):
                return
            for f in os.listdir(d):
                if f.endswith(".json"):
                    path = os.path.join(d, f)
                    try:
                        with open(path, "r", encoding="utf-8") as file:
                            data = json.load(file)
                            name = os.path.splitext(f)[0]
                            self.library[name] = data
                    except Exception:
                        pass
        
        _scan_dir(self.char_dir)
        _scan_dir(self.auto_char_dir)
        
    def generate_new_character(self, gender: str, age: str, archetype: str, project_id: str, used_voices: set, profile: dict = None) -> str:
        """
        Creates a new character profile dynamically based on available voice pools.
        Returns the character name (e.g. Female_Adult_1)
        """
        pool_key = f"{gender} {age}"
        if pool_key not in self.DEFAULT_POOLS:
            if age == "Young" or age == "Child":
                pool_key = "Young"
            elif archetype.lower() == "narrator":
                pool_key = "Narrator"
            elif gender in ["Male", "Female"]:
                pool_key = f"{gender} Adult"
            else:
                pool_key = "Unknown"
                
        available_voices = [v for v in self.DEFAULT_POOLS.get(pool_key, self.DEFAULT_POOLS["Unknown"]) if v not in used_voices]
        
        # If exhausted, just reuse the first one
        if not available_voices:
            voice_id = self.DEFAULT_POOLS.get(pool_key, self.DEFAULT_POOLS["Unknown"])[0]
        else:
            voice_id = available_voices[0]
            
        # Determine unique name
        prefix = f"{gender}_{age}" if gender != "Unknown" else "Unknown"
        idx = 1
        while f"{prefix}_{idx}" in self.library:
            idx += 1
            
        char_name = f"{prefix}_{idx}"
        
        # Dynamic voice profile defaults
        speed_val = "+0%"
        pitch_val = "+0Hz"
        emotion_val = "Neutral"
        notes_val = "Auto-generated character profile"

        if profile:
            emotion_val = profile.get("emotion", "Neutral")
            notes_val = profile.get("speaking_style", "") or notes_val
            
            # Apply Dynamic Voice Profiles
            is_narrator = profile.get("narrator", False) or archetype.lower() == "narrator"
            sp_speed = profile.get("speaking_speed", "Medium")
            
            if is_narrator:
                speed_val = "-15%"  # Slow
                pitch_val = "-2Hz"  # Deep
                emotion_val = "Calm"
            elif gender == "Female" and age in ["Young", "Child"]:
                # Young Girl
                speed_val = "+10%"  # Energetic / faster
                pitch_val = "+3Hz"  # Higher
                emotion_val = "Excited"
            elif gender == "Female" and (age == "Adult" or archetype.lower() == "protagonist"):
                # Mother profile
                speed_val = "-5%"
                pitch_val = "+0Hz"
                emotion_val = "Warm"  # Warm, Gentle
            elif archetype.lower() == "villain":
                # Villain profile
                speed_val = "-10%"  # Slower
                pitch_val = "-3Hz"  # Lower
                emotion_val = "Angry"
            else:
                if sp_speed == "Slow":
                    speed_val = "-10%"
                elif sp_speed == "Fast":
                    speed_val = "+10%"

        char_data = {
            "name": char_name,
            "voice": voice_id, # Our UI uses 'voice' for voice_id
            "gender": gender,
            "age": age,
            "archetype": archetype,
            "speed": speed_val,
            "pitch": pitch_val,
            "volume": "+0%",
            "emotion": emotion_val,
            "confidence": 100,
            "created_by": "auto",
            "source_project_id": project_id,
            "notes": notes_val
        }
        
        out_path = os.path.join(self.auto_char_dir, f"{char_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(char_data, f, indent=4)
            
        self.library[char_name] = char_data
        return char_name

    def find_matching_character(self, gender: str, age: str, archetype: str, used_characters: set) -> str:
        """Finds an existing character profile matching criteria, avoiding used characters."""
        for name, data in self.library.items():
            if name in used_characters:
                continue
            
            # Match logic
            c_gender = data.get("gender", "Unknown")
            c_age = data.get("age", "Adult")
            
            if c_gender == gender and c_age == age:
                return name
                
        return None

    def analyze_speaker_semantic(self, speaker: str, segments: list, api_keys: list, model_name: str) -> dict:
        """Run Gemini analysis once per detected speaker."""
        keys = [api_keys] if isinstance(api_keys, str) else api_keys
        if not keys:
            return {"gender": "Unknown", "age": "Adult", "archetype": "Unknown", "confidence": 0}
            
        speaker_lines = []
        for seg in segments:
            if seg.get("speaker") == speaker:
                speaker_lines.append(seg.get("text", ""))
                
        if not speaker_lines:
            return {"gender": "Unknown", "age": "Adult", "archetype": "Unknown", "confidence": 0}
            
        speaker_dialogue = "\n".join(f"- {line}" for line in speaker_lines[:15])
        
        for idx, key in enumerate(keys):
            try:
                import warnings
                warnings.filterwarnings("ignore", category=UserWarning, module="google.generativeai")
                import warnings
                warnings.filterwarnings("ignore", category=UserWarning, module="google.generativeai")
                import google.generativeai as genai
                genai.configure(api_key=key)
                model = genai.GenerativeModel(model_name)
                
                prompt = (
                    "You are a professional dialogue and casting analyzer. Given the speaker name and their dialogue lines from a video transcript, analyze the context, vocabulary, grammar, and style to predict their demographic profile.\n\n"
                    f"Speaker: {speaker}\n"
                    f"Dialogue lines:\n{speaker_dialogue}\n\n"
                    "Return a single JSON block containing EXACTLY these keys:\n"
                    '- "gender": (one of: "Male", "Female", "Unknown")\n'
                    '- "age": (one of: "Child", "Young", "Adult", "Elderly")\n'
                    '- "archetype": (one of: "Narrator", "Protagonist", "Villain", "Background", "Unknown")\n'
                    '- "confidence": (an integer from 0 to 100, representing your overall confidence)\n\n'
                    "Do NOT return any other text or markdown blocks, just the raw JSON."
                )
                
                response = model.generate_content(
                    prompt,
                    generation_config={"response_mime_type": "application/json"}
                )
                raw_text = response.text.strip()
                
                if raw_text.startswith("```"):
                    lines = raw_text.splitlines()
                    if lines[0].startswith("```json") or lines[0].startswith("```"):
                        raw_text = "\n".join(lines[1:-1]).strip()
                        
                data = json.loads(raw_text)
                return {
                    "gender": data.get("gender", "Unknown"),
                    "age": data.get("age", "Adult"),
                    "archetype": data.get("archetype", "Unknown"),
                    "confidence": int(data.get("confidence", 0))
                }
            except Exception:
                pass
                
        return {"gender": "Unknown", "age": "Adult", "archetype": "Unknown", "confidence": 0}

    def assign_voices(self, project_data: dict, segments: list, unique_speakers: list, manual_assignments: dict, api_keys: list, model_name: str, log_callback=None, speaker_profiles: dict = None) -> dict:
        """
        Main pipeline logic.
        Updates project_data['speaker_analysis'] in-place.
        Returns a dict of final voice assignments: {speaker: 'Character: Name'} or {speaker: 'Needs Input'}
        """
        self.scan_library()
        
        if "speaker_analysis" not in project_data:
            project_data["speaker_analysis"] = {}
            
        analysis_cache = project_data["speaker_analysis"]
        
        final_assignments = {}
        used_characters = set()
        used_voices = set()
        
        # 1. First Pass: Handle Manual Assignments to protect them
        for spk in unique_speakers:
            if spk in manual_assignments:
                val = manual_assignments[spk]
                if val != "Use Main Config Setting" and val != "Needs Input":
                    final_assignments[spk] = val
                    if val.startswith("Character: "):
                        char_name = val.split("Character: ")[1]
                        used_characters.add(char_name)
                        if char_name in self.library:
                            used_voices.add(self.library[char_name].get("voice"))
                            
        # 2. Second Pass: Automatic Assignment
        for spk in unique_speakers:
            if spk in final_assignments:
                continue # Manual override takes precedence
                
            # Check Cache
            if spk in analysis_cache:
                analysis = analysis_cache[spk]
                if log_callback: log_callback(f"[CACHE] Loaded analysis for '{spk}'")
            elif speaker_profiles and spk in speaker_profiles:
                prof = speaker_profiles[spk]
                analysis = {
                    "gender": prof.get("gender", "Unknown"),
                    "age": prof.get("age", "Adult"),
                    "archetype": "Narrator" if prof.get("narrator") else (prof.get("archetype") or "Unknown"),
                    "confidence": 100
                }
                analysis_cache[spk] = analysis
                if log_callback: log_callback(f"[PROFILES] Using pre-analyzed profile for '{spk}'")
            else:
                if log_callback: log_callback(f"[ANALYSIS] Running Semantic Analysis for '{spk}'...")
                analysis = self.analyze_speaker_semantic(spk, segments, api_keys, model_name)
                analysis_cache[spk] = analysis
                
            conf = analysis.get("confidence", 0)
            
            # Existing Project Character logic
            assigned_char = analysis.get("assigned_character")
            if assigned_char and assigned_char not in used_characters:
                # Reuse from project cache
                final_assignments[spk] = f"Character: {assigned_char}"
                used_characters.add(assigned_char)
                if assigned_char in self.library:
                    used_voices.add(self.library[assigned_char].get("voice"))
                continue

            # Confidence check
            if conf < 50:
                final_assignments[spk] = "Needs Input"
                if log_callback: log_callback(f"[WARNING] Speaker '{spk}' confidence too low ({conf}%). Marked Needs Input.")
                continue
                
            if 50 <= conf <= 69:
                if log_callback: log_callback(f"[WARNING] Speaker '{spk}' confidence is {conf}%. Review Recommended.")
                
            # Match from Library
            matched_char = self.find_matching_character(analysis["gender"], analysis["age"], analysis["archetype"], used_characters)
            
            if matched_char:
                if log_callback: log_callback(f"[ASSIGN] Found existing library match for '{spk}': {matched_char}")
            else:
                if log_callback: log_callback(f"[GENERATE] No match found. Auto-generating character for '{spk}'...")
                matched_char = self.generate_new_character(
                    gender=analysis["gender"], 
                    age=analysis["age"], 
                    archetype=analysis["archetype"], 
                    project_id=project_data.get("project_id", "unknown"),
                    used_voices=used_voices,
                    profile=speaker_profiles.get(spk) if speaker_profiles else None
                )
                
            final_assignments[spk] = f"Character: {matched_char}"
            analysis["assigned_character"] = matched_char # Cache it
            used_characters.add(matched_char)
            if matched_char in self.library:
                used_voices.add(self.library[matched_char].get("voice"))
                
        # If any speaker resulted in "Needs Input", we should flag the pipeline status later
        return final_assignments
