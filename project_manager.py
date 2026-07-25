import os
import json
import time
import hashlib
import uuid
from typing import Dict, Any, Optional

class ProjectManager:
    """Handles the creation, loading, and updating of .aztproj files and their directories."""

    REQUIRED_FOLDERS = [
        "exports",
        "logs",
        "subtitles",
        "voices",
        "temp",
        "reports"
    ]

    def __init__(self, output_dir: str):
        self.output_dir = output_dir

    @staticmethod
    def _generate_file_hash(file_path: str) -> str:
        """Generates a quick hash for the source file to detect if it changed."""
        if not os.path.exists(file_path):
            return ""
        
        # We just hash the first 1MB for speed on large video files
        hasher = hashlib.md5()
        try:
            with open(file_path, 'rb') as f:
                buf = f.read(1024 * 1024)
                hasher.update(buf)
            # Mix in the file size for slightly better collision resistance on same-prefix files
            size_str = str(os.path.getsize(file_path)).encode('utf-8')
            hasher.update(size_str)
            return hasher.hexdigest()
        except Exception:
            return ""

    def create_project(self, source_video_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """Creates the directory structure and initial .aztproj file."""
        base_name = os.path.splitext(os.path.basename(source_video_path))[0]
        project_folder_name = f"{base_name}_Project"
        project_folder_path = os.path.join(self.output_dir, project_folder_name)

        # Create folders
        os.makedirs(project_folder_path, exist_ok=True)
        for folder in self.REQUIRED_FOLDERS:
            os.makedirs(os.path.join(project_folder_path, folder), exist_ok=True)

        project_file_path = os.path.join(project_folder_path, "project.aztproj")

        # Gather video info
        video_size = os.path.getsize(source_video_path) if os.path.exists(source_video_path) else 0
        video_hash = self._generate_file_hash(source_video_path)
        
        # We will retrieve actual duration later with ffprobe, placeholder for now
        video_duration = 0.0

        project_data = {
            "project_id": str(uuid.uuid4()),
            "app_version": "4.0",
            "created_at": time.time(),
            "updated_at": time.time(),
            "source_video_path": source_video_path,
            "source_video_filename": os.path.basename(source_video_path),
            "source_video_hash": video_hash,
            "source_video_duration": video_duration,
            "source_video_size": video_size,
            "output_folder": project_folder_path,
            "target_language": config.get("target_language", ""),
            "source_language": config.get("source_language", "Auto"),
            "pipeline_status": "Queued",
            "current_step": "",
            "progress_percent": 0.0,
            "dialogue_segments": [],
            "translation_memory": {},
            "speaker_profiles": {},
            "voice_assignments": {},
            "subtitle_settings": {
                "enabled": config.get("subtitles_enabled", True),
                "burn": config.get("burn_subtitles", False),
                "format": config.get("subtitle_format", "SRT (Recommended)")
            },
            "overlay_settings": {},
            "background_audio_mode": config.get("bg_audio_mode", "Professional Dub Mode"),
            "errors": [],
            "warnings": []
        }

        self.save_project(project_file_path, project_data)
        return project_data

    @staticmethod
    def save_project(project_file_path: str, data: Dict[str, Any]):
        """Saves project data to the .aztproj JSON file."""
        data["updated_at"] = time.time()
        with open(project_file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)

    @staticmethod
    def load_project(project_file_path: str) -> Optional[Dict[str, Any]]:
        """Loads project data from the .aztproj JSON file."""
        if not os.path.exists(project_file_path):
            return None
        try:
            with open(project_file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return None

    def scan_recent_projects(self) -> list:
        """Scans the output directory for incomplete projects to offer recovery."""
        incomplete_projects = []
        if not os.path.exists(self.output_dir):
            return incomplete_projects
            
        for item in os.listdir(self.output_dir):
            item_path = os.path.join(self.output_dir, item)
            if os.path.isdir(item_path) and item.endswith("_Project"):
                # Support both project.aztproj and <name>.aztproj naming
                candidates = [os.path.join(item_path, "project.aztproj")]
                for f in os.listdir(item_path):
                    if f.endswith(".aztproj"):
                        candidates.append(os.path.join(item_path, f))
                data = None
                for proj_file in candidates:
                    if os.path.exists(proj_file):
                        data = self.load_project(proj_file)
                        if data:
                            data["_project_file"] = proj_file
                            data["_project_folder"] = item_path
                            break
                if data and data.get("pipeline_status") not in ["Done", "Exported", "Needs Input", "Completed"]:
                    incomplete_projects.append(data)
                        
        # Sort by updated_at descending
        incomplete_projects.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
        return incomplete_projects

    def update_progress(
        self,
        project_file_path: str,
        status: str = None,
        step: str = None,
        percent: float = None,
        extra: Dict[str, Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update pipeline progress fields on an existing .aztproj file."""
        data = self.load_project(project_file_path)
        if not data:
            return None
        if status is not None:
            data["pipeline_status"] = status
        if step is not None:
            data["current_step"] = step
        if percent is not None:
            data["progress_percent"] = float(percent)
        if extra:
            data.update(extra)
        self.save_project(project_file_path, data)
        return data

    def attach_video_report(self, project_file_path: str, report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        data = self.load_project(project_file_path)
        if not data:
            return None
        data["video_report"] = report
        if report.get("Duration") and data.get("source_video_duration") in (0, 0.0, None):
            # Prefer raw seconds if present in report timings path via project_data already
            pass
        self.save_project(project_file_path, data)
        return data

    def resolve_project_paths(self, source_video_path: str, base_output_dir: str = None) -> Dict[str, str]:
        """Standard project folder layout used by the UI and engine."""
        base_name = os.path.splitext(os.path.basename(source_video_path))[0]
        out_root = base_output_dir or self.output_dir or os.path.dirname(source_video_path)
        project_folder = os.path.join(out_root, f"{base_name}_Project")
        return {
            "base_name": base_name,
            "project_folder": project_folder,
            "project_file": os.path.join(project_folder, f"{base_name}.aztproj"),
            "exports": os.path.join(project_folder, "exports"),
            "logs": os.path.join(project_folder, "logs"),
            "subtitles": os.path.join(project_folder, "subtitles"),
            "voices": os.path.join(project_folder, "voices"),
            "temp": os.path.join(project_folder, "temp"),
            "reports": os.path.join(project_folder, "reports"),
            "blur_regions": os.path.join(project_folder, "blur_regions.json"),
        }
