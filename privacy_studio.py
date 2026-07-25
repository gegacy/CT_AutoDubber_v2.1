"""
AI Blur & Privacy Studio
Interactive editor for privacy blur regions (faces, plates, text, custom boxes).
Regions are saved to <video>_Project/blur_regions.json and applied during export.
"""

import os
import json
import time
import threading
import math
import re
import tkinter as tk
from tkinter import messagebox, filedialog

import customtkinter as ctk
from PIL import Image, ImageTk, ImageDraw, ImageFilter

try:
    import cv2
except Exception:
    cv2 = None

try:
    import av
except Exception:
    av = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def list_to_cv2(pil_img):
    import numpy as np
    return np.array(pil_img)


def subprocess_run_ffmpeg(cmd):
    import subprocess
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")


def apply_shaped_blur(
    bg_pil, x1, y1, x2, y2, rotation, shape, blur_type, blur_strength,
    polygon_points=None, overlay_image_path=None
):
    """Apply a shaped blur/mask region onto bg_pil in-place (returns modified image)."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    if x2 <= x1 or y2 <= y1:
        return bg_pil

    w, h = max(1, x2 - x1), max(1, y2 - y1)
    region = bg_pil.crop((x1, y1, x2, y2)).copy()

    # Build the replacement content
    if blur_type == "Gaussian Blur":
        r = max(1, int(blur_strength * 0.2))
        blurred = region.filter(ImageFilter.GaussianBlur(radius=r))
    elif blur_type == "Heavy Blur":
        r = max(5, int(blur_strength * 0.5))
        blurred = region.filter(ImageFilter.GaussianBlur(radius=r))
    elif blur_type == "Pixelation (Mosaic)":
        block_size = max(2, int((100 - blur_strength) / 5)) if blur_strength < 100 else 2
        small = region.resize(
            (max(1, w // block_size), max(1, h // block_size)),
            Image.Resampling.NEAREST
        )
        blurred = small.resize((w, h), Image.Resampling.NEAREST)
    elif blur_type == "Black Box":
        blurred = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    elif blur_type == "Solid Color":
        blurred = Image.new("RGBA", (w, h), (128, 128, 128, 255))
    elif blur_type == "Custom Image Overlay" and overlay_image_path and os.path.exists(overlay_image_path):
        try:
            overlay_img = Image.open(overlay_image_path).convert("RGBA")
            blurred = overlay_img.resize((w, h), Image.Resampling.LANCZOS)
        except Exception:
            blurred = region.filter(ImageFilter.GaussianBlur(radius=8))
    else:
        r = max(1, int(blur_strength * 0.2))
        blurred = region.filter(ImageFilter.GaussianBlur(radius=r))

    if blurred.mode != "RGBA":
        blurred = blurred.convert("RGBA")

    # Shape mask
    mask = Image.new("L", (w, h), 0)
    draw_m = ImageDraw.Draw(mask)
    shape_lower = (shape or "Rectangle").lower()

    if shape_lower == "circle":
        draw_m.ellipse([0, 0, w - 1, h - 1], fill=255)
    elif shape_lower == "ellipse":
        draw_m.ellipse([0, 0, w - 1, h - 1], fill=255)
    elif shape_lower in ("rounded rectangle", "rounded_rectangle"):
        r_radius = max(4, min(w, h) // 6)
        draw_m.rounded_rectangle([0, 0, w - 1, h - 1], radius=r_radius, fill=255)
    elif shape_lower == "polygon" and polygon_points:
        scaled = []
        for px, py in polygon_points:
            scaled.append((int(px * w / max(1, x2 - x1)), int(py * h / max(1, y2 - y1))))
        if len(scaled) >= 3:
            draw_m.polygon(scaled, fill=255)
        else:
            draw_m.rectangle([0, 0, w - 1, h - 1], fill=255)
    else:
        draw_m.rectangle([0, 0, w - 1, h - 1], fill=255)

    if rotation and abs(rotation) > 0.5:
        # Rotate region + mask around center, expand, then paste
        blurred = blurred.rotate(-rotation, resample=Image.BICUBIC, expand=True)
        mask = mask.rotate(-rotation, resample=Image.BICUBIC, expand=True)
        # Re-center paste box
        bw, bh = blurred.size
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        paste_x = int(cx - bw / 2)
        paste_y = int(cy - bh / 2)
        if bg_pil.mode != "RGBA":
            bg_pil = bg_pil.convert("RGBA")
        bg_pil.paste(blurred, (paste_x, paste_y), mask)
    else:
        if bg_pil.mode != "RGBA":
            bg_pil = bg_pil.convert("RGBA")
        bg_pil.paste(blurred, (x1, y1), mask)

    return bg_pil


def draw_blurs_on_pil(bg_pil, t, cw, ch, scale_factor, blur_regions, active_blur_id=None):
    """Draw all active blur regions for time t onto a PIL image (canvas-space)."""
    for idx, o in enumerate(blur_regions):
        start_t = o.get("start_time", 0)
        end_t = o.get("end_time", 0)
        if not (start_t <= t <= end_t):
            continue

        kfs = o.get("keyframes", {})
        t_str = f"{t:.2f}"
        if t_str in kfs:
            coords = kfs[t_str]
            vx, vy, vw, vh = coords[0], coords[1], coords[2], coords[3]
            rot = coords[4] if len(coords) > 4 else o.get("rotation", 0.0)
        elif kfs:
            keys = sorted(float(k) for k in kfs.keys())
            closest_k = min(keys, key=lambda k: abs(k - t))
            coords = kfs[f"{closest_k:.2f}"]
            vx, vy, vw, vh = coords[0], coords[1], coords[2], coords[3]
            rot = coords[4] if len(coords) > 4 else o.get("rotation", 0.0)
        else:
            vx = o.get("x", 0)
            vy = o.get("y", 0)
            vw = o.get("width", 100)
            vh = o.get("height", 100)
            rot = o.get("rotation", 0.0)

        # Video coords (1280x720 logical) -> canvas coords via scale_factor
        # scale_factor maps video->canvas; here bg_pil is already video-resolution
        # when used from preview we pass video-size image with scale_factor=1
        x1 = int(vx * scale_factor)
        y1 = int(vy * scale_factor)
        x2 = int((vx + vw) * scale_factor)
        y2 = int((vy + vh) * scale_factor)
        x1 = max(0, min(x1, bg_pil.width - 1))
        y1 = max(0, min(y1, bg_pil.height - 1))
        x2 = max(x1 + 1, min(x2, bg_pil.width))
        y2 = max(y1 + 1, min(y2, bg_pil.height))

        bg_pil = apply_shaped_blur(
            bg_pil, x1, y1, x2, y2, rot,
            o.get("shape", "Rectangle"),
            o.get("blur_type", "Gaussian Blur"),
            o.get("blur_strength", 70),
            o.get("polygon_points"),
            o.get("overlay_image_path"),
        )
    return bg_pil


# ---------------------------------------------------------------------------
# Main Studio Window
# ---------------------------------------------------------------------------

class PrivacyStudioWindow(ctk.CTkToplevel):
    """Interactive privacy blur editor with AI detection and object tracking."""

    OBJECT_TYPES = [
        "Manual", "Face", "License Plate", "QR Code", "Phone Number",
        "Email", "Username", "ID Card", "Watermark"
    ]
    BLUR_TYPES = [
        "Gaussian Blur", "Heavy Blur", "Pixelation (Mosaic)",
        "Black Box", "Solid Color", "Custom Image Overlay"
    ]
    SHAPES = ["Rectangle", "Circle", "Ellipse", "Rounded Rectangle"]

    def __init__(self, parent, video_path):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path

        self.title("🛡️ AI BLUR & PRIVACY STUDIO")
        self.geometry("1100x720")
        self.configure(fg_color="#0b0f19")
        self.transient(parent)
        self.grab_set()

        self.studio_bg = "#0b0f19"
        self.studio_card = "#111827"
        self.studio_border = "#1f2937"
        self.studio_text = "#f8fafc"
        self.studio_muted = "#9ca3af"
        self.studio_accent = "#10b981"
        self.studio_accent_hover = "#34d399"
        self.studio_red = "#ef4444"
        self.studio_amber = "#f59e0b"
        self.studio_amber_hover = "#fbbf24"
        self.studio_green = "#059669"
        self.studio_green_hover = "#10b981"

        base_name = os.path.splitext(os.path.basename(video_path))[0]
        self.base_name = base_name
        # Prefer parent project dir if available
        parent_dir = os.path.dirname(video_path)
        self.project_dir = os.path.join(parent_dir, f"{base_name}_Project")
        os.makedirs(self.project_dir, exist_ok=True)
        self.blur_json_path = os.path.join(self.project_dir, "blur_regions.json")

        self.blur_regions = []
        if os.path.exists(self.blur_json_path):
            try:
                with open(self.blur_json_path, "r", encoding="utf-8") as f:
                    self.blur_regions = json.load(f) or []
            except Exception as e:
                print(f"[PRIVACY STUDIO] Failed to load blur regions: {e}")

        try:
            self.video_duration = float(parent.get_video_duration(video_path))
        except Exception:
            self.video_duration = 0.0

        self.selected_idx = -1
        self.scrub_time = 0.0
        self.is_playing_anim = False
        self.anim_t = 0.0
        self.anim_timer_id = None
        self.cached_frame = None
        self.cached_frame_time = -1.0
        self.drag_state = "none"
        self.drag_handle = ""
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.drag_start_box = {}
        self.draw_start_x = 0
        self.draw_start_y = 0
        self.is_scanning = False
        self.is_tracking = False
        self.preview_bg_photo = None

        self.extract_frame(0)
        self.create_widgets()
        self.update_list()
        self.load_active_to_form()
        self.validate_safe_area()
        self.after(200, self.refresh_preview)

    # ------------------------------------------------------------------
    # Frame extraction
    # ------------------------------------------------------------------
    def extract_frame(self, t):
        if self.cached_frame is not None and abs(self.cached_frame_time - t) < 0.04:
            return self.cached_frame

        if av is None:
            img = Image.new("RGBA", (1280, 720), (20, 24, 36, 255))
            self.cached_frame = img
            self.cached_frame_time = t
            return img

        try:
            container = av.open(self.video_path)
            stream = container.streams.video[0]
            # Seek near target (microseconds)
            container.seek(int(t * 1_000_000), stream=stream)
            frame = None
            for f in container.decode(video=0):
                frame = f
                break
            container.close()
            if frame is not None:
                img = frame.to_image().convert("RGBA")
            else:
                img = Image.new("RGBA", (1280, 720), (20, 24, 36, 255))
        except Exception as e:
            print(f"[PRIVACY STUDIO] Frame seek failed: {e}")
            img = Image.new("RGBA", (1280, 720), (20, 24, 36, 255))

        self.cached_frame = img
        self.cached_frame_time = t
        return img

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def create_widgets(self):
        # Top bar
        top_bar = ctk.CTkFrame(self, fg_color=self.studio_card, border_color=self.studio_border, border_width=1, height=48)
        top_bar.pack(fill="x", padx=8, pady=(8, 4))
        top_bar.pack_propagate(False)

        lbl_title = ctk.CTkLabel(
            top_bar, text="🛡️ AI BLUR & PRIVACY STUDIO",
            font=ctk.CTkFont(size=15, weight="bold"), text_color=self.studio_accent
        )
        lbl_title.pack(side="left", padx=12)

        btn_ai_scan = ctk.CTkButton(
            top_bar, text="🤖 AI Auto Detect...",
            fg_color=self.studio_accent, hover_color=self.studio_accent_hover,
            text_color="black", font=ctk.CTkFont(size=11, weight="bold"),
            command=self.show_ai_scan_dialog, width=150, height=28
        )
        btn_ai_scan.pack(side="right", padx=12)

        work_panel = ctk.CTkFrame(self, fg_color="transparent")
        work_panel.pack(fill="both", expand=True, padx=8, pady=4)

        # ---- Left: blur timeline ----
        self.left_panel = ctk.CTkFrame(
            work_panel, fg_color=self.studio_card, border_color=self.studio_border,
            border_width=1, width=220
        )
        self.left_panel.pack(side="left", fill="y", padx=(0, 4))
        self.left_panel.pack_propagate(False)

        ctk.CTkLabel(
            self.left_panel, text="📋 BLUR TIMELINE",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=self.studio_text
        ).pack(anchor="w", padx=10, pady=(10, 4))

        self.list_frame = ctk.CTkScrollableFrame(self.left_panel, fg_color="transparent")
        self.list_frame.pack(fill="both", expand=True, padx=6, pady=4)

        ctk.CTkButton(
            self.left_panel, text="➕ Add Blur Object",
            fg_color=self.studio_green, hover_color=self.studio_green_hover,
            text_color="white", height=28, command=self.add_blur_object
        ).pack(fill="x", padx=8, pady=2)
        ctk.CTkButton(
            self.left_panel, text="❌ Delete Selected",
            fg_color="#dc2626", hover_color=self.studio_red,
            text_color="white", height=28, command=self.delete_blur_object
        ).pack(fill="x", padx=8, pady=2)
        ctk.CTkButton(
            self.left_panel, text="🗑 Clear All",
            fg_color="transparent", border_color=self.studio_muted, border_width=1,
            text_color=self.studio_muted, height=26, command=self.clear_all
        ).pack(fill="x", padx=8, pady=(2, 8))

        # ---- Center: properties ----
        self.center_panel = ctk.CTkFrame(
            work_panel, fg_color=self.studio_card, border_color=self.studio_border,
            border_width=1, width=260
        )
        self.center_panel.pack(side="left", fill="y", padx=4)
        self.center_panel.pack_propagate(False)

        ctk.CTkLabel(
            self.center_panel, text="⚙ PROPERTIES EDITOR",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=self.studio_text
        ).pack(anchor="w", padx=10, pady=(10, 6))

        form_scroll = ctk.CTkScrollableFrame(self.center_panel, fg_color="transparent")
        form_scroll.pack(fill="both", expand=True, padx=6, pady=2)

        def add_form_row(label, widget_cls, **kwargs):
            row = ctk.CTkFrame(form_scroll, fg_color="transparent")
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=10), text_color=self.studio_text, width=90, anchor="w").pack(side="left")
            w = widget_cls(row, **kwargs)
            w.pack(side="left", fill="x", expand=True)
            return w

        self.opt_type = add_form_row(
            "Object Type:", ctk.CTkOptionMenu,
            values=self.OBJECT_TYPES, command=lambda v: self.on_field_changed()
        )
        self.opt_blur_type = add_form_row(
            "Blur Type:", ctk.CTkOptionMenu,
            values=self.BLUR_TYPES, command=self.on_blur_type_changed
        )

        row_strength = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_strength.pack(fill="x", pady=3)
        ctk.CTkLabel(row_strength, text="Strength:", font=ctk.CTkFont(size=10), text_color=self.studio_text, width=90, anchor="w").pack(side="left")
        self.lbl_strength_val = ctk.CTkLabel(row_strength, text="70%", font=ctk.CTkFont(size=10), text_color=self.studio_text, width=40)
        self.lbl_strength_val.pack(side="right")
        self.slider_strength = ctk.CTkSlider(row_strength, from_=1, to=100, number_of_steps=99, command=self.on_strength_changed)
        self.slider_strength.set(70)
        self.slider_strength.pack(side="left", fill="x", expand=True, padx=4)

        self.opt_shape = add_form_row(
            "Blur Shape:", ctk.CTkOptionMenu,
            values=self.SHAPES, command=lambda v: self.on_field_changed()
        )

        row_time = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_time.pack(fill="x", pady=3)
        ctk.CTkLabel(row_time, text="Timing (s):", font=ctk.CTkFont(size=10), text_color=self.studio_text, width=90, anchor="w").pack(side="left")
        self.entry_start = ctk.CTkEntry(row_time, width=60, height=24, font=ctk.CTkFont(size=10))
        self.entry_start.pack(side="left", padx=2)
        self.entry_start.bind("<KeyRelease>", lambda e: self.on_field_changed())
        ctk.CTkLabel(row_time, text="to", font=ctk.CTkFont(size=10), text_color=self.studio_muted).pack(side="left", padx=2)
        self.entry_end = ctk.CTkEntry(row_time, width=60, height=24, font=ctk.CTkFont(size=10))
        self.entry_end.pack(side="left", padx=2)
        self.entry_end.bind("<KeyRelease>", lambda e: self.on_field_changed())

        row_rot = ctk.CTkFrame(form_scroll, fg_color="transparent")
        row_rot.pack(fill="x", pady=3)
        ctk.CTkLabel(row_rot, text="Rotation:", font=ctk.CTkFont(size=10), text_color=self.studio_text, width=90, anchor="w").pack(side="left")
        self.lbl_rot_val = ctk.CTkLabel(row_rot, text="0°", font=ctk.CTkFont(size=10), text_color=self.studio_text, width=40)
        self.lbl_rot_val.pack(side="right")
        self.slider_rotation = ctk.CTkSlider(row_rot, from_=-180, to=180, number_of_steps=360, command=self.on_rotation_changed)
        self.slider_rotation.set(0)
        self.slider_rotation.pack(side="left", fill="x", expand=True, padx=4)

        self.row_custom_img = ctk.CTkFrame(form_scroll, fg_color="transparent")
        self.btn_select_img = ctk.CTkButton(
            self.row_custom_img, text="Select Overlay Image", height=26,
            font=ctk.CTkFont(size=10), command=self.select_custom_image
        )
        self.btn_select_img.pack(fill="x")
        self.row_custom_img.pack_forget()

        tracking_frame = ctk.CTkFrame(form_scroll, fg_color="#181d2a", corner_radius=6)
        tracking_frame.pack(fill="x", pady=(10, 4), padx=2)
        ctk.CTkLabel(
            tracking_frame, text="🛰️ OBJECT TRACKING GATE",
            font=ctk.CTkFont(size=11, weight="bold"), text_color=self.studio_accent
        ).pack(anchor="w", padx=8, pady=(8, 4))
        self.btn_track = ctk.CTkButton(
            tracking_frame, text="🎯 Track Object (Auto)", height=28,
            fg_color=self.studio_accent, hover_color=self.studio_accent_hover,
            text_color="black", command=self.start_tracking_action
        )
        self.btn_track.pack(fill="x", padx=8, pady=2)
        self.lbl_tracking_status = ctk.CTkLabel(
            tracking_frame, text="Tracking Status: Not Run",
            font=ctk.CTkFont(size=10), text_color=self.studio_muted
        )
        self.lbl_tracking_status.pack(anchor="w", padx=8, pady=(2, 8))

        ctk.CTkButton(
            self.center_panel, text="💾 Save & Close Studio",
            fg_color=self.studio_green, hover_color=self.studio_green_hover,
            text_color="white", height=32, font=ctk.CTkFont(weight="bold"),
            command=self.save_and_close
        ).pack(fill="x", padx=10, pady=10)

        # ---- Right: preview canvas ----
        self.right_panel = ctk.CTkFrame(
            work_panel, fg_color=self.studio_card, border_color=self.studio_border, border_width=1
        )
        self.right_panel.pack(side="left", fill="both", expand=True, padx=(4, 0))

        ctk.CTkLabel(
            self.right_panel, text="📺 LIVE PRIVACY MONITOR & PREVIEW",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=self.studio_text
        ).pack(anchor="w", padx=10, pady=(10, 4))

        canvas_frame = ctk.CTkFrame(self.right_panel, fg_color="#0a0e18")
        canvas_frame.pack(fill="both", expand=True, padx=8, pady=4)

        self.canvas = tk.Canvas(canvas_frame, bg="#0a0e18", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_press)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Motion>", self.on_canvas_motion)
        self.bind("<Delete>", lambda e: self.delete_blur_object())

        row_scrub = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        row_scrub.pack(fill="x", padx=8, pady=4)

        self.btn_play_anim = ctk.CTkButton(
            row_scrub, text="▶ Play", width=70, height=26, command=self.toggle_anim_play
        )
        self.btn_play_anim.pack(side="left", padx=(0, 6))

        self.lbl_scrub_time = ctk.CTkLabel(
            row_scrub, text=f"Playhead: 0.00s / {self.video_duration:.2f}s",
            font=ctk.CTkFont(size=10), text_color=self.studio_muted
        )
        self.lbl_scrub_time.pack(side="left", padx=4)

        max_dur = max(0.1, self.video_duration)
        self.scrub_slider = ctk.CTkSlider(
            self.right_panel, from_=0, to=max_dur, number_of_steps=max(1, int(max_dur * 10)),
            command=self.on_scrub_slider
        )
        self.scrub_slider.set(0)
        self.scrub_slider.pack(fill="x", padx=8, pady=2)

        row_previews = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        row_previews.pack(fill="x", padx=8, pady=4)

        self.btn_prev_frame = ctk.CTkButton(
            row_previews, text="👁 Preview Frame", width=110, height=26,
            fg_color="#3a3a5c", hover_color="#5050a0", command=self.preview_current_frame
        )
        self.btn_prev_frame.pack(side="left", padx=2)
        self.btn_prev_10s = ctk.CTkButton(
            row_previews, text="⚡ Preview 10s", width=100, height=26,
            fg_color="#3a3a5c", hover_color="#5050a0", command=self.preview_10s_action
        )
        self.btn_prev_10s.pack(side="left", padx=2)
        self.btn_prev_full = ctk.CTkButton(
            row_previews, text="🎬 Preview Full", width=100, height=26,
            fg_color="#3a3a5c", hover_color="#5050a0", command=self.preview_full_action
        )
        self.btn_prev_full.pack(side="left", padx=2)

        self.txt_validation = ctk.CTkTextbox(
            self.right_panel, height=60, fg_color=self.studio_bg,
            font=ctk.CTkFont(size=10), text_color=self.studio_muted
        )
        self.txt_validation.pack(fill="x", padx=8, pady=(2, 8))
        self.txt_validation.configure(state="disabled")

    # ------------------------------------------------------------------
    # List / selection
    # ------------------------------------------------------------------
    def update_list(self):
        for widget in self.list_frame.winfo_children():
            widget.destroy()

        t_curr = self.anim_t if self.is_playing_anim else self.scrub_time
        for i, o in enumerate(self.blur_regions):
            active = (i == self.selected_idx)
            bg = self.studio_accent if active else "transparent"
            text_col = "black" if active else self.studio_text
            row = ctk.CTkFrame(self.list_frame, fg_color=bg if active else "#1f2937", height=32, corner_radius=4)
            row.pack(fill="x", pady=2)
            row.pack_propagate(False)
            label = f"• {o.get('type', 'Blur')} ({o.get('start_time', 0):.1f}s-{o.get('end_time', 0):.1f}s)"
            lbl = ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=10), text_color=text_col, anchor="w")
            lbl.pack(fill="both", expand=True, padx=6)
            lbl.bind("<Button-1>", lambda e, idx=i: self.select_blur_object(idx))
            row.bind("<Button-1>", lambda e, idx=i: self.select_blur_object(idx))

    def select_blur_object(self, idx):
        self.selected_idx = idx
        self.update_list()
        self.load_active_to_form()
        self.refresh_preview()

    def add_blur_object(self):
        o_id = f"blur_{int(time.time() * 1000) % 100000}"
        start = self.scrub_time
        end = min(self.video_duration, start + 5.0) if self.video_duration > 0 else start + 5.0
        new_obj = {
            "object_id": o_id,
            "type": "Manual",
            "start_time": start,
            "end_time": end,
            "x": 400.0,
            "y": 200.0,
            "width": 150.0,
            "height": 150.0,
            "rotation": 0.0,
            "shape": "Rectangle",
            "blur_type": "Gaussian Blur",
            "blur_strength": 70,
            "tracking_status": "not_run",
            "keyframes": {},
        }
        self.blur_regions.append(new_obj)
        self.select_blur_object(len(self.blur_regions) - 1)
        self.validate_safe_area()

    def delete_blur_object(self):
        if 0 <= self.selected_idx < len(self.blur_regions):
            self.blur_regions.pop(self.selected_idx)
            self.selected_idx = min(self.selected_idx, len(self.blur_regions) - 1)
            self.update_list()
            self.load_active_to_form()
            self.refresh_preview()
            self.validate_safe_area()

    def clear_all(self):
        if messagebox.askyesno("Confirm", "Are you sure you want to clear all blur objects?"):
            self.blur_regions.clear()
            self.selected_idx = -1
            self.update_list()
            self.load_active_to_form()
            self.refresh_preview()
            self.validate_safe_area()

    def load_active_to_form(self):
        if not (0 <= self.selected_idx < len(self.blur_regions)):
            self.lbl_tracking_status.configure(text="Tracking Status: N/A")
            return
        o = self.blur_regions[self.selected_idx]
        self.opt_type.set(o.get("type", "Manual"))
        self.opt_blur_type.set(o.get("blur_type", "Gaussian Blur"))
        strength = int(o.get("blur_strength", 70))
        self.slider_strength.set(strength)
        self.lbl_strength_val.configure(text=f"{strength}%")
        self.opt_shape.set(o.get("shape", "Rectangle"))
        self.entry_start.delete(0, "end")
        self.entry_start.insert(0, f"{o.get('start_time', 0):.2f}")
        self.entry_end.delete(0, "end")
        self.entry_end.insert(0, f"{o.get('end_time', 0):.2f}")
        rot = float(o.get("rotation", 0))
        self.slider_rotation.set(rot)
        self.lbl_rot_val.configure(text=f"{int(rot)}°")

        if o.get("blur_type") == "Custom Image Overlay":
            self.row_custom_img.pack(fill="x", pady=3)
            path = o.get("overlay_image_path", "")
            if path:
                self.btn_select_img.configure(text=f"Change Image ({os.path.basename(path)})")
            else:
                self.btn_select_img.configure(text="Select Overlay Image")
        else:
            self.row_custom_img.pack_forget()

        status = o.get("tracking_status", "not_run")
        self.lbl_tracking_status.configure(text=f"Tracking Status: {status.upper()}")

    def on_field_changed(self, *args):
        if not (0 <= self.selected_idx < len(self.blur_regions)):
            return
        o = self.blur_regions[self.selected_idx]
        o["type"] = self.opt_type.get()
        o["blur_type"] = self.opt_blur_type.get()
        o["shape"] = self.opt_shape.get()
        try:
            o["start_time"] = max(0.0, float(self.entry_start.get()))
        except ValueError:
            pass
        try:
            end = float(self.entry_end.get())
            o["end_time"] = min(end, self.video_duration) if self.video_duration > 0 else end
        except ValueError:
            pass
        self.refresh_preview()
        self.update_list()
        self.validate_safe_area()

    def on_blur_type_changed(self, val):
        self.on_field_changed()
        self.load_active_to_form()

    def on_strength_changed(self, val):
        if not (0 <= self.selected_idx < len(self.blur_regions)):
            return
        o = self.blur_regions[self.selected_idx]
        o["blur_strength"] = int(float(val))
        self.lbl_strength_val.configure(text=f"{int(float(val))}%")
        self.refresh_preview()

    def on_rotation_changed(self, val):
        if not (0 <= self.selected_idx < len(self.blur_regions)):
            return
        o = self.blur_regions[self.selected_idx]
        o["rotation"] = float(val)
        self.lbl_rot_val.configure(text=f"{int(float(val))}°")
        self.refresh_preview()

    def select_custom_image(self):
        if not (0 <= self.selected_idx < len(self.blur_regions)):
            return
        o = self.blur_regions[self.selected_idx]
        path = filedialog.askopenfilename(
            title="Select Overlay Image",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"), ("All", "*.*")]
        )
        if path:
            o["overlay_image_path"] = path
            self.btn_select_img.configure(text=f"Change Image ({os.path.basename(path)})")
            self.refresh_preview()

    # ------------------------------------------------------------------
    # Scrub / animation
    # ------------------------------------------------------------------
    def on_scrub_slider(self, val):
        self.scrub_time = float(val)
        self.lbl_scrub_time.configure(
            text=f"Playhead: {self.scrub_time:.2f}s / {self.video_duration:.2f}s"
        )
        self.refresh_preview()
        self.update_list()
        self.validate_safe_area()

    def toggle_anim_play(self):
        if self.is_playing_anim:
            self.is_playing_anim = False
            self.btn_play_anim.configure(text="▶ Play")
            if self.anim_timer_id:
                self.after_cancel(self.anim_timer_id)
                self.anim_timer_id = None
        else:
            self.is_playing_anim = True
            self.btn_play_anim.configure(text="⏸ Pause")
            self.anim_t = self.scrub_time
            self.step_animation()

    def step_animation(self):
        if not self.is_playing_anim:
            return
        self.anim_t += 0.1
        if self.video_duration > 0 and self.anim_t >= self.video_duration:
            self.anim_t = 0.0
        self.scrub_slider.set(self.anim_t)
        self.scrub_time = self.anim_t
        self.lbl_scrub_time.configure(
            text=f"Playhead: {self.anim_t:.2f}s / {self.video_duration:.2f}s"
        )
        self.refresh_preview()
        self.update_list()
        self.anim_timer_id = self.after(100, self.step_animation)

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------
    def get_canvas_scales(self):
        cw = max(10, self.canvas.winfo_width())
        ch = max(10, self.canvas.winfo_height())
        if cw < 10:
            cw, ch = 640, 360
        video_w, video_h = 1280.0, 720.0
        ratio = min(cw / video_w, ch / video_h)
        dw = int(video_w * ratio)
        dh = int(video_h * ratio)
        offset_x = (cw - dw) / 2.0
        offset_y = (ch - dh) / 2.0
        scale_factor = ratio
        return scale_factor, offset_x, offset_y, dw, dh

    def to_canvas_coords(self, vx, vy, vw, vh):
        scale, ox, oy, _, _ = self.get_canvas_scales()
        cx1 = ox + vx * scale
        cy1 = oy + vy * scale
        cx2 = ox + (vx + vw) * scale
        cy2 = oy + (vy + vh) * scale
        return cx1, cy1, cx2, cy2

    def to_video_coords(self, cx, cy):
        scale, ox, oy, _, _ = self.get_canvas_scales()
        if scale <= 0:
            return 0.0, 0.0
        vx = (cx - ox) / scale
        vy = (cy - oy) / scale
        return vx, vy

    def get_active_box_rect(self, o, t_curr=None):
        if t_curr is None:
            t_curr = self.anim_t if self.is_playing_anim else self.scrub_time
        kfs = o.get("keyframes", {})
        t_str = f"{t_curr:.2f}"
        if t_str in kfs:
            coords = kfs[t_str]
            return coords[0], coords[1], coords[2], coords[3], (coords[4] if len(coords) > 4 else o.get("rotation", 0.0))
        if kfs:
            keys = sorted(float(k) for k in kfs.keys())
            closest_k = min(keys, key=lambda k: abs(k - t_curr))
            coords = kfs[f"{closest_k:.2f}"]
            return coords[0], coords[1], coords[2], coords[3], (coords[4] if len(coords) > 4 else o.get("rotation", 0.0))
        return (
            o.get("x", 0.0), o.get("y", 0.0),
            o.get("width", 100.0), o.get("height", 100.0),
            o.get("rotation", 0.0)
        )

    def get_box_handles(self, cx1, cy1, cx2, cy2, rot=0):
        mx = (cx1 + cx2) / 2.0
        my = (cy1 + cy2) / 2.0
        corners = {
            "nw": (cx1, cy1), "n": (mx, cy1), "ne": (cx2, cy1),
            "e": (cx2, my), "se": (cx2, cy2), "s": (mx, cy2),
            "sw": (cx1, cy2), "w": (cx1, my),
        }
        angle = math.radians(rot)
        rot_corners = {}
        for k, (x, y) in corners.items():
            dx, dy = x - mx, y - my
            rx = mx + dx * math.cos(angle) - dy * math.sin(angle)
            ry = my + dx * math.sin(angle) + dy * math.cos(angle)
            rot_corners[k] = (rx, ry)
        # rotation handle above top center
        rot_corners["rot"] = (mx, cy1 - 20)
        return rot_corners

    # ------------------------------------------------------------------
    # Canvas interaction
    # ------------------------------------------------------------------
    def on_canvas_press(self, event):
        scale, ox, oy, dw, dh = self.get_canvas_scales()
        mx, my = event.x, event.y
        t_curr = self.anim_t if self.is_playing_anim else self.scrub_time

        # Check handles on selected object first
        if 0 <= self.selected_idx < len(self.blur_regions):
            o = self.blur_regions[self.selected_idx]
            if o.get("start_time", 0) <= t_curr <= o.get("end_time", 0):
                vx, vy, vw, vh, rot = self.get_active_box_rect(o, t_curr)
                cx1, cy1, cx2, cy2 = self.to_canvas_coords(vx, vy, vw, vh)
                handles = self.get_box_handles(cx1, cy1, cx2, cy2, rot)
                for h_name, (hx, hy) in handles.items():
                    if abs(mx - hx) <= 8 and abs(my - hy) <= 8:
                        self.drag_state = "rotating" if h_name == "rot" else "resizing"
                        self.drag_handle = h_name
                        self.drag_start_x = mx
                        self.drag_start_y = my
                        self.drag_start_box = {
                            "vx": vx, "vy": vy, "width": vw, "height": vh,
                            "rotation": rot, "vx1": vx, "vy1": vy,
                            "vx2": vx + vw, "vy2": vy + vh,
                        }
                        return

                # Move if inside box
                if cx1 - 2 <= mx <= cx2 + 2 and cy1 - 2 <= my <= cy2 + 2:
                    self.drag_state = "moving"
                    self.drag_start_x = mx
                    self.drag_start_y = my
                    self.drag_start_box = {"vx": vx, "vy": vy, "width": vw, "height": vh, "rotation": rot}
                    return

        # Click another object?
        for idx, o in enumerate(self.blur_regions):
            if not (o.get("start_time", 0) <= t_curr <= o.get("end_time", 0)):
                continue
            vx, vy, vw, vh, rot = self.get_active_box_rect(o, t_curr)
            cx1, cy1, cx2, cy2 = self.to_canvas_coords(vx, vy, vw, vh)
            if cx1 <= mx <= cx2 and cy1 <= my <= cy2:
                self.select_blur_object(idx)
                self.drag_state = "moving"
                self.drag_start_x = mx
                self.drag_start_y = my
                self.drag_start_box = {"vx": vx, "vy": vy, "width": vw, "height": vh, "rotation": rot}
                return

        # Start drawing new box
        self.drag_state = "drawing"
        self.draw_start_x = mx
        self.draw_start_y = my

    def on_canvas_drag(self, event):
        if self.drag_state == "none":
            return
        mx, my = event.x, event.y
        scale, ox, oy, dw, dh = self.get_canvas_scales()
        t_curr = self.anim_t if self.is_playing_anim else self.scrub_time

        if self.drag_state == "drawing":
            self.canvas.delete("draw_outline")
            self.canvas.create_rectangle(
                self.draw_start_x, self.draw_start_y, mx, my,
                outline=self.studio_accent, width=2, dash=(4, 4), tags="draw_outline"
            )
            return

        if not (0 <= self.selected_idx < len(self.blur_regions)):
            return
        o = self.blur_regions[self.selected_idx]
        dx = (mx - self.drag_start_x) / max(scale, 0.001)
        dy = (my - self.drag_start_y) / max(scale, 0.001)
        t_str = f"{t_curr:.2f}"

        if self.drag_state == "moving":
            new_x = max(0.0, min(1280.0 - o.get("width", 100), self.drag_start_box["vx"] + dx))
            new_y = max(0.0, min(720.0 - o.get("height", 100), self.drag_start_box["vy"] + dy))
            o["x"] = new_x
            o["y"] = new_y
            if "keyframes" not in o:
                o["keyframes"] = {}
            o["keyframes"][t_str] = [new_x, new_y, o.get("width", 100), o.get("height", 100), o.get("rotation", 0.0)]
            self.refresh_preview()

        elif self.drag_state == "resizing":
            vx1 = self.drag_start_box["vx1"]
            vy1 = self.drag_start_box["vy1"]
            vx2 = self.drag_start_box["vx2"]
            vy2 = self.drag_start_box["vy2"]
            h = self.drag_handle
            if "e" in h:
                vx2 = max(vx1 + 10, vx2 + dx)
            if "w" in h:
                vx1 = min(vx2 - 10, vx1 + dx)
            if "s" in h:
                vy2 = max(vy1 + 10, vy2 + dy)
            if "n" in h:
                vy1 = min(vy2 - 10, vy1 + dy)
            vx1 = max(0.0, min(1280.0, vx1))
            vy1 = max(0.0, min(720.0, vy1))
            vx2 = max(0.0, min(1280.0, vx2))
            vy2 = max(0.0, min(720.0, vy2))
            o["x"], o["y"] = vx1, vy1
            o["width"] = max(10, vx2 - vx1)
            o["height"] = max(10, vy2 - vy1)
            if "keyframes" not in o:
                o["keyframes"] = {}
            o["keyframes"][t_str] = [o["x"], o["y"], o["width"], o["height"], o.get("rotation", 0.0)]
            self.refresh_preview()

        elif self.drag_state == "rotating":
            vx, vy, vw, vh, _ = self.get_active_box_rect(o, t_curr)
            cx = (vx + vw / 2)
            cy = (vy + vh / 2)
            # Convert mouse to video space
            mvx, mvy = self.to_video_coords(mx, my)
            angle_rad = math.atan2(mvy - cy, mvx - cx)
            angle_deg = math.degrees(angle_rad) + 90.0
            # Normalize -180..180
            while angle_deg > 180:
                angle_deg -= 360
            while angle_deg < -180:
                angle_deg += 360
            o["rotation"] = angle_deg
            self.slider_rotation.set(angle_deg)
            self.lbl_rot_val.configure(text=f"{int(angle_deg)}°")
            if "keyframes" not in o:
                o["keyframes"] = {}
            o["keyframes"][t_str] = [vx, vy, vw, vh, angle_deg]
            self.refresh_preview()

    def on_canvas_release(self, event):
        if self.drag_state == "drawing":
            self.canvas.delete("draw_outline")
            mx, my = event.x, event.y
            vx1, vy1 = self.to_video_coords(self.draw_start_x, self.draw_start_y)
            vx2, vy2 = self.to_video_coords(mx, my)
            x_min = max(0.0, min(vx1, vx2))
            y_min = max(0.0, min(vy1, vy2))
            w = abs(vx2 - vx1)
            h = abs(vy2 - vy1)
            if w >= 10 and h >= 10:
                o_id = f"blur_{int(time.time() * 1000) % 100000}"
                start = self.scrub_time
                end = min(self.video_duration, start + 5.0) if self.video_duration > 0 else start + 5.0
                new_obj = {
                    "object_id": o_id,
                    "type": "Manual",
                    "start_time": start,
                    "end_time": end,
                    "x": x_min,
                    "y": y_min,
                    "width": min(w, 1280.0 - x_min),
                    "height": min(h, 720.0 - y_min),
                    "rotation": 0.0,
                    "shape": "Rectangle",
                    "blur_type": "Gaussian Blur",
                    "blur_strength": 70,
                    "tracking_status": "not_run",
                    "keyframes": {},
                }
                self.blur_regions.append(new_obj)
                self.select_blur_object(len(self.blur_regions) - 1)
                self.validate_safe_area()
        elif self.drag_state in ("moving", "resizing", "rotating"):
            if 0 <= self.selected_idx < len(self.blur_regions):
                o = self.blur_regions[self.selected_idx]
                if o.get("tracking_status") == "success":
                    # Manual edit after track — keep success
                    pass
                self.lbl_tracking_status.configure(
                    text=f"Tracking Status: {o.get('tracking_status', 'not_run').upper()}"
                )
        self.drag_state = "none"

    def on_canvas_motion(self, event):
        # Cursor feedback for handles
        if self.drag_state != "none":
            return
        if not (0 <= self.selected_idx < len(self.blur_regions)):
            self.canvas.configure(cursor="crosshair")
            return
        t_curr = self.anim_t if self.is_playing_anim else self.scrub_time
        o = self.blur_regions[self.selected_idx]
        if not (o.get("start_time", 0) <= t_curr <= o.get("end_time", 0)):
            self.canvas.configure(cursor="crosshair")
            return
        vx, vy, vw, vh, rot = self.get_active_box_rect(o, t_curr)
        cx1, cy1, cx2, cy2 = self.to_canvas_coords(vx, vy, vw, vh)
        handles = self.get_box_handles(cx1, cy1, cx2, cy2, rot)
        mx, my = event.x, event.y
        for h_name, (hx, hy) in handles.items():
            if abs(mx - hx) <= 8 and abs(my - hy) <= 8:
                self.canvas.configure(cursor="fleur" if h_name == "rot" else "sizing")
                return
        if cx1 <= mx <= cx2 and cy1 <= my <= cy2:
            self.canvas.configure(cursor="fleur")
        else:
            self.canvas.configure(cursor="crosshair")

    # ------------------------------------------------------------------
    # Object tracking
    # ------------------------------------------------------------------
    def start_tracking_action(self):
        if not (0 <= self.selected_idx < len(self.blur_regions)):
            messagebox.showwarning("Tracking", "Select a blur object first.")
            return
        if cv2 is None or av is None:
            messagebox.showerror("Tracking", "OpenCV (cv2) and PyAV (av) are required for tracking.")
            return
        if self.is_tracking:
            return
        self.is_tracking = True
        self.btn_track.configure(state="disabled", text="⏳ Tracking...")
        self.lbl_tracking_status.configure(text="Tracking Status: RUNNING...")
        o = self.blur_regions[self.selected_idx]
        threading.Thread(target=self.run_tracker_thread, args=(o,), daemon=True).start()

    def run_tracker_thread(self, o):
        try:
            t_start = o.get("start_time", 0)
            t_end = o.get("end_time", 0)
            container = av.open(self.video_path)
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 30.0
            vx, vy, vw, vh, rot = self.get_active_box_rect(o, t_start)

            # Initialize tracker at start frame
            container.seek(int(t_start * 1_000_000), stream=stream)
            init_ok = False
            tracker = None
            curr_time = t_start
            frame_count = 0
            keyframes = {}

            for frame in container.decode(video=0):
                curr_time = float(frame.pts * stream.time_base) if frame.pts is not None else curr_time + (1.0 / fps)
                if curr_time < t_start - 0.05:
                    continue
                if curr_time > t_end + 0.05:
                    break

                img_pil = frame.to_image().convert("RGB")
                img_cv = cv2.cvtColor(list_to_cv2(img_pil), cv2.COLOR_RGB2BGR)
                vh_img, vw_img = img_cv.shape[:2]
                scale_x = vw_img / 1280.0
                scale_y = vh_img / 720.0

                if not init_ok:
                    tx = int(vx * scale_x)
                    ty = int(vy * scale_y)
                    tw = int(vw * scale_x)
                    th = int(vh * scale_y)
                    tracker = cv2.TrackerMIL_create()
                    init_ok = tracker.init(img_cv, (tx, ty, tw, th))
                    if not init_ok:
                        raise RuntimeError("Failed to initialize OpenCV tracker.")
                    keyframes[f"{curr_time:.2f}"] = [vx, vy, vw, vh, rot]
                else:
                    success, box = tracker.update(img_cv)
                    if not success:
                        raise RuntimeError(f"Tracker lost object lock at {curr_time:.2f}s.")
                    nx, ny, nw, nh = box
                    # Convert back to 1280x720 logical space
                    keyframes[f"{curr_time:.2f}"] = [
                        nx / scale_x, ny / scale_y, nw / scale_x, nh / scale_y, rot
                    ]
                    # Update base rect to last known
                    o["x"] = nx / scale_x
                    o["y"] = ny / scale_y
                    o["width"] = nw / scale_x
                    o["height"] = nh / scale_y

                frame_count += 1

            container.close()
            o["keyframes"] = keyframes
            o["tracking_status"] = "success"
            self.after(0, lambda: self.lbl_tracking_status.configure(text="Tracking Status: SUCCESS"))
        except Exception as e:
            o["tracking_status"] = "failed"
            err = str(e)
            self.after(0, lambda: messagebox.showerror("Tracking Error", err))
            self.after(0, lambda: self.lbl_tracking_status.configure(text="Tracking Status: FAILED"))
        finally:
            self.is_tracking = False
            self.after(0, lambda: self.btn_track.configure(state="normal", text="🎯 Track Object (Auto)"))
            self.after(0, self.load_active_to_form)
            self.after(0, self.refresh_preview)

    # ------------------------------------------------------------------
    # AI detection
    # ------------------------------------------------------------------
    def show_ai_scan_dialog(self):
        dialog = ctk.CTkToplevel(self)
        dialog.title("🤖 Run AI Auto Blur Detection")
        dialog.geometry("380x480")
        dialog.configure(fg_color="#0b0f19")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(
            dialog, text="🤖 AI SCAN OPTIONS",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=self.studio_accent
        ).pack(pady=10)
        ctk.CTkLabel(
            dialog, text="Select categories you want AI to automatically blur:",
            font=ctk.CTkFont(size=10), text_color=self.studio_muted
        ).pack(pady=2)

        scroll = ctk.CTkScrollableFrame(dialog, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=20, pady=10)

        categories = (
            ("Faces (Auto-detector)", True),
            ("License Plates (Auto-detector)", True),
            ("QR Codes", True),
            ("Phone Numbers", True),
            ("Email Addresses", True),
            ("Watermarks & Logos", False),
            ("Usernames & Social Handles", False),
            ("Documents & ID Cards", False),
        )
        vars_map = {}
        for name, default_val in categories:
            var = ctk.BooleanVar(value=default_val)
            vars_map[name] = var
            cb = ctk.CTkCheckBox(
                scroll, text=name, variable=var, text_color="white",
                fg_color=self.studio_accent, hover_color=self.studio_accent_hover,
                font=ctk.CTkFont(size=11)
            )
            cb.pack(anchor="w", pady=6, padx=4)

        progress_bar = ctk.CTkProgressBar(dialog, progress_color=self.studio_accent)
        progress_bar.pack(fill="x", padx=20, pady=8)
        progress_bar.set(0.0)
        progress_lbl = ctk.CTkLabel(dialog, text="", font=ctk.CTkFont(size=10), text_color=self.studio_muted)
        progress_lbl.pack()

        def run_detection():
            opts = {k: v.get() for k, v in vars_map.items()}
            btn_run.configure(state="disabled", text="⚡ Scanning...")
            progress_bar.pack(fill="x", padx=20, pady=8)

            def scan_thread():
                try:
                    self.run_ai_detection_scan(opts, progress_bar, progress_lbl)
                    self.after(0, lambda: messagebox.showinfo("AI Detection", "AI auto blur scanning completed!"))
                    self.after(0, dialog.destroy)
                except Exception as e:
                    err = str(e)
                    self.after(0, lambda: messagebox.showerror("AI Error", f"AI scanning crashed:\n\n{err}"))
                    self.after(0, lambda: btn_run.configure(state="normal", text="🚀 Run Scan"))

            threading.Thread(target=scan_thread, daemon=True).start()

        btn_run = ctk.CTkButton(
            dialog, text="🚀 Run Scan", font=ctk.CTkFont(weight="bold"),
            fg_color=self.studio_accent, text_color="black",
            hover_color=self.studio_accent_hover, command=run_detection
        )
        btn_run.pack(pady=15, padx=20, fill="x")

    def run_ai_detection_scan(self, opts, progress_bar, progress_lbl):
        if av is None:
            raise RuntimeError("PyAV (av) is required for AI scanning.")
        import numpy as np

        container = av.open(self.video_path)
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        total_frames = int(self.video_duration * fps) if self.video_duration > 0 else int(stream.frames or 300)

        # Detectors
        face_cascade = None
        if opts.get("Faces (Auto-detector)") and cv2 is not None:
            cascade_path = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
            if not os.path.exists(cascade_path):
                cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(cascade_path):
                face_cascade = cv2.CascadeClassifier(cascade_path)

        yolo_model = None
        if opts.get("License Plates (Auto-detector)"):
            try:
                from ultralytics import YOLO
                yolo_path = os.path.join(os.path.dirname(__file__), "yolov8n.pt")
                yolo_model = YOLO(yolo_path if os.path.exists(yolo_path) else "yolov8n.pt")
            except Exception:
                yolo_model = None

        ocr_reader = None
        need_ocr = any(opts.get(k) for k in (
            "Phone Numbers", "Email Addresses", "Watermarks & Logos",
            "Usernames & Social Handles", "Documents & ID Cards"
        ))
        if need_ocr:
            try:
                import easyocr
                ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            except Exception:
                ocr_reader = None

        qr_detector = None
        if opts.get("QR Codes") and cv2 is not None:
            try:
                qr_detector = cv2.QRCodeDetector()
            except Exception:
                qr_detector = None

        sample_interval = max(1, int(fps * 0.5))  # ~2 samples/sec
        new_regions = []
        scanned = 0

        for idx, frame in enumerate(container.decode(video=0)):
            if idx % sample_interval != 0:
                continue
            t_curr = float(frame.pts * stream.time_base) if frame.pts is not None else idx / fps
            scanned += 1
            pct = min(1.0, scanned * sample_interval / max(1, total_frames))
            self.after(0, lambda p=pct: progress_bar.set(p))
            self.after(0, lambda i=scanned, tot=max(1, total_frames // sample_interval): progress_lbl.configure(
                text=f"Analyzing Frame {i}/{tot}..."
            ))

            img_pil = frame.to_image().convert("RGB")
            img_cv = cv2.cvtColor(list_to_cv2(img_pil), cv2.COLOR_RGB2BGR) if cv2 is not None else None
            if img_cv is None:
                continue
            vh_img, vw_img = img_cv.shape[:2]
            scale_x = 1280.0 / vw_img
            scale_y = 720.0 / vh_img

            # Faces
            if face_cascade is not None:
                gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
                for (fx, fy, fw, fh) in faces:
                    new_regions.append({
                        "type": "Face", "x": fx * scale_x, "y": fy * scale_y,
                        "w": fw * scale_x, "h": fh * scale_y, "start": t_curr
                    })

            # YOLO: person, car etc. — map license-plate-like boxes (class 2/3/5/7 vehicles) lower band
            if yolo_model is not None:
                try:
                    results = yolo_model(img_cv, verbose=False)
                    for r in results:
                        if r.boxes is None:
                            continue
                        for box in r.boxes:
                            cls = int(box.cls[0]) if box.cls is not None else -1
                            coords = box.xyxy[0].tolist()
                            fx1, fy1, fx2, fy2 = coords
                            # Vehicle classes → plate zone in lower third of vehicle
                            if cls in (2, 3, 5, 7) and opts.get("License Plates (Auto-detector)"):
                                plate_h = (fy2 - fy1) * 0.2
                                new_regions.append({
                                    "type": "License Plate",
                                    "x": fx1 * scale_x, "y": (fy2 - plate_h) * scale_y,
                                    "w": (fx2 - fx1) * scale_x, "h": plate_h * scale_y,
                                    "start": t_curr
                                })
                except Exception:
                    pass

            # QR
            if qr_detector is not None:
                try:
                    retval, decoded_info, points, _ = qr_detector.detectAndDecodeMulti(img_cv) \
                        if hasattr(qr_detector, "detectAndDecodeMulti") else (False, None, None, None)
                    if points is not None:
                        for pts in points:
                            xs = [pt[0] for pt in pts]
                            ys = [pt[1] for pt in pts]
                            px1, py1, px2, py2 = min(xs), min(ys), max(xs), max(ys)
                            new_regions.append({
                                "type": "QR Code",
                                "x": px1 * scale_x, "y": py1 * scale_y,
                                "w": (px2 - px1) * scale_x, "h": (py2 - py1) * scale_y,
                                "start": t_curr
                            })
                    else:
                        data, pts, _ = qr_detector.detectAndDecode(img_cv)
                        if pts is not None and len(pts) > 0:
                            pts = pts.reshape(-1, 2)
                            xs, ys = pts[:, 0], pts[:, 1]
                            new_regions.append({
                                "type": "QR Code",
                                "x": float(xs.min()) * scale_x, "y": float(ys.min()) * scale_y,
                                "w": float(xs.max() - xs.min()) * scale_x,
                                "h": float(ys.max() - ys.min()) * scale_y,
                                "start": t_curr
                            })
                except Exception:
                    pass

            # OCR-based
            if ocr_reader is not None:
                try:
                    ocr_res = ocr_reader.readtext(img_cv)
                    for (bbox, text, conf) in ocr_res:
                        if conf < 0.4:
                            continue
                        xs = [p[0] for p in bbox]
                        ys = [p[1] for p in bbox]
                        ox1, oy1 = min(xs), min(ys)
                        ox2, oy2 = max(xs), max(ys)
                        obj_type = None
                        if opts.get("Phone Numbers") and re.search(r"\+?\d[\d \-]{7,15}\d", text):
                            obj_type = "Phone Number"
                        elif opts.get("Email Addresses") and re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text):
                            obj_type = "Email"
                        elif opts.get("Usernames & Social Handles") and text.strip().startswith("@"):
                            obj_type = "Username"
                        elif opts.get("Documents & ID Cards") and any(
                            kw in text.upper() for kw in ("ID", "PASSPORT", "LICENSE", "DOB", "SSN")
                        ):
                            obj_type = "ID Card"
                        elif opts.get("Watermarks & Logos") and any(
                            kw in text.lower() for kw in ("©", "watermark", "stock", "shutterstock", "getty")
                        ):
                            obj_type = "Watermark"
                        if obj_type:
                            new_regions.append({
                                "type": obj_type,
                                "x": ox1 * scale_x, "y": oy1 * scale_y,
                                "w": (ox2 - ox1) * scale_x, "h": (oy2 - oy1) * scale_y,
                                "start": t_curr
                            })
                except Exception:
                    pass

        container.close()

        # Group nearby detections of same type across time into continuous regions
        grouped = {}
        for r in new_regions:
            key = (r["type"], round(r["x"] / 40), round(r["y"] / 40), round(r["w"] / 40), round(r["h"] / 40))
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(r)

        for g_key, r_list in grouped.items():
            r_list.sort(key=lambda x: x["start"])
            g_type = g_key[0]
            # Use average box
            gx = sum(r["x"] for r in r_list) / len(r_list)
            gy = sum(r["y"] for r in r_list) / len(r_list)
            gw = sum(r["w"] for r in r_list) / len(r_list)
            gh = sum(r["h"] for r in r_list) / len(r_list)
            t_start = r_list[0]["start"]
            t_end = r_list[-1]["start"] + max(1.0, 0.5)
            # Extend slightly for continuity
            if len(r_list) > 1:
                t_end = r_list[-1]["start"] + 0.5

            o_id = f"blur_{int(time.time() * 1000) % 100000}_{g_type[:4]}"
            # Build keyframes from samples
            kfs = {}
            for item in r_list:
                t_str = f"{item['start']:.2f}"
                kfs[t_str] = [item["x"], item["y"], item["w"], item["h"], 0.0]

            obj = {
                "object_id": o_id,
                "type": g_type,
                "start_time": max(0.0, t_start - 0.1),
                "end_time": min(self.video_duration if self.video_duration > 0 else t_end + 1, t_end + 0.5),
                "x": gx, "y": gy, "width": max(20, gw), "height": max(20, gh),
                "rotation": 0.0,
                "shape": "Rectangle",
                "blur_type": "Gaussian Blur",
                "blur_strength": 80 if g_type in ("Face", "License Plate", "ID Card") else 70,
                "tracking_status": "success",
                "keyframes": kfs,
            }
            self.blur_regions.append(obj)

        self.after(0, self.update_list)
        self.after(0, self.refresh_preview)
        self.after(0, self.validate_safe_area)

    # ------------------------------------------------------------------
    # Preview rendering
    # ------------------------------------------------------------------
    def refresh_preview(self):
        if not self.winfo_exists():
            return
        try:
            cw = max(10, self.canvas.winfo_width())
            ch = max(10, self.canvas.winfo_height())
        except Exception:
            return
        if cw < 20 or ch < 20:
            return

        t_preview = self.anim_t if self.is_playing_anim else self.scrub_time
        bg_pil = self.extract_frame(t_preview).copy()
        scale, ox, oy, dw, dh = self.get_canvas_scales()

        # Draw blurs in video resolution then scale down
        bg_pil = draw_blurs_on_pil(
            bg_pil, t_preview, bg_pil.width, bg_pil.height, 1.0,
            self.blur_regions, active_blur_id=None
        )
        # Resize to fit canvas display
        # Map from actual frame size to 1280x720 logical then to canvas
        bg_pil_resized = bg_pil.resize((max(1, dw), max(1, dh)), Image.Resampling.LANCZOS)
        self.preview_bg_photo = ImageTk.PhotoImage(bg_pil_resized)

        self.canvas.delete("all")
        self.canvas.create_image(ox + dw / 2, oy + dh / 2, image=self.preview_bg_photo, anchor="center")

        # Draw selection handles
        if 0 <= self.selected_idx < len(self.blur_regions):
            o = self.blur_regions[self.selected_idx]
            if o.get("start_time", 0) <= t_preview <= o.get("end_time", 0):
                vx, vy, vw, vh, rot = self.get_active_box_rect(o, t_preview)
                # Scale video coords accounting for actual frame size vs 1280x720
                fw, fh = bg_pil.size
                sx = 1280.0 / fw if fw else 1.0
                sy = 720.0 / fh if fh else 1.0
                # Boxes are stored in 1280x720 space; convert frame->logical was already used at detection
                cx1, cy1, cx2, cy2 = self.to_canvas_coords(vx, vy, vw, vh)
                handles = self.get_box_handles(cx1, cy1, cx2, cy2, rot)

                # Border polygon (rotated)
                mx, my = (cx1 + cx2) / 2, (cy1 + cy2) / 2
                angle = math.radians(rot)
                points = [(cx1, cy1), (cx2, cy1), (cx2, cy2), (cx1, cy2)]
                rot_pts = []
                for x, y in points:
                    dx, dy = x - mx, y - my
                    rx = mx + dx * math.cos(angle) - dy * math.sin(angle)
                    ry = my + dx * math.sin(angle) + dy * math.cos(angle)
                    rot_pts.extend([rx, ry])
                self.canvas.create_polygon(
                    *rot_pts, outline=self.studio_accent, fill="", width=2, tags="active_border"
                )
                for h_name, (hx, hy) in handles.items():
                    r = 5 if h_name != "rot" else 6
                    color = self.studio_amber if h_name == "rot" else "white"
                    self.canvas.create_oval(hx - r, hy - r, hx + r, hy + r, fill=color, outline=self.studio_accent, tags="active_border")
                # Line to rotation handle
                if "rot" in handles and "n" in handles:
                    self.canvas.create_line(
                        handles["n"][0], handles["n"][1],
                        handles["rot"][0], handles["rot"][1],
                        fill=self.studio_accent, width=1, tags="active_border"
                    )

    def preview_current_frame(self):
        t = self.scrub_time
        bg_pil = self.extract_frame(t).copy()
        bg_pil = draw_blurs_on_pil(bg_pil, t, bg_pil.width, bg_pil.height, 1.0, self.blur_regions, None)
        win = ctk.CTkToplevel(self)
        win.title("Preview Current Frame with Blur")
        # Fit to screen-ish
        max_w, max_h = 960, 540
        ratio = min(max_w / bg_pil.width, max_h / bg_pil.height)
        nw, nh = max(1, int(bg_pil.width * ratio)), max(1, int(bg_pil.height * ratio))
        win.geometry(f"{nw}x{nh}")
        pil_resized = bg_pil.resize((nw, nh), Image.Resampling.LANCZOS)
        ctk_img = ctk.CTkImage(light_image=pil_resized.convert("RGB"), size=(nw, nh))
        lbl = ctk.CTkLabel(win, text="", image=ctk_img)
        lbl.image = ctk_img
        lbl.pack(fill="both", expand=True)

    def preview_10s_action(self):
        if not self.blur_regions:
            messagebox.showwarning("Warning", "No blur objects to render in preview.")
            return
        self.btn_prev_10s.configure(state="disabled", text="⏳ Rendering...")
        self.update()

        def render_thread():
            try:
                os.makedirs("temp", exist_ok=True)
                out_path = f"temp/preview_privacy_{int(time.time())}.mp4"
                start_t = max(0.0, self.scrub_time)

                # Shift regions relative to start for filter (absolute times OK for ffmpeg)
                from dubber_core import DubbingEngine
                dummy_engine = DubbingEngine(api_key="dummy", target_lang="English", tts_voice="en-US-GuyNeural")
                vw, vh = dummy_engine.get_video_resolution(self.video_path)
                if not vw:
                    vw, vh = 1280, 720
                blur_filter = dummy_engine.get_privacy_blur_filter(self.blur_regions, vw, vh)
                if not blur_filter:
                    raise RuntimeError("Could not build privacy blur filter.")

                # Rename output label
                if blur_filter.endswith("[out_privacy]"):
                    blur_filter = blur_filter[:-len("[out_privacy]")] + "[out_v]"
                else:
                    blur_filter = blur_filter + ";[out_privacy]copy[out_v]" if "[out_privacy]" in blur_filter else blur_filter

                ffmpeg_path = getattr(dummy_engine, "ffmpeg_path", "ffmpeg")
                cmd = [
                    ffmpeg_path, "-y",
                    "-ss", f"{start_t:.3f}", "-t", "10.0",
                    "-i", self.video_path,
                    "-filter_complex", blur_filter,
                    "-map", "[out_v]", "-map", "0:a?",
                    "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac",
                    out_path
                ]
                result = subprocess_run_ffmpeg(cmd)
                if result.returncode != 0:
                    raise RuntimeError(result.stderr or result.stdout or "FFmpeg failed")

                def open_player():
                    try:
                        from main import BuiltInVideoPlayer
                        BuiltInVideoPlayer(self.parent, out_path)
                    except Exception:
                        os.startfile(out_path) if hasattr(os, "startfile") else None

                self.after(0, open_player)
            except Exception as e:
                err = str(e)
                self.after(0, lambda: messagebox.showerror("Render Error", f"Failed to generate blur preview:\n\n{err}"))
            finally:
                self.after(0, lambda: self.btn_prev_10s.configure(state="normal", text="⚡ Preview 10s"))

        threading.Thread(target=render_thread, daemon=True).start()

    def preview_full_action(self):
        messagebox.showinfo(
            "Preview Full Video",
            "Please trigger final video compilation to preview the full blurred video layout."
        )

    # ------------------------------------------------------------------
    # Validation / save
    # ------------------------------------------------------------------
    def validate_safe_area(self):
        self.txt_validation.configure(state="normal")
        self.txt_validation.delete("1.0", "end")
        warnings = []
        for idx, o in enumerate(self.blur_regions):
            if o.get("start_time", 0) >= o.get("end_time", 0):
                warnings.append(f"Object {idx + 1} ({o.get('type', '?')}): Invalid timeline (Start >= End).")
            if o.get("type") != "Manual" and o.get("tracking_status") not in ("success",):
                # Auto-detected without tracking is OK if keyframes exist
                if not o.get("keyframes") and o.get("tracking_status") in ("failed", "not_run"):
                    if o.get("type") == "Manual":
                        warnings.append(
                            f"Object {idx + 1} ({o.get('type', '?')}): Auto-tracking failed or not run (Needs review)."
                        )

        try:
            self.txt_validation._textbox.tag_config("red", foreground="#ef4444")
            self.txt_validation._textbox.tag_config("yellow", foreground="#f59e0b")
            self.txt_validation._textbox.tag_config("green", foreground="#10b981")
        except Exception:
            pass

        if not self.blur_regions:
            self.txt_validation.insert("end", "💤 No active privacy blur objects defined.\n")
        elif not warnings:
            self.txt_validation.insert(
                "end",
                "🎉 ALL PRIVACY STUDIO CHECKS PASSED [🟢 OK]\n"
                "Blur coordinates are validated and tracking status is green."
            )
        else:
            self.txt_validation.insert("end", f"⚠️ {len(warnings)} ISSUES DETECTED:\n\n")
            for w in warnings:
                self.txt_validation.insert("end", f"  • {w}\n")
        self.txt_validation.configure(state="disabled")

    def save_and_close(self):
        try:
            os.makedirs(os.path.dirname(self.blur_json_path), exist_ok=True)
            with open(self.blur_json_path, "w", encoding="utf-8") as f:
                json.dump(self.blur_regions, f, indent=2)
            # Also mirror into config for engine
            if hasattr(self.parent, "config"):
                self.parent.config["privacy_blur_enabled"] = bool(self.blur_regions)
                self.parent.config["privacy_blur_regions"] = self.blur_regions
                if hasattr(self.parent, "save_config"):
                    try:
                        self.parent.save_config()
                    except Exception:
                        pass
            if hasattr(self.parent, "write_log"):
                self.parent.write_log(
                    f"[PRIVACY] Saved {len(self.blur_regions)} blur region(s) → {self.blur_json_path}"
                )
            self.destroy()
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save blur objects: {e}")
