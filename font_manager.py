import os

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

# Known Khmer fonts bundled in the fonts directory
KHMER_FONTS = {
    "Noto Sans Khmer": "NotoSansKhmer-Regular.ttf",
    "Khmer OS Battambang": "KhmerOSBattambang.ttf",
    "Noto Serif Khmer": "NotoSerifKhmer-Regular.ttf"
}

def has_khmer_text(text: str) -> bool:
    """Detects if a string contains any Khmer characters."""
    if not text:
        return False
    for char in text:
        code = ord(char)
        # Khmer block: 1780-17FF, Khmer Symbols: 19E0-19FF
        if (0x1780 <= code <= 0x17FF) or (0x19E0 <= code <= 0x19FF):
            return True
    return False

def get_khmer_font(requested_font_name: str = "Noto Sans Khmer") -> str:
    """
    Checks if requested font is a valid bundled Khmer font. 
    If not, returns 'Noto Sans Khmer', or fallback 'Khmer OS Battambang'.
    """
    if requested_font_name in KHMER_FONTS and os.path.exists(os.path.join(FONTS_DIR, KHMER_FONTS[requested_font_name])):
        return requested_font_name
    
    # Try default
    if os.path.exists(os.path.join(FONTS_DIR, KHMER_FONTS["Noto Sans Khmer"])):
        return "Noto Sans Khmer"
        
    # Try fallback
    if os.path.exists(os.path.join(FONTS_DIR, KHMER_FONTS["Khmer OS Battambang"])):
        return "Khmer OS Battambang"
        
    return requested_font_name # No bundled fallback available

def get_khmer_font_path(font_name: str) -> str:
    """Returns the absolute path to the .ttf file for the given font name, if it exists in fonts/."""
    # Ensure we get a valid khmer font name
    valid_font = get_khmer_font(font_name)
    if valid_font in KHMER_FONTS:
        path = os.path.join(FONTS_DIR, KHMER_FONTS[valid_font])
        if os.path.exists(path):
            return path
    return ""

def validate_khmer_font_availability() -> bool:
    """Returns True if at least one bundled Khmer font exists."""
    for font_file in KHMER_FONTS.values():
        if os.path.exists(os.path.join(FONTS_DIR, font_file)):
            return True
    return False


def segment_khmer_clusters(text: str) -> list:
    """Segment Khmer text into combining character groups (clusters)."""
    clusters = []
    current_cluster = ""
    for i, char in enumerate(text):
        code = ord(char)
        # Is it a combining mark, diacritic, or Coeng subscript sign?
        # Coeng is 0x17D2.
        # Dependent vowels are 0x17B4 to 0x17C5.
        # Diacritics / signs are 0x17C6 to 0x17D1, 0x17D3.
        is_combining = (0x17B4 <= code <= 0x17D3)
        
        # Check if the previous character was Coeng (0x17D2)
        prev_was_coeng = False
        if i > 0 and text[i-1] == '\u17D2':
            prev_was_coeng = True
            
        if is_combining or prev_was_coeng or not current_cluster:
            current_cluster += char
        else:
            clusters.append(current_cluster)
            current_cluster = char
            
    if current_cluster:
        clusters.append(current_cluster)
    return clusters
