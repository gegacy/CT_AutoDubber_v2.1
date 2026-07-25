import os
import urllib.request
import urllib.error

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
os.makedirs(FONTS_DIR, exist_ok=True)

FONTS = {
    "NotoSansKhmer-Regular.ttf": "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansKhmer/NotoSansKhmer-Regular.ttf",
    "NotoSansKhmer-Bold.ttf": "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansKhmer/NotoSansKhmer-Bold.ttf",
    "NotoSerifKhmer-Regular.ttf": "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSerifKhmer/NotoSerifKhmer-Regular.ttf",
    "KhmerOSBattambang.ttf": "https://github.com/google/fonts/raw/main/ofl/battambang/Battambang-Regular.ttf",
    "KhmerOSSiemreap.ttf": "https://github.com/google/fonts/raw/main/ofl/siemreap/Siemreap-Regular.ttf"
}

def download_fonts():
    for filename, url in FONTS.items():
        filepath = os.path.join(FONTS_DIR, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f"Successfully downloaded {filename}.")
            except Exception as e:
                print(f"Failed to download {filename} from {url}: {e}")
        else:
            print(f"{filename} already exists.")

if __name__ == "__main__":
    download_fonts()
