# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('dubber_core.py', '.'),
        ('fonts', 'fonts'),
        ('azt.ico', '.'),
        ('icon.ico', '.'),
        ('assets', 'assets'),
        ('license_registry.json', '.'),
    ],
    hiddenimports=['demucs.separate'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The application uses Tk/CustomTkinter, not Qt.  If PyQt is collected via
    # optional OpenCV/ML hooks, its bundled MSVCP140.dll is placed first on the
    # DLL path and crashes the executable with 0xc0000005 at startup.
    excludes=[
        'pyarrow', 'datasets', 'modelscope',
        'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'qtpy',
        'onnx', 'onnxruntime',
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='AZT_Auto_Dubber',
    icon='azt.ico',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
