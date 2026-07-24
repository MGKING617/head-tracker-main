# -*- mode: python ; coding: utf-8 -*-

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules


# PyInstaller exposes SPECPATH as the directory containing this spec file.
project_dir = Path(SPECPATH).resolve().parent
signing_identity = os.environ.get("HEAD_MOUSE_CODESIGN_IDENTITY", "").strip()
pyinstaller_identity = signing_identity if signing_identity not in {"", "-"} else None
icon_path = project_dir / "packaging" / "HeadMouse.icns"
entitlements_path = project_dir / "packaging" / "HeadMouse.entitlements"

hidden_imports = [
    "AppKit",
    "AVFoundation",
    "CoreMedia",
    "Foundation",
    "Quartz",
    "Vision",
    "dispatch",
    "objc",
    "PyObjCTools",
]
hidden_imports += collect_submodules("openai")

a = Analysis(
    [str(project_dir / "macos_app_entry.py")],
    pathex=[str(project_dir)],
    binaries=[],
    datas=[
        (str(project_dir / "packaging" / "default.env"), "."),
    ],
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "setuptools.tests",
    ],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Head Mouse",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=pyinstaller_identity,
    entitlements_file=str(entitlements_path),
)

collection = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Head Mouse",
)

app = BUNDLE(
    collection,
    name="Head Mouse.app",
    icon=str(icon_path) if icon_path.is_file() else None,
    bundle_identifier="com.igyeongmin.headmouse",
    version="1.0.0",
    info_plist={
        "CFBundleDisplayName": "Head Mouse",
        "CFBundleName": "Head Mouse",
        "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "33",
        "LSMinimumSystemVersion": "14.0",
        "LSApplicationCategoryType": "public.app-category.utilities",
        "NSPrincipalClass": "NSApplication",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": (
            "머리 움직임과 얼굴 제스처로 마우스를 제어하기 위해 "
            "내장 카메라를 사용합니다."
        ),
        "NSDesktopFolderUsageDescription": (
            "음성·텍스트 명령으로 사용자가 지정한 바탕화면 파일과 "
            "폴더를 찾고 열기 위해 사용합니다."
        ),
        "NSScreenCaptureUsageDescription": (
            "사용자가 요청한 화면 요소를 찾아 조작하기 위해 현재 "
            "화면을 분석합니다."
        ),
    },
)
