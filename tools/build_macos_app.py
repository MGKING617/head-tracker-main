#!/usr/bin/env python3
"""Build, verify, and archive the standalone Apple Silicon Head Mouse app."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable

from PIL import Image, ImageDraw


PROJECT_DIR = Path(__file__).resolve().parent.parent
PACKAGING_DIR = PROJECT_DIR / "packaging"
BUILD_DIR = PROJECT_DIR / "build" / "macos-app"
DIST_DIR = PROJECT_DIR / "dist"
APP_PATH = DIST_DIR / "Head Mouse.app"
ZIP_PATH = DIST_DIR / "Head-Mouse-Apple-Silicon.zip"
DMG_PATH = DIST_DIR / "Head-Mouse-Apple-Silicon.dmg"
VOICE_APP_SOURCE = PROJECT_DIR / "VoiceHelper" / "HeadMouseVoice.app"
VOICE_APP_DESTINATION = (
    APP_PATH / "Contents" / "Helpers" / "HeadMouseVoice.app"
)
MAIN_ENTITLEMENTS = PACKAGING_DIR / "HeadMouse.entitlements"
VOICE_ENTITLEMENTS = (
    PROJECT_DIR / "VoiceHelper" / "HeadMouseVoice.entitlements"
)
ICON_PATH = PACKAGING_DIR / "HeadMouse.icns"


def run(
    command: Iterable[str],
    *,
    check: bool = True,
    capture_output: bool = False,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        tuple(map(str, command)),
        cwd=str(PROJECT_DIR),
        check=check,
        text=True,
        capture_output=capture_output,
        env=env,
    )


def remove_build_output(path: Path) -> None:
    resolved = path.resolve()
    allowed_parents = {
        BUILD_DIR.resolve().parent,
        DIST_DIR.resolve(),
    }
    if resolved.parent not in allowed_parents:
        raise RuntimeError(f"삭제 범위 거부: {resolved}")
    if resolved.is_dir() and not resolved.is_symlink():
        shutil.rmtree(resolved)
    else:
        resolved.unlink(missing_ok=True)


def generate_icon() -> None:
    remove_build_output(BUILD_DIR) if BUILD_DIR.exists() else None
    BUILD_DIR.mkdir(mode=0o755, parents=True)
    size = 1024
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for radius in range(468, 0, -1):
        ratio = radius / 468.0
        color = (
            int(18 + 10 * (1.0 - ratio)),
            int(26 + 66 * (1.0 - ratio)),
            int(45 + 76 * (1.0 - ratio)),
            255,
        )
        draw.ellipse(
            (
                size // 2 - radius,
                size // 2 - radius,
                size // 2 + radius,
                size // 2 + radius,
            ),
            fill=color,
        )
    draw.ellipse((274, 200, 750, 676), fill=(220, 236, 247, 255))
    draw.rounded_rectangle(
        (244, 548, 780, 850),
        radius=155,
        fill=(220, 236, 247, 255),
    )
    draw.ellipse((365, 370, 439, 444), fill=(20, 35, 54, 255))
    draw.ellipse((585, 370, 659, 444), fill=(20, 35, 54, 255))
    draw.arc(
        (384, 404, 640, 596),
        start=25,
        end=155,
        fill=(20, 35, 54, 255),
        width=28,
    )
    cursor = (
        (624, 544),
        (624, 838),
        (700, 765),
        (754, 888),
        (822, 854),
        (766, 730),
        (874, 722),
    )
    draw.polygon(cursor, fill=(92, 220, 255, 255))
    draw.line((*cursor, cursor[0]), fill=(243, 252, 255, 255), width=18)

    # Pillow writes a multi-representation ICNS directly.  This is more
    # reliable than iconutil on macOS releases that reject otherwise valid
    # generated iconset directories carrying provenance metadata.
    image.save(ICON_PATH, format="ICNS")


def rebuild_voice_helper() -> None:
    run((str(PROJECT_DIR / "build_voice_helper.sh"),))
    build_info = run(
        (
            "vtool",
            "-show-build",
            str(
                VOICE_APP_SOURCE
                / "Contents"
                / "MacOS"
                / "HeadMouseVoice"
            ),
        ),
        capture_output=True,
    ).stdout
    if "minos 14.0" not in build_info:
        raise RuntimeError(
            "음성 도우미의 최소 macOS 버전이 14.0이 아님"
        )


def build_pyinstaller_app() -> None:
    if APP_PATH.exists():
        remove_build_output(APP_PATH)
    run(
        (
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(DIST_DIR),
            "--workpath",
            str(BUILD_DIR / "pyinstaller"),
            str(PACKAGING_DIR / "HeadMouse.spec"),
        ),
        env={
            **os.environ,
            "PYINSTALLER_CONFIG_DIR": str(
                BUILD_DIR / "pyinstaller-cache"
            ),
        },
    )
    if not APP_PATH.is_dir():
        raise RuntimeError(f"앱 빌드 결과 없음: {APP_PATH}")


def install_and_sign_helper(identity: str) -> None:
    VOICE_APP_DESTINATION.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if VOICE_APP_DESTINATION.exists():
        shutil.rmtree(VOICE_APP_DESTINATION)
    shutil.copytree(
        VOICE_APP_SOURCE,
        VOICE_APP_DESTINATION,
        symlinks=True,
        copy_function=shutil.copy2,
    )
    timestamp = ("--timestamp",) if identity != "-" else ()
    run(
        (
            "codesign",
            "--force",
            "--options",
            "runtime",
            *timestamp,
            "--entitlements",
            str(VOICE_ENTITLEMENTS),
            "--sign",
            identity,
            str(VOICE_APP_DESTINATION),
        )
    )
    run(
        (
            "codesign",
            "--force",
            "--options",
            "runtime",
            *timestamp,
            "--entitlements",
            str(MAIN_ENTITLEMENTS),
            "--sign",
            identity,
            str(APP_PATH),
        )
    )


def verify_app() -> None:
    run(("codesign", "--verify", "--deep", "--strict", "--verbose=2", APP_PATH))
    executable = APP_PATH / "Contents" / "MacOS" / "Head Mouse"
    helper = (
        VOICE_APP_DESTINATION
        / "Contents"
        / "MacOS"
        / "HeadMouseVoice"
    )
    for target in (executable, helper):
        architectures = run(
            ("lipo", "-archs", target),
            capture_output=True,
        ).stdout.split()
        if architectures != ["arm64"]:
            raise RuntimeError(f"arm64 이외 아키텍처: {target}: {architectures}")
    helper_build = run(
        ("vtool", "-show-build", helper),
        capture_output=True,
    ).stdout
    if "minos 14.0" not in helper_build:
        raise RuntimeError("패키징된 음성 도우미의 최소 macOS 버전 오류")
    with (APP_PATH / "Contents" / "Info.plist").open("rb") as handle:
        plist = plistlib.load(handle)
    required = {
        "CFBundleIdentifier": "com.igyeongmin.headmouse",
        "LSMinimumSystemVersion": "14.0",
    }
    for key, expected in required.items():
        if plist.get(key) != expected:
            raise RuntimeError(f"Info.plist 오류: {key}")
    if not plist.get("NSCameraUsageDescription"):
        raise RuntimeError("Info.plist 카메라 설명 없음")
    if not plist.get("NSDesktopFolderUsageDescription"):
        raise RuntimeError("Info.plist 바탕화면 설명 없음")
    smoke = run(
        (executable, "--help"),
        capture_output=True,
    )
    if "Head Mouse" not in smoke.stdout and "usage:" not in smoke.stdout:
        raise RuntimeError("패키징 앱 import/실행 스모크 실패")


def archive_app() -> None:
    for artifact in (ZIP_PATH, DMG_PATH):
        if artifact.exists():
            remove_build_output(artifact)
    run(
        (
            "ditto",
            "-c",
            "-k",
            "--sequesterRsrc",
            "--keepParent",
            APP_PATH,
            ZIP_PATH,
        )
    )
    with tempfile.TemporaryDirectory(prefix="head-mouse-dmg-") as temporary:
        staging = Path(temporary) / "Head Mouse"
        staging.mkdir()
        shutil.copytree(
            APP_PATH,
            staging / APP_PATH.name,
            symlinks=True,
        )
        (staging / "Applications").symlink_to("/Applications")
        run(
            (
                "hdiutil",
                "create",
                "-volname",
                "Head Mouse",
                "-srcfolder",
                staging,
                "-ov",
                "-format",
                "UDZO",
                DMG_PATH,
            )
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Python 회귀 테스트를 생략",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Apple Silicon macOS에서만 빌드 가능")
    identity = os.environ.get("HEAD_MOUSE_CODESIGN_IDENTITY", "-").strip() or "-"
    if not args.skip_tests:
        run(
            (
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
            )
        )
    generate_icon()
    rebuild_voice_helper()
    build_pyinstaller_app()
    install_and_sign_helper(identity)
    verify_app()
    archive_app()
    print(f"앱: {APP_PATH}")
    print(f"ZIP: {ZIP_PATH}")
    print(f"ZIP SHA-256: {sha256(ZIP_PATH)}")
    print(f"DMG: {DMG_PATH}")
    print(f"DMG SHA-256: {sha256(DMG_PATH)}")
    if identity == "-":
        print("서명: ad-hoc · 다른 Mac에서 최초 1회 Gatekeeper 허용 필요")
    else:
        print(f"서명: {identity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
