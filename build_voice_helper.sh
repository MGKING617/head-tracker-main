#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
APP_DIR="$SCRIPT_DIR/VoiceHelper/HeadMouseVoice.app"
INFO_PLIST="$APP_DIR/Contents/Info.plist"
ENTITLEMENTS="$SCRIPT_DIR/VoiceHelper/HeadMouseVoice.entitlements"
EXECUTABLE="$APP_DIR/Contents/MacOS/HeadMouseVoice"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/head-mouse-voice-build.XXXXXX")"
TEMP_EXECUTABLE="$BUILD_DIR/HeadMouseVoice"

cleanup() {
  rm -rf -- "$BUILD_DIR"
}
trap cleanup EXIT

# Command Line Tools와 macOS SDK의 Swift 버전이 어긋나는 환경이 있습니다.
# 전체 Xcode가 설치되어 있고 사용자가 DEVELOPER_DIR를 지정하지 않았다면 서로
# 맞는 compiler/SDK가 들어 있는 Xcode 도구 체인을 우선 사용합니다.
XCRUN=(xcrun)
if [[ -z "${DEVELOPER_DIR:-}" && -d /Applications/Xcode.app/Contents/Developer ]]; then
  XCRUN=(env DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun)
fi

mkdir -p "$APP_DIR/Contents/MacOS"
"${XCRUN[@]}" swiftc "$SCRIPT_DIR/VoiceHelper/main.swift" \
  -target arm64-apple-macos14.0 \
  -o "$TEMP_EXECUTABLE" \
  -framework Speech \
  -framework AVFoundation \
  -module-cache-path "$BUILD_DIR/ModuleCache" \
  -Xlinker -sectcreate \
  -Xlinker __TEXT \
  -Xlinker __info_plist \
  -Xlinker "$INFO_PLIST"
install -m 755 "$TEMP_EXECUTABLE" "$EXECUTABLE"
HEAD_MOUSE_SIGNING_IDENTITY="${HEAD_MOUSE_CODESIGN_IDENTITY:--}"
codesign --force \
  --options runtime \
  --entitlements "$ENTITLEMENTS" \
  --sign "$HEAD_MOUSE_SIGNING_IDENTITY" \
  "$APP_DIR"
codesign --verify --deep --strict "$APP_DIR"
echo "Built: $APP_DIR"

# 이 스크립트의 ad-hoc 서명은 로컬 빌드의 무결성을 확인하기 위한 것이며,
# Apple Developer ID 서명이나 공증(notarization)을 대신하지 않습니다. 다운로드된
# 프로젝트의 quarantine 표시를 자동으로 지우면 사용자의 Gatekeeper 동의를
# 우회하게 되므로 여기서는 의도적으로 제거하지 않습니다.
if xattr -p com.apple.quarantine "$APP_DIR" >/dev/null 2>&1; then
  cat >&2 <<'EOF'

[Gatekeeper]
상태: 다운로드 격리 유지 · 로컬 ad-hoc 서명
조건: 프로젝트 출처·소스 신뢰 시 1회 허용

  1. 경고 창: '완료' · '휴지통으로 이동' 제외
  2. 시스템 설정 → 개인정보 보호 및 보안 → 보안
  3. HeadMouseVoice 차단 안내 → '그래도 열기'
  4. 암호/Touch ID 승인 → '열기'

보안: quarantine 자동 삭제 없음
상세: README Gatekeeper 경고
EOF
fi
