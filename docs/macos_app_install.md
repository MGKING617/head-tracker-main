# Head Mouse macOS 앱 설치

## 지원 환경

- Apple Silicon Mac
- macOS 14 이상
- 대상 Mac의 Python 설치 불필요

## 배포 파일 만들기

프로젝트 루트에서 실행합니다.

```bash
.venv/bin/pip install -r requirements-build.txt
.venv/bin/python tools/build_macos_app.py
```

산출물:

- `dist/Head Mouse.app`
- `dist/Head-Mouse-Apple-Silicon.zip`
- `dist/Head-Mouse-Apple-Silicon.dmg`

## 다른 Mac에 설치

1. DMG를 엽니다.
2. `Head Mouse`를 `Applications`로 옮깁니다.
3. 응용 프로그램 폴더에서 `Head Mouse`를 실행합니다.
4. 차단 경고가 나오면 `완료`를 누릅니다.
5. `시스템 설정 → 개인정보 보호 및 보안`에서 `그래도 열기`를 누릅니다.
6. 다시 `Head Mouse`를 실행합니다.

현재 빌드는 Developer ID가 없는 ad-hoc 서명입니다. 따라서 다른 Mac에서
최초 한 번 `그래도 열기`가 필요합니다. Gatekeeper 전체를 끄지 마세요.

## 권한

`시스템 설정 → 개인정보 보호 및 보안`에서 다음 항목을 허용합니다.

- 카메라: 얼굴 추적
- 손쉬운 사용: 마우스·키보드 제어
- 입력 모니터링: 전역 단축키와 입력
- 마이크·음성 인식: `Head Mouse Voice`
- 화면 기록: 화면을 보는 로컬/OpenAI 에이전트를 사용할 때

권한 변경 뒤 `Head Mouse`를 완전히 종료하고 다시 실행합니다. macOS 권한은
앱에 미리 포함하거나 자동 승인할 수 없습니다.

## 시작

앱을 더블클릭하면 튜토리얼 없이 시작합니다. 정면을 유지하면 24프레임을
자동 보정한 뒤 바로 `마우스 제어` 상태가 됩니다. 처음에 `R`을 누를 필요가
없습니다.

- `H`: 사용 안내 열기·닫기
- `C`: 새 24프레임 보정
- `P`: 즉시 일시정지
- `R`: 일시정지·복구 대기 상태에서 재개

Terminal 실행에서 시작 안내가 필요할 때만 다음 옵션을 사용합니다.

```bash
python head_mouse.py --tutorial
```

## 로컬 에이전트

Ollama와 로컬 모델은 앱 용량 때문에 포함하지 않습니다.

- Ollama와 호환 모델 있음: 로컬 화면 에이전트 사용
- Ollama 또는 모델 없음: 머리 추적과 제한형 AX 명령 사용

패키징 앱의 사용자 설정:

```text
~/Library/Application Support/HeadMouse/.env
```

프로젝트 폴더의 `.env`가 아니라 위 파일을 수정합니다. 변경 뒤 앱을 다시
실행합니다.

앱 로그:

```text
~/Library/Logs/HeadMouse/app.log
```
