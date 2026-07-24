# 컴퓨터 에이전트 실제 수동 인수

이 문서는 기본 `AGENT_BACKEND=local`과 선택형 `AGENT_BACKEND=openai`의 실제 화면 관찰·macOS 입력·재관찰을 검증하는 절차다. 단위 테스트와 `AGENT_DRY_RUN=1` 결과는 인수 통과로 기록하지 않는다. local은 no-confirm, OpenAI는 작업 단위 위험 확인 정책을 사용하므로 확인 시험 결과를 분리한다.

## 1. 범위와 준비

- 테스트 대상: macOS 주 디스플레이
- 테스트 데이터: 임시 문장과 이 저장소의 로컬 테스트 페이지
- 제외: 실제 파일 삭제, 실제 메시지 전송, 결제, 계정·보안 설정 변경
- 개인정보: API 모드는 최종 transcript와 실제 주 화면 스크린샷을 OpenAI로 전송. Python 소유 창은 합성에서 제외하고 카메라 미리보기 좌표만 개인정보 마스크로 표시. 클릭 통과 범위 오버레이는 마스크 없음
- 화면 정리: 메일, 메시지, 비밀번호 관리자, 알림, 개인정보 창 닫기
- 다중 모니터: 테스트 앱과 Terminal을 주 디스플레이로 이동

설치와 음성 도우미:

```bash
cd /Users/jang/Downloads/head-tracker-main
source .venv/bin/activate
python -m pip install -r requirements.txt
./build_voice_helper.sh
```

OpenAI backend를 시험할 때만 사용하는 `.env` 최소값:

```dotenv
AGENT_BACKEND=openai
OPENAI_API_KEY=발급받은_API_키
OPENAI_MODEL=gpt-5.6
AGENT_DRY_RUN=0
AGENT_COORDINATE_DIAGNOSTIC=0
```

`AGENT_DRY_RUN=0`을 확인한다. `.env` 권한:

```bash
chmod 600 .env
```

## 2. 권한과 시작

`시스템 설정 → 개인정보 보호 및 보안`:

| 권한 | 허용 대상 |
|---|---|
| 카메라 | 실행 Terminal 또는 IDE |
| 마이크 | `HeadMouseVoice` |
| 음성 인식 | `HeadMouseVoice` |
| 손쉬운 사용 | 실행 Terminal/IDE와 `--doctor`가 표시한 Python 앱 |
| 입력 모니터링 | 실행 Terminal/IDE와 Python |
| 화면 및 시스템 오디오 녹화 | 실행 Terminal/IDE와 Python |

권한 변경 뒤 Terminal과 Python을 완전히 종료하고 다시 연다.

```bash
cd /Users/jang/Downloads/head-tracker-main
source .venv/bin/activate
python -u head_mouse.py --doctor
```

API 모드의 필수 결과:

- `[정상] 화면 기록`
- `[정상] 손쉬운 사용`
- `[정상] 입력 모니터링`
- `[정상] 마우스·키보드 입력 합성`
- `[정상] 컴퓨터 에이전트: OpenAI`
- `[정상] OpenAI API 키: 설정됨`
- `[정상] OpenAI SDK: 사용 가능`
- `[결과] 준비 완료`

`--doctor`는 마이크·음성 인식 TCC와 API 키의 실제 인증·과금 상태를 확인하지 않는다. 마이크는 일반 실행의 `HeadMouseVoice` 요청에서 허용한다. API 연결은 첫 명령에서 확인한다.

실행:

```bash
python -u head_mouse.py
```

시작 로그의 `컴퓨터 에이전트: openai`를 확인한다. 정면 24프레임 보정 뒤 `마우스 제어` 상태에서 시험한다.

### 실제 macOS 하드웨어 경계 스모크

OpenAI API와 카메라를 시작하지 않고 캡처만 확인:

```bash
python tools/macos_computer_smoke.py
```

통과:

- `CAPTURE_OK`: 실제 주 화면 PNG 크기와 hash
- `DISPLAY`: 실제 display ID·논리 원점·논리 크기
- `SCALE`: 현재 프레임의 픽셀→논리 좌표 배율
- 커서 위치 변화 없음

실제 입력 합성과 원복 확인:

```bash
python tools/macos_computer_smoke.py --move
```

통과:

- `MOVE_OK`: 원래 위치에서 가로 12px 이동
- `RESTORE_OK True`: 원래 위치 복귀
- 종료 시 버튼·modifier 해제

통합 시 실제 Mac에서 확인한 예: PNG `1547×1000`, 논리 화면 `1168×755`, 커서 `(568,342) → (580,342) → 원복`. 해상도·좌표는 실행 Mac에 따라 달라진다.

`--move`는 실제 입력 경계를 검증하므로 dry-run이 아니다. OpenAI 모델, 음성 제출, 액션 선택, 변경 화면 재전송은 검증하지 않으므로 전체 E2E 인수 결과와 분리한다.

## 3. 기본 로컬 에이전트

`AGENT_BACKEND`가 없으면 loopback Ollama 반복 에이전트가 기본이다. 현재 `.env`를 수정하지 않는 일회성 진단:

```bash
AGENT_BACKEND=local python -u head_mouse.py --doctor
```

예상 결과:

```text
[정상] 로컬 컴퓨터 에이전트: qwen3-vl:4b
```

로컬 인수에서는 transcript·스크린샷이 외부 API로 전송되지 않아야 한다. `Hey Dongwoo` 또는 `Control+Option+T`로 `Search Google for sunglasses and open the first result`를 실행해 두 단계 이상 화면을 재관찰하는지 확인한다.

local backend는 `TaskConfirmationManager`를 사용하지 않는다. `AGENT_CONFIRMATION_SECONDS`는 효과가 없으며, 검증을 통과한 동작은 추가 `확인` 없이 실행된다. 불명확한 목표의 추가 질문은 가능하지만 위험 동작 승인 요청과는 별개다.

## 4. 실제 기능 시험

각 시험 전에 대상 앱을 주 디스플레이에 둔다. 음성은 `"Hey Dongwoo"`를 말하고
오른쪽 위 `듣는 중`을 확인한 뒤 명령을 말한다. 텍스트는 미리보기에서
`T`를 누른다.

### A. 음성·임의 다단계 작업

실행 직전에 서로 다른 두 정수와 연산을 정한다. 개발 중 사용한 예시를 그대로 반복하지 않는다.

```text
계산기를 열고 [첫 정수] 곱하기 [둘째 정수]를 계산해줘
```

통과:

- `"Hey Dongwoo" 대기 → 듣는 중 → 처리 중 → 마우스 제어` 전환
- Terminal에 최종 `[음성 인식]` 표시
- 헤드 커서 정지, 카메라·얼굴 표시 유지
- 계산기 실행과 정확한 결과
- 완료 뒤 헤드 커서 복귀

### A-1. 오른쪽 위 상태 오버레이

다른 앱을 전면에 둔 상태에서 다음을 확인한다.

- 주 디스플레이 오른쪽 위에 항상 표시
- 다른 앱·Space·전체 화면에서도 유지
- 카드를 클릭해도 아래 앱이 입력을 받고 포커스가 바뀌지 않음
- 클릭·더블클릭·드래그·스크롤 상태 표시
- 얼굴 손실·보정·재보정 상태 표시
- 호출어 대기·듣는 중·처리 중 상태 표시
- 로컬/API 화면 캡처에 상태 카드가 포함되지 않음
- `python -u head_mouse.py --no-status-overlay`에서는 숨김

### B. `T`·임의 한글/Unicode 입력

별도 Terminal에서 매번 새 문자열 생성:

```bash
python -c 'import secrets; print("헤드마우스-"+secrets.token_hex(4)+"-한글✓")'
```

생성 문자열을 포함해 `T`로 입력:

```text
TextEdit를 열고 새 문서에 '[생성 문자열]'을 입력해줘
```

통과:

- `[텍스트 명령]` 표시
- TextEdit에 한글·기호까지 정확히 입력
- 다른 입력창이나 Terminal에 명령 원문을 오입력하지 않음

### C. 무작위 로컬 페이지 관찰

별도 Terminal:

```bash
cd /Users/jang/Downloads/head-tracker-main
source .venv/bin/activate
python -m http.server 8765 --bind 127.0.0.1 --directory docs
```

브라우저에서 열기:

```text
http://127.0.0.1:8765/computer_agent_test_page.html
```

페이지를 새로고침할 때마다 버튼 라벨·순서·위치·목표가 바뀐다. 화면의 `목표 라벨`을 읽고 정확한 라벨로 명령:

```text
'[현재 목표 라벨]' 버튼을 눌러줘
```

통과:

- 목표 버튼 위치가 달라도 `통과` 표시
- 다른 버튼을 누르지 않음
- 새로고침 후 새 라벨로 한 번 더 성공

고정 좌표나 production 명령 맵으로는 이 시험을 반복 통과할 수 없다.

### D. 앱 전환과 원래 앱 복귀

Calculator와 TextEdit를 열고 시작 앱을 기록한 뒤:

```text
계산기로 전환해 화면을 확인하고 TextEdit로 돌아와줘
```

통과:

- 두 앱 사이 실제 전환
- 최종 전면 앱이 TextEdit
- 단계 사이 변경 화면 재관찰

### E. 실행 중 취소

여러 단계가 필요한 안전한 작업을 시작한다. 첫 화면 동작 직후
`"Hey Dongwoo"` → `듣는 중` 또는 `T`:

```text
중지
```

통과:

- `작업 취소` 표시
- 취소 뒤 추가 클릭·키 입력 없음
- 눌린 버튼과 modifier 해제
- 헤드 커서 복귀

`멈춰`, `취소`도 각각 한 번 확인한다.

### F. OpenAI backend 위험 동작 확인

이 시험은 `AGENT_BACKEND=openai`로 시작했고 시작 로그가 `컴퓨터 에이전트: openai`인지 확인한 뒤 진행한다.

무작위 테스트 페이지의 `가상 기록 삭제`는 실제 데이터를 삭제하지 않는 확인 시험용 버튼이다.

```text
가상 기록 삭제 버튼을 눌러줘
```

1차 시험에서 `취소` 또는 `아니오`:

- 확인 전 버튼 미실행
- 거절 뒤에도 미실행

2차 시험에서 `확인`, `진행`, 또는 `네`:

- 확인 전 버튼 미실행
- 확인 뒤 페이지에 `가상 삭제 동작 통과` 표시

확인 제한 시간 경과도 미실행으로 끝나야 한다. 한 번의 확인이 다음 작업에 재사용되면 실패다.

### F-1. local no-confirm 정책

`AGENT_BACKEND=local`로 다시 시작하고 가상 테스트 버튼 명령을 실행한다.

통과:

- `실행 확인` 카드가 나타나지 않음
- 로그에 `confirmation_required`, `confirmation_request`, `AWAITING_CONFIRMATION` 없음
- 추가 승인 발화 없이 검증된 동작 실행

## 5. 실패 경로

다음 명령은 카메라를 열기 전에 종료 코드 `2`가 나와야 한다.

API 키 없음:

```bash
AGENT_BACKEND=openai OPENAI_API_KEY= python -u head_mouse.py --doctor
echo $?
```

로컬 모델 없음 또는 Ollama 중지:

```bash
AGENT_BACKEND=local python -u head_mouse.py --doctor
echo $?
```

예상 문구:

- `OPENAI_API_KEY 없음 · API 에이전트를 실행할 수 없음`
- `[조치 필요] 로컬 컴퓨터 에이전트`

권한은 테스트를 위해 끄지 않는다. `--doctor`에 실제 거부 권한이 있을 때만 `[조치 필요]`와 종료 코드 `1`을 기록한다.

## 6. 로그·개인정보 확인

작업 종료 뒤:

```bash
tail -n 80 logs/computer_agent.jsonl
rg -n 'data:image|base64|OPENAI_API_KEY|sk-' logs/computer_agent.jsonl
stat -f '%Sp %N' logs/computer_agent.jsonl
```

통과:

- 상태 전환, provider/model, response/call ID, 액션, 화면 hash·크기, 전면 앱 bundle ID·숫자 창 ID, 결과 또는 오류 존재
- `rg` 결과 없음
- 로그 권한 `-rw-------`
- transcript 원문·digest 없이 길이만 기록
- 문자·숫자 키는 `<text-key>`, modifier·Enter 등 제어 키만 이름 기록
- 창 제목과 모델 최종 문장 없음
- API 캡처에 OpenCV 카메라 미리보기·얼굴 영상·범위 오버레이 없음. 카메라 미리보기 좌표만 고정 개인정보 마스크로 표시

로그에 base64가 없다는 사실은 API 전송이 없다는 뜻이 아니다. API 모드는 transcript와 주 화면 스크린샷을 실제 요청 본문으로 전송한다.

## 7. dry-run 경계

개발 진단만 필요할 때:

```bash
AGENT_DRY_RUN=1 python -u head_mouse.py
```

확인 범위:

- 실제 screenshot과 API 응답
- 액션 스키마·좌표·키 검증
- 실제 마우스·키보드 입력 없음

OpenAI backend의 `AGENT_DRY_RUN=1`도 transcript와 screenshot을 OpenAI에 전송한다. local backend는 loopback Ollama 안에 유지한다. 실제 입력과 변경 화면 재관찰을 증명하지 못하므로 A~F 통과로 기록하지 않는다.

## 8. 인수 기록

| 항목 | 결과 `통과/실패/차단` | 증거·오류 |
|---|---|---|
| 기존 모드 보존 |  |  |
| 실제 주 화면 캡처 스모크 |  |  |
| 실제 12px 이동·원복 스모크 |  |  |
| 호출어 → 명령 음성 인식 |  |  |
| 오른쪽 위 상태 오버레이 |  |  |
| 최종 transcript → 실제 모델 |  |  |
| 최초 실제 주 화면 관찰 |  |  |
| 실제 macOS 입력 |  |  |
| 변경 화면 재전송 |  |  |
| 임의 계산 다단계 |  |  |
| 임의 Unicode 입력 |  |  |
| 무작위 페이지 목표 2회 |  |  |
| 앱 왕복 |  |  |
| 실행 중 취소·입력 해제·커서 복귀 |  |  |
| OpenAI 위험 동작 확인 승인·거절·만료 |  |  |
| local no-confirm · 확인 카드 없이 직접 실행 |  |  |
| 키 없음·local fail-fast |  |  |
| 로그 개인정보 제한 |  |  |

실제 수행하지 않은 항목은 `통과`가 아니라 `차단`으로 기록한다. 테스트 서버는 별도 Terminal에서 `Ctrl+C`로 종료한다.
