import AVFoundation
import Foundation
import Speech

let arguments = CommandLine.arguments
let authorizeOnly = arguments.contains("--authorize-only")
let confirmationOnly = arguments.contains("--confirmation")
let outputPath: String? = {
    guard let index = arguments.firstIndex(of: "--output"), index + 1 < arguments.count else {
        return nil
    }
    return arguments[index + 1]
}()
let pidOutputPath: String? = {
    guard let index = arguments.firstIndex(of: "--pid-output"), index + 1 < arguments.count else {
        return nil
    }
    return arguments[index + 1]
}()
let readyOutputPath: String? = {
    guard let index = arguments.firstIndex(of: "--ready-output"), index + 1 < arguments.count else {
        return nil
    }
    return arguments[index + 1]
}()
let language: String = {
    guard let index = arguments.firstIndex(of: "--language"), index + 1 < arguments.count else {
        return "en-US"
    }
    return arguments[index + 1]
}()
let wakeWord: String? = {
    guard let index = arguments.firstIndex(of: "--wake-word"), index + 1 < arguments.count else {
        return nil
    }
    let value = arguments[index + 1].trimmingCharacters(in: .whitespacesAndNewlines)
    return value.isEmpty ? nil : value
}()

func normalizedWakeText(_ value: String) -> String {
    let allowed = value.lowercased().unicodeScalars.filter {
        CharacterSet.alphanumerics.contains($0)
    }
    return String(String.UnicodeScalarView(allowed))
}

func wakePhraseDetected(_ transcript: String, normalizedWakeWord: String) -> Bool {
    guard !normalizedWakeWord.isEmpty else { return false }
    let tokens = transcript.lowercased()
        .components(separatedBy: CharacterSet.alphanumerics.inverted)
        .map(normalizedWakeText)
        .filter { !$0.isEmpty }
    for start in tokens.indices {
        var combined = ""
        for end in start..<tokens.endIndex {
            combined += tokens[end]
            if combined == normalizedWakeWord {
                return true
            }
            if combined.count >= normalizedWakeWord.count {
                break
            }
        }
    }
    return false
}

func confirmationPhraseDetected(_ transcript: String) -> Bool {
    var compact = normalizedWakeText(transcript)
    for suffix in ["해주세요", "하세요", "해줘", "주세요", "줘", "해", "요"] {
        if compact.hasSuffix(suffix) {
            compact.removeLast(suffix.count)
            break
        }
    }
    return [
        "확인", "네", "예", "응", "진행", "실행",
        "confirm", "confirmed", "yes", "okay", "ok", "goahead", "proceed",
        "취소", "아니", "그만", "중단", "멈춰",
        "cancel", "no", "stop"
    ].contains(compact)
}

func emit(text: String = "", error: String? = nil) {
    guard let outputPath else { return }
    let object: [String: Any] = ["text": text, "error": error ?? NSNull()]
    guard let data = try? JSONSerialization.data(withJSONObject: object) else { return }
    try? data.write(to: URL(fileURLWithPath: outputPath), options: .atomic)
}

func emitReady() {
    guard let readyOutputPath else { return }
    try? Data("ready".utf8).write(
        to: URL(fileURLWithPath: readyOutputPath),
        options: .atomic
    )
}

// Python starts this app through LaunchServices so macOS attributes privacy
// requests to the app bundle and its usage-description keys.  Publish the
// actual app PID immediately so Python can still stop this exact helper when
// listening is cancelled; terminating the intermediary `open -W` process alone
// does not terminate the launched app.
if let pidOutputPath {
    let pid = String(ProcessInfo.processInfo.processIdentifier)
    try? pid.write(
        to: URL(fileURLWithPath: pidOutputPath),
        atomically: true,
        encoding: .utf8
    )
}

func waitForPermissions() -> Bool {
    let permissionQueue = DispatchQueue(label: "com.igyeongmin.headmouse.permissions")
    var speechDone = false
    var speechAllowed = false
    let speechStatus = SFSpeechRecognizer.authorizationStatus()
    if speechStatus == .notDetermined {
        SFSpeechRecognizer.requestAuthorization { status in
            permissionQueue.sync {
                speechAllowed = status == .authorized
                speechDone = true
            }
        }
    } else {
        permissionQueue.sync {
            speechAllowed = speechStatus == .authorized
            speechDone = true
        }
    }

    var microphoneDone = false
    var microphoneAllowed = false
    let microphoneStatus = AVCaptureDevice.authorizationStatus(for: .audio)
    if microphoneStatus == .notDetermined {
        AVCaptureDevice.requestAccess(for: .audio) { allowed in
            permissionQueue.sync {
                microphoneAllowed = allowed
                microphoneDone = true
            }
        }
    } else {
        permissionQueue.sync {
            microphoneAllowed = microphoneStatus == .authorized
            microphoneDone = true
        }
    }

    let deadline = Date().addingTimeInterval(60)
    while Date() < deadline {
        let done = permissionQueue.sync { speechDone && microphoneDone }
        if done { break }
        RunLoop.current.run(until: Date().addingTimeInterval(0.05))
    }
    let permissions = permissionQueue.sync {
        (speechAllowed: speechAllowed, microphoneAllowed: microphoneAllowed)
    }
    if !permissions.speechAllowed {
        fputs("음성 인식 권한 필요 · 시스템 설정 → 개인정보 보호 및 보안 → 음성 인식 → Head Mouse Voice 허용\n", stderr)
    }
    if !permissions.microphoneAllowed {
        fputs("마이크 권한 필요 · 시스템 설정 → 개인정보 보호 및 보안 → 마이크 → Head Mouse Voice 허용\n", stderr)
    }
    return permissions.speechAllowed && permissions.microphoneAllowed
}

guard waitForPermissions() else {
    emit(error: "마이크/음성 인식 권한 필요")
    exit(2)
}
if authorizeOnly {
    emit()
    exit(0)
}

guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: language)),
      recognizer.isAvailable else {
    fputs("음성 인식 서비스 사용 불가: \(language)\n", stderr)
    emit(error: "음성 인식 서비스 사용 불가: \(language)")
    exit(3)
}

let engine = AVAudioEngine()
let request = SFSpeechAudioBufferRecognitionRequest()
request.shouldReportPartialResults = true
request.taskHint = (wakeWord != nil || confirmationOnly) ? .confirmation : .dictation
let englishContext = [
    wakeWord ?? "Hey Dongwoo", "Hey Dongwoo", "Dongwoo",
    "open file", "open folder", "open the folder", "attach file",
    "click", "double click", "right click", "drag", "drop",
    "scroll up", "scroll down", "close window", "minimize window",
    "switch apps", "previous app", "current app", "quit app",
    "search Google", "search the web", "open website",
    "Finder", "Terminal", "Desktop", "Downloads", "Applications",
    "Safari", "Google Chrome", "YouTube", "ChatGPT", "Codex",
    "Untitled", "confirm", "confirmed", "yes", "okay", "cancel", "stop"
]
let koreanContext = [
    "파일 첨부", "파일 열기", "폴더 열기", "이 폴더", "무제 폴더",
    "폴더 닫기", "창 닫기", "최소화", "재생", "버튼 눌러줘",
    "선택해줘", "터미널", "파인더", "코덱스", "앱 전환",
    "이전 앱", "현재 앱 종료", "스크린샷", "더블클릭",
    "구글 검색", "현재 탭", "확인", "진행", "취소"
]
request.contextualStrings = language.lowercased().hasPrefix("en")
    ? englishContext
    : koreanContext + englishContext
if #available(macOS 13.0, *) {
    request.addsPunctuation = true
}

let input = engine.inputNode
let format = input.outputFormat(forBus: 0)
guard format.sampleRate > 0 else {
    fputs("마이크 입력 형식 없음\n", stderr)
    emit(error: "마이크 입력 형식 없음")
    exit(4)
}

let stateQueue = DispatchQueue(label: "com.igyeongmin.headmouse.voice-state")
var transcript = ""
var lastResultAt = Date()
var finished = false
var recognitionError: Error?
var wakeDetected = false
let normalizedWakeWord = normalizedWakeText(wakeWord ?? "")

input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
    request.append(buffer)
}

let task = recognizer.recognitionTask(with: request) { result, error in
    stateQueue.sync {
        if let result {
            let value = result.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
            if !value.isEmpty && value != transcript {
                transcript = value
                lastResultAt = Date()
            }
            let wakeCandidates = result.transcriptions.map {
                $0.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if !normalizedWakeWord.isEmpty
                && wakeCandidates.contains(where: {
                    wakePhraseDetected(
                        $0,
                        normalizedWakeWord: normalizedWakeWord
                    )
                }) {
                wakeDetected = true
                finished = true
            }
            if confirmationOnly && confirmationPhraseDetected(value) {
                finished = true
            }
            if result.isFinal {
                finished = true
            }
        }
        if let error {
            recognitionError = error
            finished = true
        }
    }
}

do {
    engine.prepare()
    try engine.start()
    emitReady()
} catch {
    input.removeTap(onBus: 0)
    fputs("마이크 시작 오류: \(error.localizedDescription)\n", stderr)
    emit(error: "마이크 시작 오류: \(error.localizedDescription)")
    exit(5)
}

let startedAt = Date()
while true {
    RunLoop.current.run(until: Date().addingTimeInterval(0.05))
    let snapshot = stateQueue.sync {
        (transcript, lastResultAt, finished, recognitionError, wakeDetected)
    }
    let elapsed = Date().timeIntervalSince(startedAt)
    let silence = Date().timeIntervalSince(snapshot.1)
    let maximumDuration = wakeWord == nil
        ? (confirmationOnly ? 12.0 : 18.0)
        : 55.0
    let emptyDuration = wakeWord == nil ? 8.0 : 55.0
    if snapshot.2
        || snapshot.4
        || elapsed >= maximumDuration
        || (!snapshot.0.isEmpty && silence >= 2.0)
        || (snapshot.0.isEmpty && elapsed >= emptyDuration) {
        break
    }
}

engine.stop()
input.removeTap(onBus: 0)
request.endAudio()
task.finish()

// Speech often delivers the final Korean phrase just after endAudio().  Pump
// callbacks briefly instead of snapshotting the last partial result too early.
let finalDeadline = Date().addingTimeInterval(1.5)
while Date() < finalDeadline {
    let done = stateQueue.sync { finished }
    if done { break }
    RunLoop.current.run(until: Date().addingTimeInterval(0.05))
}

let finalState = stateQueue.sync { (transcript, recognitionError, wakeDetected) }
task.cancel()
if let wakeWord {
    if finalState.2 {
        emit(text: wakeWord)
        print(wakeWord)
        exit(0)
    }
    if let error = finalState.1 {
        fputs("호출어 인식 오류: \(error.localizedDescription)\n", stderr)
        emit(error: "호출어 인식 오류: \(error.localizedDescription)")
        exit(6)
    }
    // A normal Speech session can finish without the wake phrase. Python
    // restarts this bounded listener with backoff; unrelated speech is never
    // forwarded as a computer command.
    emit()
    exit(0)
}
if !finalState.0.isEmpty {
    emit(text: finalState.0)
    print(finalState.0)
    exit(0)
}
if let error = finalState.1 {
    fputs("음성 인식 오류: \(error.localizedDescription)\n", stderr)
    emit(error: "음성 인식 오류: \(error.localizedDescription)")
} else {
    fputs("음성 미인식\n", stderr)
    emit(error: "음성 미인식")
}
exit(6)
