import AVKit
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        VStack(spacing: 0) {
            switch app.tool {
            case .home: WorkflowHome()
            case .timeline: TimelineWorkspace()
            case .mosaic: MosaicWorkspace()
            case .audio: AudioWorkspace()
            case .subtitles, .prompter, .routeMap: PlannedToolView(tool: app.tool)
            }
            Divider()
            StatusBar()
        }
        .toolbar {
            // one item: two separate ones (centre + right) overlapped in a narrow window
            ToolbarItem(placement: .principal) {
                HStack(spacing: 18) {
                    ToolPicker()
                    Divider().frame(height: 18)
                    OpenedFileBadge()
                }
            }
        }
        .navigationTitle("Manty Creator Studio")
        .onDrop(of: [.fileURL], isTargeted: nil) { providers in
            guard let p = providers.first else { return false }
            _ = p.loadObject(ofClass: URL.self) { url, _ in
                if let url {
                    DispatchQueue.main.async { app.openMedia(url) }
                }
            }
            return true
        }
        .alert("오류", isPresented: Binding(get: { app.alertMessage != nil }, set: { if !$0 { app.alertMessage = nil } })) {
            Button("확인") { app.alertMessage = nil }
        } message: { Text(app.alertMessage ?? "") }
        .alert(app.renderConfirmation?.title ?? "", isPresented: Binding(get: { app.renderConfirmation != nil }, set: { if !$0 { app.renderConfirmation = nil } }),
               presenting: app.renderConfirmation) { req in
            Button("그래도 렌더", role: .destructive) {
                app.renderConfirmation = nil
                app.render(to: req.out, kind: req.kind, accepted: req.accepted)
            }
            Button("취소", role: .cancel) {}
        } message: { req in Text(req.message) }
        .alert("완료", isPresented: Binding(get: { app.infoMessage != nil }, set: { if !$0 { app.infoMessage = nil } })) {
            Button("Finder에서 보기") { app.infoMessage = nil; app.revealOutputs() }
            Button("확인", role: .cancel) { app.infoMessage = nil }
        } message: { Text(app.infoMessage ?? "") }
        .alert("이미 있는 오디오 파일", isPresented: Binding(get: { app.audioOverwrite != nil }, set: { if !$0 { app.audioOverwrite = nil } }),
               presenting: app.audioOverwrite) { dir in
            Button("덮어쓰기", role: .destructive) {
                app.audioOverwrite = nil
                app.exportAudio(to: dir, overwrite: true)
            }
            Button("취소", role: .cancel) {}
        } message: { dir in
            Text("\(dir.lastPathComponent) 폴더에 같은 이름의 파일이 있습니다:\n"
                 + app.audioStemURLs(in: dir).map(\.lastPathComponent).joined(separator: "\n") + "\n\n새로 분리한 파일로 바꿀까요?")
        }
    }
}

/// Auto mosaic: pick people, track, review, render or export a matte.
/// Mosaic, laid out like an editor: the viewer (edit / result) with the inspector on its right,
/// and the transport and one lane per person below.
struct MosaicWorkspace: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        if app.project == nil {
            // no video yet: the inspector stays (model choice, engine log while starting)
            HSplitView {
                Group {
                    if let audio = app.audioFile { VideoOnlyNotice(audio: audio) } else { EmptyState() }
                }
                .frame(minWidth: 400)
                MosaicInspector().frame(minWidth: 240, idealWidth: 270, maxWidth: 320)
            }
        } else {
            HSplitView {
                VSplitView {
                    VStack(spacing: 0) {
                        ViewerHeader()
                        Divider()
                        if app.mode == .edit { Editor() } else { ResultView() }
                    }
                    .frame(minHeight: 240, idealHeight: 520)
                    VStack(spacing: 0) {
                        Transport().padding(.vertical, 6)
                        Divider()
                        PersonTimeline()
                    }
                    .frame(minHeight: 150, idealHeight: 210)
                    .disabled(app.mode != .edit)
                }
                .frame(minWidth: 560)
                MosaicInspector().frame(minWidth: 240, idealWidth: 270, maxWidth: 320)
            }
        }
    }
}

/// Above the viewer: edit / result switch and the clip.
struct ViewerHeader: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        HStack(spacing: 12) {
            Picker("", selection: $app.mode) {
                ForEach(AppModel.Mode.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented).labelsHidden().frame(width: 220)
            .disabled(app.lastOutput == nil)
            .help(app.lastOutput == nil ? "렌더하면 결과를 여기서 재생해 볼 수 있습니다" : "편집 화면과 마지막 결과를 오갑니다")
            Spacer()
            if let p = app.project {
                Text("\(Int(p.displaySize.width))×\(Int(p.displaySize.height)) · \(String(format: "%.2f", p.fps)) fps · \(p.timecode(app.frame))")
                    .font(.caption).monospacedDigit().foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
    }
}

/// The mosaic tool with an audio-only file open.
struct VideoOnlyNotice: View {
    @EnvironmentObject var app: AppModel
    let audio: AudioFileInfo

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "waveform").font(.system(size: 48)).foregroundStyle(.secondary)
            Text("모자이크는 영상 파일에서만 사용할 수 있습니다").font(.title3)
            Text("지금 열린 파일(\(audio.url.lastPathComponent))은 오디오 파일입니다. 오디오·자막 도구에서 쓰거나 영상을 여세요.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center)
            HStack {
                Button("오디오 도구로") { app.tool = .audio }
                Button("영상 열기…") { openPanel(app) }.disabled(!engineReady(app) || app.busy)
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct EmptyState: View {
    @EnvironmentObject var app: AppModel
    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "film").font(.system(size: 48)).foregroundStyle(.secondary)
            Text("MP4/MOV 영상(또는 오디오 파일)을 열거나 이 창에 끌어다 놓으세요").foregroundStyle(.secondary)
            Button("영상 열기…") { openPanel(app) }.disabled(!engineReady(app) || app.busy)
            if case .failed(let msg) = app.engineState { Text(msg).foregroundStyle(.red).multilineTextAlignment(.center).padding() }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

@MainActor func engineReady(_ app: AppModel) -> Bool { app.engineReady }

@MainActor func openPanel(_ app: AppModel) {
    let p = NSOpenPanel()
    p.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie, .audio]
    p.allowsMultipleSelection = false
    if p.runModal() == .OK, let url = p.url { app.openMedia(url) }
}

@MainActor func savePanel(_ app: AppModel, kind: AppModel.OutputKind = .video) {
    guard let suggested = app.suggestedOutputURL(kind) else { return }
    let p = NSSavePanel()
    p.allowedContentTypes = kind == .video ? [.quickTimeMovie, .mpeg4Movie] : [.quickTimeMovie]
    p.directoryURL = suggested.deletingLastPathComponent()
    p.nameFieldStringValue = suggested.lastPathComponent
    var msg = kind == .video
        ? ".mov 권장: 타임코드·GoPro 텔레메트리 트랙이 유지됩니다 (MP4는 담을 수 없음)"
        : "흑백 ProRes 매트(.mov): 원본과 같은 길이·해상도·타임코드. 다빈치에서 원본 클립의 매트로 사용합니다."
    if let pr = app.project, pr.hasWorkRange {
        msg += "\n사용 구간(\(pr.timecode(pr.workRange.lowerBound))–\(pr.timecode(pr.workRange.upperBound))) 밖은 "
            + (kind == .video ? "효과 없이 원본 그대로입니다." : "검정(효과 없음)입니다.") + " 편집에서 이 구간 밖을 쓰면 인물이 노출됩니다."
    }
    p.message = msg
    if p.runModal() == .OK, let url = p.url { app.render(to: url, kind: kind) }
}

/// Where the clip with its sound replaced goes (.mov for a video, .wav for an audio file).
@MainActor func remixPanel(_ app: AppModel) {
    guard let media = app.mediaURL, !app.remixGains.allMuted else { return }
    let isVideo = app.project != nil
    let p = NSSavePanel()
    p.allowedContentTypes = isVideo ? [.quickTimeMovie] : [.wav]
    p.directoryURL = media.deletingLastPathComponent()
    p.nameFieldStringValue = media.deletingPathExtension().lastPathComponent + app.remixGains.suffix + (isVideo ? ".mov" : ".wav")
    p.message = isVideo
        ? "영상은 그대로 복사하고 소리만 바꾼 새 파일을 저장합니다. 원본은 바뀌지 않습니다."
        : "소리를 바꾼 새 WAV를 저장합니다. 원본은 바뀌지 않습니다."
    if p.runModal() == .OK, let url = p.url {
        if url.standardizedFileURL.resolvingSymlinksInPath() == media.standardizedFileURL.resolvingSymlinksInPath() {
            app.alertMessage = "원본 파일에는 저장할 수 없습니다. 다른 이름을 고르세요."
            return
        }
        app.remixAudio(to: url)
    }
}

/// Folder for the audio stems (three WAVs named after the clip).
@MainActor func audioPanel(_ app: AppModel) {
    guard let media = app.mediaURL else { return }
    let p = NSOpenPanel()
    p.canChooseDirectories = true
    p.canChooseFiles = false
    p.canCreateDirectories = true
    p.allowsMultipleSelection = false
    p.directoryURL = media.deletingLastPathComponent()
    p.prompt = "여기에 저장"
    let base = media.deletingPathExtension().lastPathComponent
    var msg = "\(base)_speech.wav(음성) · _effects.wav(현장음) · _music.wav(음악)을 저장할 폴더를 고르세요. "
        + "원본과 같은 길이에 타임코드(없으면 0)가 기록되어 다빈치에서 원본과 맞출 수 있습니다."
    if let project = app.project, project.hasWorkRange {
        msg += "\n사용 구간(\(project.timecode(project.workRange.lowerBound))–\(project.timecode(project.workRange.upperBound)))과 앞뒤 0.5초만 분리하고 나머지는 무음입니다."
    }
    p.message = msg
    if p.runModal() == .OK, let url = p.url { app.exportAudio(to: url) }
}

// MARK: editor

struct Editor: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        VStack(spacing: 6) {
            if let d = app.draft {
                DraftBar(draft: d)
            } else if !app.isPlaying, let o = app.objects.first(where: { $0.suspect(containing: app.frame) != nil }),
                      let seg = o.suspect(containing: app.frame) {
                ReviewBar(obj: o, segment: seg)
            }
            if let w = app.overlayWarning {
                Text(w).font(.callout).foregroundStyle(.orange).frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 10)
            }
            FrameCanvas().frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(.bottom, 4)
        .background(KeyHandler())
    }
}

/// Shown while the playhead is inside a segment nobody has verified yet.
struct ReviewBar: View {
    @EnvironmentObject var app: AppModel
    let obj: TrackedObject
    let segment: TrackSegment

    var body: some View {
        let r = segment.range
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
            Circle().fill(Color(nsColor: ObjectPalette.nsColor(obj.id))).frame(width: 10, height: 10)
            VStack(alignment: .leading, spacing: 2) {
                Text("확인 필요 — 인물 \(obj.id), \(r.lowerBound)–\(r.upperBound) (\(segment.reasonText))").bold()
                Text("색칠된 영역이 처음 선택한 사람인가요? 구간 안을 몇 군데 넘겨 보며 확인하세요.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Button("시작") { app.setFrame(r.lowerBound) }.help("구간 첫 프레임으로")
            Button("끝") { app.setFrame(r.upperBound) }.help("구간 마지막 프레임으로")
            Button("맞음") { app.review(obj.id, r, .ok) }
                .help("이 구간 전체가 선택한 사람입니다")
            Button("다른 사람 → 제외") { app.review(obj.id, r, .exclude) }
                .help("이 구간의 마스크를 지웁니다(효과 없음). 선택한 사람이 이 구간에 보이면 '보정'으로 다시 지정하세요")
            Button("보정…") { app.beginCorrection(obj.id) }
                .help("현재 프레임에서 선택한 사람을 다시 지정하고 이 구간을 재분석합니다")
                .buttonStyle(.borderedProminent)
        }
        .disabled(app.busy)
        .font(.callout)
        .padding(10)
        .background(Color.yellow.opacity(0.15))
        .overlay(Rectangle().frame(height: 2).foregroundStyle(.yellow), alignment: .bottom)
    }
}

struct DraftBar: View {
    @EnvironmentObject var app: AppModel
    let draft: PromptDraft

    var body: some View {
        let color = Color(nsColor: ObjectPalette.nsColor(draft.obj))
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Circle().fill(color).frame(width: 12, height: 12)
                Text(draft.isNew ? "인물 \(draft.obj) 선택 — 프레임 \(draft.frame)" : "인물 \(draft.obj) 보정 — 프레임 \(draft.frame)").bold()
                Spacer()
                Button("다시 지정") { app.clearDraftPrompt() }.disabled(!draft.hasPrompt)
                Button("취소") { app.cancelDraft() }
                Button(draft.isNew ? "이 마스크로 추적" : "이 구간 재분석") { app.confirmDraft() }
                    .keyboardShortcut(.return, modifiers: [])
                    .buttonStyle(.borderedProminent)
                    .disabled(!draft.canConfirm || app.busy || draft.rangeLo > draft.frame || draft.frame > draft.rangeHi)
            }
            HStack(spacing: 12) {
                if !(draft.rangeLo...draft.rangeHi).contains(draft.frame) {
                    Text("현재 프레임이 추적 범위 밖입니다. 범위 안의 프레임으로 이동하거나 범위를 바꾸세요.").foregroundStyle(.orange)
                } else if !draft.hasPrompt {
                    Text("노란 얼굴 박스 클릭, 또는 드래그로 박스 / 클릭 = 포함 점 / ⌥클릭 = 제외 점(옆 사람)").foregroundStyle(.secondary)
                } else if let err = draft.previewError {
                    Text("미리보기 오류: \(err)").foregroundStyle(.red)
                } else if draft.previewKey != draft.key {
                    ProgressView().controlSize(.small); Text("마스크 계산 중…").foregroundStyle(.secondary)
                } else if !draft.previewPresent {
                    Text("이 프롬프트로는 인물이 잡히지 않습니다. 박스/점을 바꿔 보세요.").foregroundStyle(.orange)
                } else {
                    Text("색칠된 영역이 가릴 대상입니다. 얼굴 전체(안경·머리 포함)가 덮였는지 확인하세요.").foregroundStyle(.secondary)
                    if let s = draft.previewScore { Text(String(format: "신뢰도 %.1f", s)).monospacedDigit().foregroundStyle(.secondary) }
                }
                Spacer()
                do {
                    Text(draft.isNew ? "추적 범위" : "재분석 범위")
                    TextField("시작", value: Binding(get: { draft.rangeLo }, set: { app.draft?.rangeLo = min(max(0, $0), draft.rangeHi); app.draft?.rangeEdited = true }), format: .number)
                        .frame(width: 70)
                    Text("–")
                    TextField("끝", value: Binding(get: { draft.rangeHi }, set: { app.draft?.rangeHi = max(min((app.project?.numFrames ?? 1) - 1, $0), draft.rangeLo); app.draft?.rangeEdited = true }), format: .number)
                        .frame(width: 70)
                }
            }
            .font(.callout)
        }
        .padding(10)
        .background(color.opacity(0.12))
        .overlay(Rectangle().frame(height: 2).foregroundStyle(color), alignment: .bottom)
    }
}

struct Transport: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        let n = app.project?.numFrames ?? 1
        HStack(spacing: 10) {
            Button { app.step(-10) } label: { Image(systemName: "backward.fill") }.help("10프레임 뒤로 (Shift+←)")
            Button { app.step(-1) } label: { Image(systemName: "backward.frame.fill") }.help("1프레임 뒤로 (←)")
            Button { app.togglePlay() } label: { Image(systemName: app.isPlaying ? "pause.fill" : "play.fill") }.help("재생/정지 (Space)")
            Button { app.step(1) } label: { Image(systemName: "forward.frame.fill") }.help("1프레임 앞으로 (→)")
            Button { app.step(10) } label: { Image(systemName: "forward.fill") }.help("10프레임 앞으로 (Shift+→)")
            Text("\(app.frame) / \(n - 1)").monospacedDigit().frame(minWidth: 110)
            Text(app.project?.timecode(app.frame) ?? "").monospacedDigit().foregroundStyle(.secondary)
            Divider().frame(height: 16)
            Button { app.setWorkStart() } label: { Image(systemName: "bracket.square.left") }
                .help("현재 프레임을 사용 구간 시작으로 (I)")
            Button { app.setWorkEnd() } label: { Image(systemName: "bracket.square.right") }
                .help("현재 프레임을 사용 구간 끝으로 (O)")
            if let p = app.project, p.hasWorkRange {
                Text("사용 구간 \(p.timecode(p.workRange.lowerBound))–\(p.timecode(p.workRange.upperBound))")
                    .monospacedDigit().foregroundStyle(.secondary)
                Button { app.clearWorkRange() } label: { Image(systemName: "xmark.circle") }
                    .help("사용 구간 해제 (영상 전체)")
            }
            Spacer()
            Toggle("얼굴 표시", isOn: $app.showFaces)
                .onChange(of: app.showFaces) { _, on in if on { app.requestFaces(app.frame) } else { app.faces = [] } }
        }
        .buttonStyle(.borderless)
        .padding(.horizontal, 10)
    }
}

/// Arrow keys / space for frame stepping (only while no text field has focus).
struct KeyHandler: NSViewRepresentable {
    @EnvironmentObject var app: AppModel

    func makeNSView(context: Context) -> NSView {
        let v = NSView()
        context.coordinator.monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak v] e in
            // Only keys typed into the editor window itself: never while a text field has focus,
            // a save/open panel or an alert/sheet is up (an I/O press there must not silently
            // change the work range behind a confirmation), or another window is key.
            guard let win = v?.window, e.window === win, NSApp.modalWindow == nil, win.attachedSheet == nil,
                  !(win.firstResponder is NSText), app.renderConfirmation == nil, app.alertMessage == nil,
                  app.infoMessage == nil else { return e }
            let shift = e.modifierFlags.contains(.shift)
            switch e.keyCode {
            case 123: app.step(shift ? -10 : -1); return nil
            case 124: app.step(shift ? 10 : 1); return nil
            case 49 where app.mode == .edit: app.togglePlay(); return nil
            case 34 where app.mode == .edit && !app.busy: app.setWorkStart(); return nil  // I
            case 31 where app.mode == .edit && !app.busy: app.setWorkEnd(); return nil    // O
            default: return e
            }
        }
        return v
    }

    func updateNSView(_ nsView: NSView, context: Context) {}

    static func dismantleNSView(_ nsView: NSView, coordinator: Coordinator) {
        if let m = coordinator.monitor { NSEvent.removeMonitor(m) }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }
    final class Coordinator { var monitor: Any? }
}

// MARK: result

struct ResultView: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        VStack(spacing: 6) {
            if let player = app.resultPlayer {
                VideoPlayer(player: player)
            }
            HStack {
                Text(app.showingOriginal ? "원본 재생 중" : "결과 재생 중: \(app.lastOutput?.lastPathComponent ?? "")")
                    .foregroundStyle(app.showingOriginal ? .orange : .primary)
                Spacer()
                Button(app.showingOriginal ? "결과 보기" : "원본과 비교") { app.toggleOriginal() }
                Button("이 지점 보정하기") { app.editAtPlayerTime() }
                    .help("재생을 멈추고 같은 프레임을 편집 화면에서 엽니다")
                Button("Finder에서 보기") { if let u = app.lastOutput { NSWorkspace.shared.activateFileViewerSelecting([u]) } }
            }
            .padding(.horizontal, 10).padding(.bottom, 6)
        }
    }
}

// MARK: status

struct StatusBar: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        HStack(spacing: 10) {
            switch app.engineState {
            case .starting: ProgressView().controlSize(.small); Text("엔진 시작 중…")
            case .ready(let device): Circle().fill(.green).frame(width: 8, height: 8); Text("엔진 준비됨 (\(device))")
            case .failed(let msg):
                Circle().fill(.red).frame(width: 8, height: 8)
                Text("엔진 오류").help(msg)
                Button("엔진 다시 시작") { app.startEngine() }
            }
            if let job = app.job {
                Divider().frame(height: 14)
                Text(job.label)
                if let f = job.fraction {
                    ProgressView(value: f).frame(width: 200)
                    Text("\(Int(f * 100))%").monospacedDigit()
                    if job.total > 0 {
                        Text("\(job.done.formatted()) / \(job.total.formatted()) \(job.unit)").monospacedDigit().foregroundStyle(.secondary)
                    }
                    if let r = job.rateText {
                        Text(r).monospacedDigit().foregroundStyle(.secondary)
                    }
                    if let eta = job.etaSeconds {
                        Text("남은 시간 약 \(formatDuration(eta))").monospacedDigit().foregroundStyle(.secondary)
                    } else if job.done == 0 {
                        Text("모델·프레임 불러오는 중…").foregroundStyle(.secondary)
                    }
                } else {
                    ProgressView().controlSize(.small)
                }
                if job.cancellable && job.requestID != nil { Button("취소") { app.cancelJob() } }
            }
            Spacer()
        }
        .font(.callout)
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(.bar)
    }
}

/// Media time as m:ss.s (e.g. 2:05.3).
func formatClock(_ s: Double) -> String {
    let t = max(0, s)
    let m = Int(t) / 60
    return String(format: "%d:%04.1f", m, t - Double(m * 60))
}

func formatDuration(_ s: Double) -> String {
    let s = Int(s.rounded())
    if s < 60 { return "\(s)초" }
    if s < 3600 { return "\(s / 60)분 \(s % 60)초" }
    return "\(s / 3600)시간 \((s % 3600) / 60)분"
}
