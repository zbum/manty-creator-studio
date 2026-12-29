import SwiftUI

/// Tool switcher in the window toolbar, in work order: home, then one group per stage
/// (shooting, before the edit, after the edit).
struct ToolPicker: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        HStack(spacing: 10) {
            Button { app.tool = .home } label: { Image(systemName: AppModel.Tool.home.symbol) }
                .help("작업 순서 (⌘0)")
                .buttonStyle(.bordered)
                .tint(app.tool == .home ? .accentColor : nil)
            ForEach(AppModel.Stage.allCases) { stage in
                HStack(spacing: 4) {
                    Text(stage.title).font(.caption).foregroundStyle(.secondary).fixedSize()
                    group(AppModel.Tool.allCases.filter { $0.stage == stage })
                }
            }
        }
        .help("작업 도구 전환 (⌘0–⌘6)")
    }

    private func group(_ tools: [AppModel.Tool]) -> some View {
        Picker("", selection: Binding<AppModel.Tool?>(get: { tools.contains(app.tool) ? app.tool : nil },
                                                      set: { if let t = $0 { app.tool = t } })) {
            ForEach(tools) { t in Text(t.rawValue).tag(Optional(t)) }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .fixedSize()
    }
}

/// The file the clip tools work on, in the toolbar.
struct OpenedFileBadge: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        HStack(spacing: 6) {
            if let url = app.mediaURL {
                Image(systemName: app.project != nil ? "film" : "waveform").foregroundStyle(.secondary)
                Text(url.lastPathComponent).lineLimit(1).truncationMode(.middle).frame(maxWidth: 240)
                    .help(url.path)
            } else {
                Text("열린 파일 없음").foregroundStyle(.secondary)
            }
            Button { openPanel(app) } label: { Image(systemName: "folder") }
                .help("영상 또는 오디오 파일 열기 (⌘O)")
                .disabled(!engineReady(app) || app.busy)
        }
        .fixedSize()
        .opacity(app.tool.usesClip ? 1 : 0.45)
    }
}

/// Engine stderr and app events; shared by every tool.
struct EngineLogView: View {
    @EnvironmentObject var app: AppModel
    @State private var expanded = false

    var body: some View {
        DisclosureGroup("엔진 로그", isExpanded: $expanded) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 1) {
                        ForEach(app.log.suffix(200)) { l in
                            Text(l.text).font(.system(size: 10, design: .monospaced))
                                .lineLimit(nil).fixedSize(horizontal: false, vertical: true)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled).id(l.id)
                        }
                    }
                }
                .frame(height: 180)
                .onChange(of: app.log.last?.id) { _, id in if let id { proxy.scrollTo(id, anchor: .bottom) } }
            }
        }
    }
}

/// The opened clip (shared by the clip tools), with the open button.
struct ClipSummary: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Image(systemName: app.audioFile != nil ? "waveform" : "film").foregroundStyle(.secondary)
            if let a = app.audioFile {
                VStack(alignment: .leading, spacing: 3) {
                    Text(a.url.lastPathComponent).bold().lineLimit(1).truncationMode(.middle)
                    Text("오디오 파일 · \(formatDuration(a.duration)) · \(a.sampleRate) Hz · \(a.channels)채널"
                         + (a.timecode.map { " · TC \($0)" } ?? ""))
                        .font(.caption).foregroundStyle(.secondary)
                }
            } else if let p = app.project {
                VStack(alignment: .leading, spacing: 3) {
                    Text(p.video.lastPathComponent).bold().lineLimit(1).truncationMode(.middle)
                    Text("\(formatDuration(Double(p.numFrames) / max(p.fps, 1))) · \(Int(p.displaySize.width))×\(Int(p.displaySize.height)) · \(String(format: "%.2f", p.fps)) fps")
                        .font(.caption).foregroundStyle(.secondary)
                    if p.hasWorkRange {
                        Text("사용 구간 \(p.timecode(p.workRange.lowerBound))–\(p.timecode(p.workRange.upperBound)) (모자이크 화면에서 I / O로 변경)")
                            .font(.caption).foregroundStyle(.cyan)
                    }
                }
            } else {
                Text("열린 파일이 없습니다 — 영상 또는 오디오 파일을 여세요").foregroundStyle(.secondary)
            }
            Spacer()
            Button(app.mediaURL == nil ? "파일 열기…" : "다른 파일 열기…") { openPanel(app) }
                .disabled(!engineReady(app) || app.busy)
        }
        .padding(14)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }
}

/// A tool that is planned but not built yet: says so plainly and what it will do.
struct PlannedToolView: View {
    let tool: AppModel.Tool

    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: tool.symbol).font(.system(size: 52)).foregroundStyle(.secondary)
            Text(tool.rawValue).font(.largeTitle.bold())
            Text("아직 만들지 않은 도구입니다 — \(Self.stage[tool] ?? "")에서 추가합니다.")
                .foregroundStyle(.orange)
            VStack(alignment: .leading, spacing: 6) {
                ForEach(Self.plan[tool] ?? [], id: \.self) { line in
                    Label(line, systemImage: "circle.dashed").foregroundStyle(.secondary)
                }
            }
            .padding(.top, 4)
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    static let stage: [AppModel.Tool: String] = [.subtitles: "다음 단계", .prompter: "이후 단계", .routeMap: "이후 단계"]
    static let plan: [AppModel.Tool: [String]] = [
        .subtitles: ["분리한 음성 트랙을 로컬 음성 인식으로 받아쓰기 (영상은 이 Mac 밖으로 나가지 않음)",
                     "원본 타임코드에 맞춘 SRT — 다빈치에 바로 가져오기",
                     "음성 강조 믹스 WAV 자동 출력 (오디오 도구)"],
        .prompter: ["MantyCue의 Mac 기능: 대본 프롬프터 + 4K 동시 녹화",
                    "음성 인식으로 읽는 위치 따라 스크롤, 원고 관리",
                    "iPhone/iPad는 기존 MantyCue 앱 사용"],
        .routeMap: ["출발 → 경유 → 도착 경로가 그려지며 카메라가 따라가는 지도 영상",
                    "GoPro 클립의 GPS로 장소 자동 추출",
                    "4K 렌더 (로컬, MapKit)"],
    ]
}
