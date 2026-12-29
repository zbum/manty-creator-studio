import SwiftUI

/// Tool switcher in the window toolbar: the clip tools (one opened file) apart from the
/// stand-alone ones.
struct ToolPicker: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        HStack(spacing: 14) {
            group(AppModel.Tool.allCases.filter(\.usesClip), help: "열린 파일 하나로 작업하는 도구")
            group(AppModel.Tool.allCases.filter { !$0.usesClip }, help: "따로 쓰는 도구")
        }
        .help("작업 도구 전환 (⌘1–⌘5)")
    }

    private func group(_ tools: [AppModel.Tool], help: String) -> some View {
        Picker(help, selection: Binding<AppModel.Tool?>(get: { tools.contains(app.tool) ? app.tool : nil },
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

/// Audio: separate the clip's sound into speech / effects / music for DaVinci.
struct AudioWorkspace: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("오디오").font(.largeTitle.bold())
                Text("배경음악 제거(저작권 음악 회피)와 음성 강조. 클립의 소리를 로컬 AI로 음성·현장음·음악으로 나눕니다. 소리는 이 Mac 밖으로 나가지 않습니다.")
                    .foregroundStyle(.secondary)
                ClipSummary()

                GroupBox {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Button { audioPanel(app) } label: {
                                Label("오디오 분리 내보내기…", systemImage: "waveform").padding(.horizontal, 6)
                            }
                            .controlSize(.large)
                            .disabled(app.mediaURL == nil || app.busy || app.draft != nil)
                            Spacer()
                        }
                        if app.draft != nil {
                            HStack {
                                Label("모자이크에서 인물을 지정하는 중입니다 — 확정하거나 취소한 뒤 분리할 수 있습니다", systemImage: "exclamationmark.circle")
                                    .font(.callout).foregroundStyle(.orange)
                                Button("모자이크로 가기") { app.tool = .mosaic }
                            }
                        }
                        Text(app.project?.hasWorkRange == true
                             ? "사용 구간(±0.5초)만 분리하고 나머지는 무음 · 실시간의 약 4배 속도"
                             : app.audioFile != nil
                                ? "파일 전체를 원본과 같은 길이의 WAV 3개로 · 실시간의 약 4배 속도"
                                : "원본과 같은 길이·타임코드의 WAV 3개 · 실시간의 약 4배 속도 · 인물 추적은 필요 없습니다")
                            .font(.caption).foregroundStyle(.secondary)
                        Divider()
                        outputRow("_speech.wav", "음성", "말소리만. 음성 강조는 이 트랙을 키웁니다.")
                        outputRow("_effects.wav", "현장음", "발소리·바람·주변 소리.")
                        outputRow("_music.wav", "음악", "매장·거리 음악. 저작권 문제를 피하려면 이 트랙을 끕니다.")
                    }
                    .padding(6)
                } label: { Label("분리", systemImage: "square.3.layers.3d") }

                GroupBox {
                    VStack(alignment: .leading, spacing: 6) {
                        step(1, "미디어 풀에 원본 클립과 WAV 3개를 가져옵니다.")
                        step(2, "모두 선택 → 오른쪽 클릭 → Auto Sync Audio → Based on Timecode.")
                        step(3, "Fairlight 페이지에서 음악 트랙을 끄고(M), 음성은 +3~6 dB, 현장음은 −6 dB 정도로 맞춥니다.")
                    }
                    .padding(6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                } label: { Label("다빈치 리졸브에서", systemImage: "slider.horizontal.3") }

                EngineLogView()
            }
            .padding(24)
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
    }

    private func outputRow(_ suffix: String, _ name: String, _ note: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(name).bold().frame(width: 52, alignment: .leading)
            Text(suffix).font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary).frame(width: 110, alignment: .leading)
            Text(note).font(.callout)
        }
    }

    private func step(_ n: Int, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("\(n)").font(.caption.bold()).frame(width: 18, height: 18).background(Circle().fill(.quaternary))
            Text(text)
        }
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

    static let stage: [AppModel.Tool: String] = [.subtitles: "2단계", .prompter: "3단계", .routeMap: "4단계"]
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
