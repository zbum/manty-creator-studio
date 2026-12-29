import SwiftUI
import UniformTypeIdentifiers

/// Pick a DaVinci timeline export (.otio / .fcpxml) and import it.
@MainActor func timelinePanel(_ app: AppModel) {
    let p = NSOpenPanel()
    p.allowedContentTypes = ["otio", "fcpxml", "fcpxmld"].compactMap { UTType(filenameExtension: $0) }
    p.allowsOtherFileTypes = false
    p.treatsFilePackagesAsDirectories = false
    p.message = "다빈치에서 File > Export > Timeline으로 내보낸 .otio(권장) 또는 .fcpxml 파일을 고르세요."
    if p.runModal() == .OK, let url = p.url { app.importTimeline(url) }
}

/// Home: a travel video's work order, what is done and what comes next.
struct WorkflowHome: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("작업 순서").font(.largeTitle.bold())
                Text("촬영한 영상을 다빈치 리졸브에서 편집하는 흐름에 맞춰 순서대로 진행합니다. 모든 분석은 이 Mac 안에서만 합니다.")
                    .foregroundStyle(.secondary)

                step(.shoot, "대본을 보며 녹화", detail: "프롬프터로 대본을 읽으며 4K로 녹화합니다.") {
                    toolButton(.prompter, "프롬프터")
                }

                step(.beforeEdit, "소리 정리 — 편집하기 전에",
                     detail: "배경음악을 빼고 목소리를 키운 파일로 편집하면 저작권 음악 걱정 없이 컷을 고를 수 있습니다. 클립의 소리를 한 번 분석하면 음량을 들어 보며 조절하고, 소리를 바꾼 새 파일을 만듭니다(원본과 같은 길이·타임코드).",
                     status: soundStatus) {
                    toolButton(.audio, "소리 정리")
                }

                handoff("다빈치에서 편집",
                        "평소처럼 편집합니다. 편집이 끝나면 다빈치에서 File > Export > Timeline으로 타임라인을 .otio(권장) 또는 .fcpxml로 내보냅니다.")

                step(.afterEdit, "편집한 타임라인 가져오기 → 모자이크 · 자막",
                     detail: "가져온 타임라인에서 실제로 쓴 클립과 구간만 처리합니다. 클립을 열면 쓴 구간이 사용 구간으로 잡혀, 인물 추적과 확인을 시청자가 볼 부분에만 하면 됩니다.",
                     status: timelineStatus) {
                    Button { timelinePanel(app) } label: { Label("타임라인 가져오기…", systemImage: "square.and.arrow.down") }
                        .buttonStyle(.borderedProminent)
                        .disabled(!app.engineReady)
                    if app.timeline != nil { toolButton(.timeline, "타임라인 보기") }
                    toolButton(.mosaic, "모자이크")
                    toolButton(.subtitles, "자막")
                    toolButton(.routeMap, "동선 지도")
                }

                handoff("다빈치로 돌려보내기",
                        "모자이크 결과는 원본과 같은 길이·타임코드라 다빈치에서 원본 클립 대신 바꿔 쓰면 됩니다(미디어 풀에서 클립 오른쪽 클릭 → Replace Clip, 또는 매트로 붙이기). 자막은 SRT를 타임라인에 가져옵니다.")
            }
            .padding(28)
            .frame(maxWidth: 820, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
    }

    private var soundStatus: String? {
        guard app.tool.usesClip || app.mediaURL != nil else { return nil }
        if let url = app.mediaURL {
            return app.soundAnalysis != nil ? "\(url.lastPathComponent): 소리 분석됨" : "\(url.lastPathComponent): 소리 분석 전"
        }
        return nil
    }

    private var timelineStatus: String? {
        guard let t = app.timeline else { return "아직 가져온 타임라인이 없습니다" }
        let missing = t.files.filter { !$0.exists }.count
        return "\(t.name) — 클립 \(t.clips.count)개 · 파일 \(t.files.count)개"
            + (missing > 0 ? " · 찾을 수 없는 파일 \(missing)개" : "")
    }

    private func toolButton(_ t: AppModel.Tool, _ title: String) -> some View {
        Button { app.tool = t } label: { Label(title, systemImage: t.symbol) }
    }

    private func step<Actions: View>(_ stage: AppModel.Stage, _ title: String, detail: String, status: String? = nil,
                                     @ViewBuilder actions: () -> Actions) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Text(String(stage.title.prefix(1))).font(.title.bold()).foregroundStyle(Color.accentColor).frame(width: 30)
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .firstTextBaseline) {
                    Text(stage.title.dropFirst(2)).font(.caption.bold()).foregroundStyle(.secondary)
                    Text(title).font(.title3.bold())
                }
                Text(detail).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if let status { Label(status, systemImage: "info.circle").font(.callout) }
                HStack { actions() }
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }

    private func handoff(_ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: "arrow.down").font(.title3).foregroundStyle(.secondary).frame(width: 30)
            VStack(alignment: .leading, spacing: 4) {
                Text(title).bold()
                Text(text).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 14)
    }
}

/// After the edit: the imported DaVinci timeline, laid out like the editor (tracks, clips at
/// their timeline position). Selecting a clip shows its file and the part the edit uses; it opens
/// in a tool with that part as the work range.
struct TimelineWorkspace: View {
    @EnvironmentObject var app: AppModel
    @State private var selected: Int?
    @State private var zoom: Double = 1

    var body: some View {
        if let t = app.timeline {
            VStack(spacing: 0) {
                header(t)
                Divider()
                HSplitView {
                    tracks(t).frame(minWidth: 500)
                    inspector(t).frame(minWidth: 260, idealWidth: 300, maxWidth: 380)
                }
            }
        } else {
            VStack(spacing: 14) {
                Image(systemName: AppModel.Tool.timeline.symbol).font(.system(size: 48)).foregroundStyle(.secondary)
                Text("편집한 타임라인을 가져오세요").font(.title3)
                Text("다빈치에서 File > Export > Timeline → .otio(권장) 또는 .fcpxml로 저장한 파일")
                    .foregroundStyle(.secondary)
                Button("타임라인 가져오기…") { timelinePanel(app) }
                    .buttonStyle(.borderedProminent).disabled(!app.engineReady)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func header(_ t: ImportedTimeline) -> some View {
        HStack(spacing: 12) {
            Image(systemName: "film.stack")
            Text(t.name).bold()
            Text("\(formatClock(t.span)) · \(String(format: "%.2f", t.fps)) fps · 클립 \(t.clips.count)개 · 파일 \(t.files.count)개")
                .font(.callout).foregroundStyle(.secondary)
            Spacer()
            Text("확대").font(.caption).foregroundStyle(.secondary)
            Slider(value: $zoom, in: 1...12).frame(width: 120)
            Button("다시 읽기") { selected = nil; app.importTimeline(t.source) }.help("다빈치에서 다시 내보낸 같은 파일을 다시 읽습니다")
            Button("다른 타임라인…") { selected = nil; timelinePanel(app) }
        }
        .padding(.horizontal, 12).padding(.vertical, 8)
    }

    // MARK: tracks

    private func tracks(_ t: ImportedTimeline) -> some View {
        GeometryReader { geo in
            let laneW = max(200, (geo.size.width - laneHeaderWidth) * zoom)
            ScrollView([.horizontal, .vertical]) {
                VStack(alignment: .leading, spacing: 2) {
                    ruler(t, width: laneW)
                    ForEach(t.tracks, id: \.self) { name in lane(t, name, width: laneW) }
                }
                .padding(.bottom, 8)
            }
        }
        .background(Color.black.opacity(0.25))
    }

    private func x(_ t: ImportedTimeline, _ s: Double, _ w: CGFloat) -> CGFloat {
        CGFloat((s - t.start) / max(t.span, 0.001)) * w
    }

    private func ruler(_ t: ImportedTimeline, width: CGFloat) -> some View {
        HStack(spacing: 0) {
            Color.clear.frame(width: laneHeaderWidth, height: 20)
            Canvas { ctx, size in
                let d = max(t.span, 1)
                let target = d / Double(max(1, Int(width / 90)))
                let step = [1.0, 2, 5, 10, 15, 30, 60, 120, 300, 600].first { $0 >= target } ?? 600
                var s = 0.0
                while s <= d {
                    let px = CGFloat(s / d) * size.width
                    ctx.stroke(Path { $0.move(to: CGPoint(x: px, y: 12)); $0.addLine(to: CGPoint(x: px, y: 20)) },
                               with: .color(.secondary), lineWidth: 1)
                    ctx.draw(Text(formatClock(s)).font(.system(size: 9)).foregroundStyle(.secondary),
                             at: CGPoint(x: px + 2, y: 6), anchor: .leading)
                    s += step
                }
            }
            .frame(width: width, height: 20)
        }
    }

    private func lane(_ t: ImportedTimeline, _ name: String, width: CGFloat) -> some View {
        let clips = t.clips.filter { $0.track == name }
        let audio = name.hasPrefix("A")
        return HStack(spacing: 0) {
            Text(name).bold().frame(width: laneHeaderWidth - 16, alignment: .leading).padding(.horizontal, 8)
                .frame(height: audio ? 34 : 46).background(.background.opacity(0.6))
            ZStack(alignment: .topLeading) {
                Color.gray.opacity(0.1)
                ForEach(clips) { c in
                    let x0 = x(t, c.record.lowerBound, width), x1 = x(t, c.record.upperBound, width)
                    clipBlock(c, audio: audio)
                        .frame(width: max(2, x1 - x0), height: audio ? 30 : 42)
                        .offset(x: x0, y: 2)
                        .onTapGesture { selected = c.id }
                }
            }
            .frame(width: width, height: audio ? 34 : 46)
        }
    }

    private func clipBlock(_ c: ImportedTimeline.Clip, audio: Bool) -> some View {
        let base: Color = !c.exists ? .red : audio ? .teal : .blue
        return RoundedRectangle(cornerRadius: 3)
            .fill(base.opacity(selected == c.id ? 0.95 : 0.6))
            .overlay(RoundedRectangle(cornerRadius: 3).stroke(selected == c.id ? Color.white : .clear, lineWidth: 2))
            .overlay(alignment: .leading) {
                Text(c.name).font(.caption2).lineLimit(1).padding(.horizontal, 4).foregroundStyle(.white)
            }
            .help("\(c.name)\n\(c.path ?? "파일 아님")\n원본 \(formatClock(c.source.lowerBound))–\(formatClock(c.source.upperBound))"
                  + (c.exists ? "" : "\n파일을 찾을 수 없습니다"))
    }

    // MARK: inspector

    private func inspector(_ t: ImportedTimeline) -> some View {
        List {
            if let id = selected, let c = t.clips.first(where: { $0.id == id }) {
                Section("선택한 클립") {
                    Text(c.name).bold()
                    LabeledContent("트랙", value: c.track)
                    LabeledContent("타임라인", value: "\(formatClock(c.record.lowerBound - t.start))–\(formatClock(c.record.upperBound - t.start))")
                    LabeledContent("원본 구간", value: "\(formatClock(c.source.lowerBound))–\(formatClock(c.source.upperBound))")
                    if let f = t.file(c.path) { fileActions(f, onVideo: t.clips.contains { $0.path == f.path && !$0.isAudio }) } else { Text("파일이 아닌 항목(타이틀·생성기)").foregroundStyle(.secondary) }
                }
            }
            if !t.warnings.isEmpty {
                Section("주의") {
                    ForEach(t.warnings, id: \.self) { Label($0, systemImage: "exclamationmark.triangle").font(.caption) }
                }
            }
            Section("쓴 파일 (\(t.files.count))") {
                ForEach(t.files) { f in
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Image(systemName: f.exists ? "film" : "exclamationmark.triangle.fill")
                                .foregroundStyle(f.exists ? Color.secondary : Color.red)
                            Text(f.name).lineLimit(1).truncationMode(.middle)
                        }
                        Text("쓴 길이 \(formatClock(f.usedSeconds)) · 구간 \(f.used.count)개" + (f.exists ? "" : " · 파일을 찾을 수 없음"))
                            .font(.caption).foregroundStyle(f.exists ? Color.secondary : Color.red)
                    }
                    .contentShape(Rectangle())
                    .onTapGesture { selected = t.clips.first { $0.path == f.path }?.id }
                }
            }
        }
    }

    @ViewBuilder private func fileActions(_ f: ImportedTimeline.File, onVideo: Bool) -> some View {
        Text(f.path).font(.caption).foregroundStyle(.secondary).lineLimit(3).truncationMode(.middle)
        if let lo = f.used.first?.lowerBound, let hi = f.used.last?.upperBound {
            Text("이 파일에서 쓴 부분: \(formatClock(lo))–\(formatClock(hi))" + (f.used.count > 1 ? " (구간 \(f.used.count)개를 묶음)" : ""))
                .font(.caption)
        }
        if !f.exists {
            Text("파일을 찾을 수 없습니다. 다빈치에서 미디어 위치를 확인하세요.").font(.caption).foregroundStyle(.red)
        }
        HStack {
            Button { app.openFromTimeline(f, in: .mosaic) } label: { Label("모자이크", systemImage: AppModel.Tool.mosaic.symbol) }
                .help(onVideo ? "이 파일을 열고, 편집에서 쓴 부분을 사용 구간으로 잡습니다" : "오디오 트랙에만 쓴 파일입니다")
                .disabled(!onVideo)
            Button { app.openFromTimeline(f, in: .audio) } label: { Label("소리", systemImage: AppModel.Tool.audio.symbol) }
        }
        .disabled(!f.exists || app.busy || app.draft != nil)
    }
}
