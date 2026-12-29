import AVFoundation
import SwiftUI

/// Audio, laid out like an editor's audio page: the video on top, then the transport, then one
/// lane per separated track (waveform, mute / solo, fader) under a shared playhead. Playing mixes
/// the tracks live, so a fader change is heard at once; the export writes the same mix into a new
/// file (video copied as is). The WAV stems stay available for mixing in DaVinci.
struct AudioWorkspace: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        VStack(spacing: 0) {
            if app.mediaURL == nil {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        Text("오디오").font(.largeTitle.bold())
                        Text("배경음악 제거(저작권 음악 회피)와 음성 강조. 로컬 AI가 소리를 음성·현장음·음악으로 나누면, 영상을 보며 트랙별 음량을 바로 들어 보고 소리를 바꾼 새 파일을 만듭니다. 소리는 이 Mac 밖으로 나가지 않습니다.")
                            .foregroundStyle(.secondary)
                        ClipSummary()
                    }
                    .padding(24).frame(maxWidth: 760, alignment: .leading).frame(maxWidth: .infinity)
                }
            } else {
                SoundEditor(mixer: app.mixer)
            }
        }
        // again when the engine becomes free or ready: a lookup skipped while busy is retried
        .task(id: "\(app.mediaURL?.path ?? "")|\(app.busy)|\(app.engineReady)") {
            app.mixer.setMedia(video: app.project?.video, duration: app.mediaDuration)
            app.mixer.remixRange = app.remixRange
            if app.mediaURL != nil && app.soundAnalysis == nil && !app.busy { app.loadSound(separate: false) }
        }
        .onChange(of: app.remixRange) { _, r in app.mixer.remixRange = r }
        .onDisappear { app.mixer.stop() }
    }
}

private struct SoundEditor: View {
    @EnvironmentObject var app: AppModel
    @ObservedObject var mixer: SoundMixer

    private var canRun: Bool { app.mediaURL != nil && !app.busy && app.draft == nil }
    private var mediaDuration: Double { max(mixer.duration, app.mediaDuration) }

    var body: some View {
        VSplitView {
            viewer.frame(minHeight: 160, idealHeight: 380)
            VStack(spacing: 0) {
                transport
                Divider()
                lanes
                Divider()
                footer
            }
            .frame(minHeight: 300)
        }
    }

    // MARK: viewer

    @ViewBuilder private var viewer: some View {
        ZStack {
            Color.black
            if app.project != nil {
                PlayerSurface(player: mixer.video)
            } else if let f = app.audioFile {
                VStack(spacing: 8) {
                    Image(systemName: "waveform").font(.system(size: 44)).foregroundStyle(.secondary)
                    Text(f.url.lastPathComponent).foregroundStyle(.secondary)
                }
            }
        }
    }

    // MARK: transport

    private var transport: some View {
        HStack(spacing: 12) {
            Button { mixer.seek(0) } label: { Image(systemName: "backward.end.fill") }
                .help("처음으로")
            Button { mixer.toggle() } label: {
                Image(systemName: mixer.isPlaying ? "pause.fill" : "play.fill").frame(width: 18)
            }
            .keyboardShortcut(.space, modifiers: [])
            .help("재생 / 멈춤 (스페이스)")
            Text("\(formatClock(mixer.time)) / \(formatClock(mediaDuration))")
                .font(.system(.body, design: .monospaced))
            Picker("듣기", selection: $mixer.listen) {
                ForEach(SoundMixer.Listen.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented).labelsHidden().frame(width: 160)
            .help("원본 소리와 바꾼 소리를 번갈아 들어 비교합니다")
            Spacer()
            Button("기본값") { app.remixGains = RemixGains(); mixer.solo = [] }
                .disabled(app.remixGains == RemixGains() && mixer.solo.isEmpty)
        }
        .disabled(app.soundAnalysis == nil)
        .buttonStyle(.borderless)
        .padding(.horizontal, 12).padding(.vertical, 8)
    }

    // MARK: lanes

    private var lanes: some View {
        ZStack {
            VStack(spacing: 1) {
                ruler
                lane("원본", "original", reference: true)
                lane("음성", "speech")
                lane("현장음", "effects")
                lane("음악", "music")
            }
            .background(Color.black.opacity(0.25))
            if app.soundAnalysis == nil { analyseOverlay }
        }
    }

    private var ruler: some View {
        HStack(spacing: 0) {
            Color.clear.frame(width: laneHeaderWidth)
            timeArea(height: 18) { ctx, size in
                let d = max(mediaDuration, 1)
                let step: Double = d > 1200 ? 120 : d > 600 ? 60 : d > 120 ? 15 : d > 30 ? 5 : 1
                var t = 0.0
                while t <= d {
                    let x = t / d * size.width
                    ctx.stroke(Path { $0.move(to: CGPoint(x: x, y: 10)); $0.addLine(to: CGPoint(x: x, y: 18)) },
                               with: .color(.secondary), lineWidth: 1)
                    ctx.draw(Text(formatClock(t)).font(.system(size: 9)).foregroundStyle(.secondary),
                             at: CGPoint(x: x + 2, y: 5), anchor: .leading)
                    t += step
                }
            }
        }
    }

    private func lane(_ title: String, _ key: String, reference: Bool = false) -> some View {
        let stem = reference ? nil : Binding(get: { app.remixGains[key] }, set: { app.remixGains[key] = $0 })
        let height: CGFloat = reference ? 36 : 58
        return HStack(spacing: 0) {
            HStack(spacing: 6) {
                Text(title).bold().frame(width: 46, alignment: .leading)
                if let stem {
                    Toggle("M", isOn: Binding(get: { !stem.wrappedValue.on }, set: { stem.wrappedValue.on = !$0 }))
                        .toggleStyle(.button).help("음소거 — 내보낼 때도 이 트랙을 뺍니다")
                    Toggle("S", isOn: Binding(get: { mixer.solo.contains(key) },
                                              set: { if $0 { mixer.solo.insert(key) } else { mixer.solo.remove(key) } }))
                        .toggleStyle(.button).help("솔로 — 듣기만 이 트랙으로(내보내기에는 영향 없음)")
                    Slider(value: stem.db, in: RemixGains.range, step: 1).controlSize(.small)
                        .disabled(!stem.wrappedValue.on)
                    Text(stem.wrappedValue.on ? String(format: "%+.0f", stem.wrappedValue.db) : "끔")
                        .monospacedDigit().font(.caption).frame(width: 26, alignment: .trailing)
                } else {
                    Text("비교용 — 위의 '원본'으로 들어 봅니다").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                }
            }
            .padding(.horizontal, 8)
            .frame(width: laneHeaderWidth, height: height)
            .background(.background.opacity(0.6))
            timeArea(height: height) { ctx, size in
                guard let w = mixer.waveforms[key], !w.peaks.isEmpty, let a = app.soundAnalysis else { return }
                let s = stem?.wrappedValue
                let on = s?.on ?? true
                let audible = on && (reference || mixer.solo.isEmpty || mixer.solo.contains(key))
                let gain = reference ? 1 : pow(10, (s?.db ?? 0) / 20)
                let color: Color = reference ? .gray
                    : key == "speech" ? .green : key == "effects" ? .teal : .orange
                let d = max(mediaDuration, 1)
                let x0 = a.offset / d * size.width, span = a.duration / d * size.width
                let mid = size.height / 2
                var path = Path()
                let n = w.peaks.count
                for (i, pk) in w.peaks.enumerated() {
                    let x = x0 + Double(i) / Double(n) * span
                    let h = min(1, Double(pk) * gain) * mid * 0.95
                    path.addRect(CGRect(x: x, y: mid - h, width: max(1, span / Double(n)), height: max(0.5, 2 * h)))
                }
                ctx.fill(path, with: .color(color.opacity(audible ? 0.85 : 0.2)))
            }
        }
    }

    /// The time area right of the lane headers: work range, playhead, click / drag to seek.
    private func timeArea(height: CGFloat, draw: @escaping (inout GraphicsContext, CGSize) -> Void) -> some View {
        GeometryReader { geo in
            Canvas { ctx, size in
                let d = max(mediaDuration, 1)
                if let r = app.remixRange {
                    let a = max(0, r.lowerBound) / d * size.width
                    let b = min(d, r.upperBound) / d * size.width
                    ctx.fill(Path(CGRect(x: 0, y: 0, width: a, height: size.height)), with: .color(.black.opacity(0.35)))
                    ctx.fill(Path(CGRect(x: b, y: 0, width: size.width - b, height: size.height)), with: .color(.black.opacity(0.35)))
                }
                draw(&ctx, size)
                let x = mixer.time / d * size.width
                ctx.fill(Path(CGRect(x: x - 0.5, y: 0, width: 1.5, height: size.height)), with: .color(.red))
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { v in
                    mixer.scrub(max(0, min(1, v.location.x / max(geo.size.width, 1))) * mediaDuration)
                }
                .onEnded { _ in mixer.endScrub() })
        }
        .frame(height: height)
    }

    private var analyseOverlay: some View {
        VStack(spacing: 8) {
            Text("소리를 음성·현장음·음악으로 나눠야 들어 보고 조절할 수 있습니다").font(.callout)
            Button {
                app.loadSound(separate: true)
            } label: {
                Label("소리 분석 (약 \(formatClock(max(1, mediaDuration / 4))))", systemImage: "waveform.badge.magnifyingglass")
            }
            .buttonStyle(.borderedProminent)
            .disabled(!canRun)
            Text("한 번만 하면 됩니다. 결과는 이 Mac에 저장해 두고 다음에 다시 씁니다.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(16)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
    }

    // MARK: footer

    private var footer: some View {
        HStack(spacing: 12) {
            if app.draft != nil {
                Label("모자이크에서 인물을 지정하는 중 — 확정하거나 취소한 뒤 진행", systemImage: "exclamationmark.circle")
                    .font(.callout).foregroundStyle(.orange)
                Button("모자이크로 가기") { app.tool = .mosaic }
            } else {
                Text(app.project?.hasWorkRange == true
                     ? "사용 구간(±0.5초)만 바꾸고 나머지는 원래 소리 — 재생도 같게 들립니다 · 어두운 부분은 원래 소리"
                     : app.audioFile != nil ? "파일 전체의 소리를 바꾼 새 WAV"
                     : "영상은 그대로 복사(재인코딩 없음), 길이·타임코드는 원본과 같음")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if app.remixGains.allMuted {
                Text("모두 끄면 무음입니다").font(.callout).foregroundStyle(.orange)
            }
            Menu("고급") {
                Button("WAV 3개로 분리 내보내기 (다빈치에서 직접 섞기)…") { audioPanel(app) }
            }
            .menuStyle(.borderlessButton).fixedSize()
            .disabled(!canRun)
            Button { mixer.stop(); remixPanel(app) } label: {
                Label(app.project != nil ? "소리 바꾼 영상 내보내기…" : "소리 바꾼 파일 내보내기…", systemImage: "square.and.arrow.up")
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
            .disabled(!canRun || app.remixGains.allMuted)
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
    }
}

/// The video, drawn by an AVPlayerLayer (no controls: the transport drives it).
struct PlayerSurface: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> NSView {
        let v = NSView()
        let layer = AVPlayerLayer(player: player)
        layer.videoGravity = .resizeAspect
        v.layer = layer
        v.wantsLayer = true
        return v
    }

    func updateNSView(_ v: NSView, context: Context) {
        (v.layer as? AVPlayerLayer)?.player = player
    }
}
