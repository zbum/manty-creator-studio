import SwiftUI

struct Sidebar: View {
    @EnvironmentObject var app: AppModel
    @State private var showLog = false

    var body: some View {
        List {
            Section("영상") {
                if let p = app.project {
                    Text(p.video.lastPathComponent).bold().lineLimit(1).truncationMode(.middle)
                    if p.hasWorkRange {
                        Text("사용 구간 \(p.workRange.lowerBound)–\(p.workRange.upperBound) (\(p.workRange.count)프레임, \(formatDuration(Double(p.workRange.count) / max(p.fps, 1))))")
                            .font(.caption).foregroundStyle(.cyan)
                    } else {
                        Text("사용 구간: 전체 — 쓸 부분만 I / O 키로 지정하면 추적 시간이 줄어듭니다")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Text("\(Int(p.displaySize.width))×\(Int(p.displaySize.height)) · \(String(format: "%.2f", p.fps)) fps · \(p.numFrames)프레임")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Button("영상 열기…") { openPanel(app) }.disabled(!engineReady(app) || app.busy)
            }

            Section("가릴 인물") {
                if app.objects.isEmpty && app.draft == nil {
                    Text("아직 없습니다. 아래 버튼으로 추가한 뒤 화면에서 사람을 지정하세요.").font(.caption).foregroundStyle(.secondary)
                }
                ForEach(app.objects) { o in ObjectRow(obj: o) }
                if app.objects.contains(where: { !$0.suspects.isEmpty }) {
                    Button { app.gotoNextSuspect() } label: { Label("다음 확인 필요 구간", systemImage: "exclamationmark.triangle") }
                        .disabled(app.draft != nil)
                }
                if let d = app.draft, d.isNew {
                    HStack {
                        Circle().fill(Color(nsColor: ObjectPalette.nsColor(d.obj))).frame(width: 10, height: 10)
                        Text("인물 \(d.obj) — 지정 중…").italic()
                    }
                }
                Button { app.beginNewObject() } label: { Label("인물 추가", systemImage: "person.crop.rectangle.badge.plus") }
                    .disabled(app.project == nil || app.busy || app.draft != nil)
            }

            Section("추적 모델") {
                Picker("모델", selection: $app.model) {
                    Text("tiny (가장 빠름)").tag("tiny")
                    Text("small (권장)").tag("small")
                    Text("base+").tag("base_plus")
                    Text("large (가장 느림)").tag("large")
                }
                .disabled(app.busy)
            }

            Section("효과") {
                Picker("종류", selection: $app.effect.effect) {
                    Text("모자이크").tag("mosaic"); Text("블러").tag("blur")
                }
                Picker("영역", selection: $app.effect.region) {
                    Text("인물 마스크").tag("mask"); Text("타원").tag("ellipse"); Text("사각형").tag("rect")
                }
                if app.effect.effect == "mosaic" {
                    LabeledSlider(title: "모자이크 크기", value: $app.effect.blockPx, range: 8...160, format: "%.0f px")
                } else {
                    LabeledSlider(title: "블러 강도", value: $app.effect.blurSigma, range: 5...120, format: "%.0f px")
                }
                LabeledSlider(title: "확장", value: $app.effect.expand, range: 0...0.5, format: "%.2f")
                LabeledSlider(title: "가장자리 부드럽게", value: $app.effect.featherPx, range: 0...60, format: "%.0f px")
                Picker("코덱", selection: $app.effect.codec) {
                    Text("HEVC").tag("hevc"); Text("H.264 (8bit 원본만)").tag("h264")
                }
                let cantOutput = app.objects.isEmpty || app.busy || app.draft != nil || app.objects.contains { $0.error != nil }
                HStack {
                    Button { savePanel(app) } label: { Label("렌더…", systemImage: "film.stack") }
                        .buttonStyle(.borderedProminent)
                        .help("모자이크/블러를 입힌 영상 (원본과 같은 길이·타임코드: 편집 프로그램에서 원본 대신 교체)")
                    Button { savePanel(app, kind: .matte) } label: { Label("매트 내보내기…", systemImage: "circle.lefthalf.filled") }
                        .help("가릴 영역만 흑백 ProRes로 저장 (다빈치에서 원본 클립의 매트로 사용, 효과는 다빈치에서)")
                }
                .disabled(cantOutput)
                if let p = app.project, p.hasWorkRange {
                    Text("사용 구간(\(p.workRange.lowerBound)–\(p.workRange.upperBound)) 밖은 효과 없이 원본 그대로 / 매트는 검정")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if app.lastOutput != nil {
                    Button("마지막 결과 보기") { app.showResult() }
                }
            }

            Section("오디오 (음악 제거·음성 강조)") {
                Button { audioPanel(app) } label: { Label("오디오 분리 내보내기…", systemImage: "waveform") }
                    .help("소리를 음성·현장음·음악 WAV 3개로 나눕니다 (로컬 AI, 인물 추적 없이도 가능). 다빈치에서 음악 트랙을 끄고 음성·현장음 크기를 조절하세요.")
                    .disabled(app.project == nil || app.busy || app.draft != nil)
                Text(app.project?.hasWorkRange == true
                     ? "사용 구간(±0.5초)만 분리, 나머지는 무음 · 실시간의 약 4배 속도"
                     : "타임코드 포함 WAV 3개 · 실시간의 약 4배 속도 (I/O로 사용 구간을 정하면 그 부분만)")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section {
                DisclosureGroup("엔진 로그", isExpanded: $showLog) {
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
        .listStyle(.sidebar)
    }
}

struct ObjectRow: View {
    @EnvironmentObject var app: AppModel
    let obj: TrackedObject

    var body: some View {
        let n = max(app.project?.numFrames ?? 1, 1)
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Circle().fill(Color(nsColor: ObjectPalette.nsColor(obj.id))).frame(width: 10, height: 10)
                Text("인물 \(obj.id)").bold()
                Spacer()
                Button("보정") { app.beginCorrection(obj.id) }
                    .help("현재 프레임에서 이 인물을 다시 지정하고, 현재 프레임이 속한 구간을 재분석합니다")
                    .disabled(app.busy || app.draft != nil || obj.error != nil)
                Button(role: .destructive) { app.deleteObject(obj.id) } label: { Image(systemName: "trash") }
                    .disabled(app.busy)
            }
            if let err = obj.error {
                Text(err).font(.caption).foregroundStyle(.red)
            } else {
                let unInRange = obj.unanalysedInRange.reduce(0) { $0 + $1.count }
                Text("가림 \(obj.presentFrames * 100 / n)% · 못 찾음 \(obj.lostInRange.count)구간" + (unInRange > 0 ? " · 미분석 \(unInRange)프레임" : ""))
                    .font(.caption).foregroundStyle(unInRange > 0 ? .orange : .secondary)
            }
            if !obj.suspects.isEmpty {
                Text("확인 필요 \(obj.suspects.count)구간 — 다른 사람으로 바뀌었을 수 있음").font(.caption).foregroundStyle(.orange)
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        ForEach(obj.suspects) { s in
                            Button("\(s.range.lowerBound)–\(s.range.upperBound)") { app.setFrame(s.range.lowerBound) }
                                .font(.caption2).buttonStyle(.bordered).controlSize(.mini).tint(.yellow)
                                .help("\(s.reasonText). 클릭해서 확인: 화면 위 노란 막대에서 맞음/제외/보정")
                        }
                    }
                }
            }
            if !obj.lostInRange.isEmpty {
                Text("못 찾음 (회색, 효과 없음)").font(.caption2).foregroundStyle(.secondary)
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        ForEach(obj.lostInRange, id: \.lowerBound) { r in
                            Button("\(r.lowerBound)–\(r.upperBound)") { app.setFrame(r.lowerBound) }
                                .font(.caption2).buttonStyle(.bordered).controlSize(.mini)
                                .help("못 찾은 구간: 이 구간에 인물이 보이면 노출됩니다. 클릭해서 확인")
                        }
                    }
                }
            }
        }
        .padding(.vertical, 2)
    }
}

struct LabeledSlider: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let format: String

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack { Text(title); Spacer(); Text(String(format: format, value)).monospacedDigit().foregroundStyle(.secondary) }
            Slider(value: $value, in: range)
        }
    }
}
