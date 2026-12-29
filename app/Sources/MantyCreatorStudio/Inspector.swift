import SwiftUI

/// Right of the mosaic viewer, like an editor's inspector: the clip, the tracking model, the
/// effect and the outputs. The people to hide are lanes in the timeline below the viewer.
struct MosaicInspector: View {
    @EnvironmentObject var app: AppModel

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

            Section { EngineLogView() }
        }
        .listStyle(.sidebar)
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
