import SwiftUI

/// Width of the track headers left of the time area, shared by the mosaic and audio timelines.
let laneHeaderWidth: CGFloat = 250

/// The mosaic timeline, laid out like an editor's: a ruler, then one lane per person under a
/// shared playhead. In a lane: colour = found (gets the effect), dark grey = analysed but not found
/// (NO effect — check these), hatched = never analysed, yellow = found but not verified (may be
/// another person). Dimmed = outside the work range. Click / drag anywhere to seek.
struct PersonTimeline: View {
    @EnvironmentObject var app: AppModel

    var body: some View {
        VStack(spacing: 1) {
            HStack(spacing: 0) {
                HStack {
                    Text("인물").font(.caption.bold()).foregroundStyle(.secondary)
                    Spacer()
                    if app.objects.contains(where: { !$0.suspects.isEmpty }) {
                        Button { app.gotoNextSuspect() } label: { Label("다음 확인", systemImage: "exclamationmark.triangle") }
                            .help("다음 확인 필요 구간(노란색)으로")
                            .disabled(app.draft != nil)
                    }
                }
                .padding(.horizontal, 8)
                .frame(width: laneHeaderWidth)
                FrameTimeArea(height: 20) { ctx, size, x in rulerMarks(ctx: &ctx, size: size, x: x) }
            }
            ScrollView(.vertical) {
                VStack(spacing: 1) {
                    ForEach(app.objects) { o in PersonLane(obj: o) }
                    if let d = app.draft, d.isNew { draftLane(d) }
                    addLane
                }
            }
            .scrollIndicators(.never)  // a scroller would narrow the lanes against the ruler
        }
        .buttonStyle(.borderless)
        .background(Color.black.opacity(0.25))
    }

    private func rulerMarks(ctx: inout GraphicsContext, size: CGSize, x: (Int) -> CGFloat) {
        guard let p = app.project else { return }
        let fps = max(p.fps, 1), d = Double(p.numFrames) / fps
        let step: Double = d > 1200 ? 120 : d > 600 ? 60 : d > 120 ? 15 : d > 30 ? 5 : 1
        var t = 0.0
        while t <= d {
            let px = x(Int(t * fps))
            ctx.stroke(Path { $0.move(to: CGPoint(x: px, y: 12)); $0.addLine(to: CGPoint(x: px, y: 20)) },
                       with: .color(.secondary), lineWidth: 1)
            ctx.draw(Text(formatClock(t)).font(.system(size: 9)).foregroundStyle(.secondary),
                     at: CGPoint(x: px + 2, y: 6), anchor: .leading)
            t += step
        }
    }

    private func draftLane(_ d: PromptDraft) -> some View {
        HStack(spacing: 0) {
            HStack(spacing: 6) {
                RoundedRectangle(cornerRadius: 2).fill(Color(nsColor: ObjectPalette.nsColor(d.obj))).frame(width: 4)
                Text("인물 \(d.obj)").bold()
                Text("지정 중…").italic().foregroundStyle(.secondary)
                Spacer()
            }
            .padding(.horizontal, 8).frame(width: laneHeaderWidth, height: 40)
            .background(.background.opacity(0.6))
            FrameTimeArea(height: 40) { _, _, _ in }
        }
    }

    private var addLane: some View {
        HStack(spacing: 0) {
            HStack {
                Button { app.beginNewObject() } label: { Label("인물 추가", systemImage: "person.crop.rectangle.badge.plus") }
                    .disabled(app.project == nil || app.busy || app.draft != nil)
                Spacer()
            }
            .padding(.horizontal, 8).frame(width: laneHeaderWidth, height: 32)
            ZStack(alignment: .leading) {
                FrameTimeArea(height: 32) { _, _, _ in }
                if app.objects.isEmpty && app.draft == nil {
                    Text("가릴 사람이 없습니다 — '인물 추가'를 누르고 화면에서 사람을 지정하세요")
                        .font(.caption).foregroundStyle(.secondary).padding(.leading, 10).allowsHitTesting(false)
                } else {
                    legend.padding(.leading, 10).allowsHitTesting(false)
                }
            }
        }
    }

    private var legend: some View {
        HStack(spacing: 10) {
            swatch(.accentColor, "가림"); swatch(Color(white: 0.3), "못 찾음(효과 없음)")
            swatch(.yellow, "확인 필요"); swatch(.gray.opacity(0.4), "미분석")
        }
        .font(.caption2).foregroundStyle(.secondary)
    }

    private func swatch(_ c: Color, _ t: String) -> some View {
        HStack(spacing: 3) { RoundedRectangle(cornerRadius: 2).fill(c).frame(width: 10, height: 8); Text(t) }
    }
}

/// One person: header (colour, name, coverage, correct / delete) and the track.
private struct PersonLane: View {
    @EnvironmentObject var app: AppModel
    let obj: TrackedObject

    var body: some View {
        let n = max(app.project?.numFrames ?? 1, 1)
        let color = Color(nsColor: ObjectPalette.nsColor(obj.id))
        HStack(spacing: 0) {
            HStack(spacing: 6) {
                RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 4)
                VStack(alignment: .leading, spacing: 2) {
                    Text("인물 \(obj.id)").bold()
                    if let err = obj.error {
                        Text(err).font(.caption2).foregroundStyle(.red).lineLimit(2)
                    } else {
                        let un = obj.unanalysedInRange.reduce(0) { $0 + $1.count }
                        Text("가림 \(obj.presentFrames * 100 / n)% · 못 찾음 \(obj.lostInRange.count)"
                             + (obj.suspects.isEmpty ? "" : " · 확인 \(obj.suspects.count)")
                             + (un > 0 ? " · 미분석 \(un)" : ""))
                            .font(.caption2).lineLimit(1).truncationMode(.tail)
                            .foregroundStyle(un > 0 || !obj.suspects.isEmpty ? .orange : .secondary)
                            .help("가림 = 효과가 들어가는 프레임 비율 · 못 찾음 = 사용 구간 안에서 인물을 놓친 구간(노출됨) · 확인 = 다른 사람으로 바뀌었을 수 있는 구간 · 미분석 = 아직 추적하지 않은 프레임")
                    }
                }
                Spacer()
                Button { jump(+1) } label: { Image(systemName: "arrow.right.to.line") }
                    .help(nextIssueHelp)
                    .disabled(issues.isEmpty || app.draft != nil)
                Button("보정") { app.beginCorrection(obj.id) }
                    .help("현재 프레임에서 이 인물을 다시 지정하고, 현재 프레임이 속한 구간을 재분석합니다")
                    .disabled(app.busy || app.draft != nil || obj.error != nil)
                Button(role: .destructive) { app.deleteObject(obj.id) } label: { Image(systemName: "trash") }
                    .help("이 인물 삭제")
                    .disabled(app.busy)
            }
            .padding(.horizontal, 8)
            .frame(width: laneHeaderWidth, height: 40)
            .background(.background.opacity(0.6))
            FrameTimeArea(height: 40) { ctx, size, x in
                let h = size.height - 8, y: CGFloat = 4
                func rect(_ r: ClosedRange<Int>, minW: CGFloat = 1) -> CGRect {
                    CGRect(x: x(r.lowerBound), y: y, width: max(minW, x(r.upperBound + 1) - x(r.lowerBound)), height: h)
                }
                ctx.fill(Path(CGRect(x: 0, y: y, width: size.width, height: h)), with: .color(.gray.opacity(0.12)))
                for r in obj.unanalysed {
                    var p = Path()
                    var sx = x(r.lowerBound)
                    while sx < x(r.upperBound + 1) {
                        p.move(to: CGPoint(x: sx, y: y + h)); p.addLine(to: CGPoint(x: sx + 6, y: y)); sx += 6
                    }
                    ctx.stroke(p, with: .color(.gray.opacity(0.5)), lineWidth: 1)
                }
                for r in obj.lost { ctx.fill(Path(rect(r)), with: .color(Color(white: 0.3))) }
                for r in obj.present { ctx.fill(Path(rect(r)), with: .color(color)) }
                for s in obj.suspects {
                    // yellow on top, a strip of the person's colour kept at the bottom
                    var r = rect(s.range, minW: 2)
                    r.size.height -= 4
                    ctx.fill(Path(r), with: .color(.yellow))
                }
            }
        }
    }

    /// Frames of this person worth a look: unverified and not-found stretches, in order.
    private var issues: [Int] {
        (obj.suspects.map(\.range.lowerBound) + obj.lostInRange.map(\.lowerBound)).sorted()
    }

    /// Why the next stretch needs a look, for the jump button's tooltip.
    private var nextIssueHelp: String {
        let next = issues.first(where: { $0 > app.frame }) ?? issues.first
        guard let f = next else { return "확인할 곳이 없습니다" }
        if let s = obj.suspects.first(where: { $0.range.lowerBound == f }) {
            return "다음 확인할 곳: \(s.range.lowerBound)–\(s.range.upperBound) — \(s.reasonText). 다른 사람으로 바뀌었을 수 있습니다"
        }
        if let r = obj.lostInRange.first(where: { $0.lowerBound == f }) {
            return "다음 확인할 곳: \(r.lowerBound)–\(r.upperBound) — 못 찾은 구간. 이 구간에 인물이 보이면 노출됩니다(보정으로 다시 지정)"
        }
        return "다음 확인할 곳으로"
    }

    private func jump(_ dir: Int) {
        let list = issues
        guard !list.isEmpty else { return }
        app.setFrame(list.first(where: { $0 > app.frame }) ?? list[0])
    }
}

/// The time area of a mosaic lane: work range dimmed, the draft's tracking range, the playhead,
/// click / drag to seek. `draw` gets a frame -> x mapping.
struct FrameTimeArea: View {
    @EnvironmentObject var app: AppModel
    let height: CGFloat
    let draw: (inout GraphicsContext, CGSize, (Int) -> CGFloat) -> Void

    var body: some View {
        let n = max(app.project?.numFrames ?? 1, 1)
        GeometryReader { geo in
            let w = geo.size.width
            Canvas { ctx, size in
                func x(_ t: Int) -> CGFloat { CGFloat(t) / CGFloat(n) * w }
                draw(&ctx, size, x)
                if let p = app.project, p.hasWorkRange {
                    let r = p.workRange
                    ctx.fill(Path(CGRect(x: 0, y: 0, width: x(r.lowerBound), height: size.height)), with: .color(.black.opacity(0.55)))
                    ctx.fill(Path(CGRect(x: x(r.upperBound + 1), y: 0, width: w - x(r.upperBound + 1), height: size.height)),
                             with: .color(.black.opacity(0.55)))
                    for bx in [x(r.lowerBound), x(r.upperBound + 1)] {
                        ctx.fill(Path(CGRect(x: bx - 1, y: 0, width: 2, height: size.height)), with: .color(.cyan))
                    }
                }
                if let d = app.draft {
                    ctx.fill(Path(CGRect(x: x(d.rangeLo), y: 0, width: x(d.rangeHi + 1) - x(d.rangeLo), height: size.height)),
                             with: .color(.white.opacity(0.12)))
                }
                let px = x(app.frame)
                ctx.fill(Path(CGRect(x: px - 0.75, y: 0, width: 1.5, height: size.height)), with: .color(.red))
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                app.setFrame(min(n - 1, max(0, Int((v.location.x / max(w, 1) * CGFloat(n)).rounded(.down)))))
            })
        }
        .frame(height: height)
    }
}
