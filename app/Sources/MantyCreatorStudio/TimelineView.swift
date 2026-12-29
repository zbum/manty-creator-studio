import SwiftUI

/// One row per person: colour = found (gets the effect), dark grey = analysed but not found
/// (NO effect — check these), hatched = never analysed, yellow = found but not verified (may be
/// another person; a thin strip of the person's colour stays at the bottom). Click/drag to seek.
struct TrackTimeline: View {
    @EnvironmentObject var app: AppModel
    private let rowHeight: CGFloat = 14

    var body: some View {
        let n = max(app.project?.numFrames ?? 1, 1)
        let rows = max(app.objects.count, 1)
        GeometryReader { geo in
            let w = geo.size.width
            Canvas { ctx, size in
                func x(_ t: Int) -> CGFloat { CGFloat(t) / CGFloat(n) * w }
                if app.objects.isEmpty {
                    ctx.fill(Path(CGRect(x: 0, y: 0, width: w, height: rowHeight)), with: .color(.gray.opacity(0.2)))
                }
                for (i, o) in app.objects.enumerated() {
                    let y = CGFloat(i) * (rowHeight + 3)
                    ctx.fill(Path(CGRect(x: 0, y: y, width: w, height: rowHeight)), with: .color(.gray.opacity(0.15)))
                    for r in o.unanalysed {
                        var p = Path()
                        var sx = x(r.lowerBound)
                        while sx < x(r.upperBound + 1) {
                            p.move(to: CGPoint(x: sx, y: y + rowHeight)); p.addLine(to: CGPoint(x: sx + 6, y: y))
                            sx += 6
                        }
                        ctx.stroke(p, with: .color(.gray.opacity(0.5)), lineWidth: 1)
                    }
                    for r in o.lost {
                        ctx.fill(Path(CGRect(x: x(r.lowerBound), y: y, width: max(1, x(r.upperBound + 1) - x(r.lowerBound)), height: rowHeight)),
                                 with: .color(Color(white: 0.3)))
                    }
                    for r in o.present {
                        ctx.fill(Path(CGRect(x: x(r.lowerBound), y: y, width: max(1, x(r.upperBound + 1) - x(r.lowerBound)), height: rowHeight)),
                                 with: .color(Color(nsColor: ObjectPalette.nsColor(o.id))))
                    }
                    for s in o.suspects {
                        let r = s.range
                        ctx.fill(Path(CGRect(x: x(r.lowerBound), y: y, width: max(2, x(r.upperBound + 1) - x(r.lowerBound)), height: rowHeight - 3)),
                                 with: .color(.yellow))
                    }
                }
                if let p = app.project, p.hasWorkRange {
                    // outside the work range: dimmed (not reviewed, no effect in the output)
                    let r = p.workRange
                    ctx.fill(Path(CGRect(x: 0, y: 0, width: x(r.lowerBound), height: size.height)), with: .color(.black.opacity(0.55)))
                    ctx.fill(Path(CGRect(x: x(r.upperBound + 1), y: 0, width: w - x(r.upperBound + 1), height: size.height)),
                             with: .color(.black.opacity(0.55)))
                    for bx in [x(r.lowerBound), x(r.upperBound + 1)] {
                        ctx.fill(Path(CGRect(x: bx - 1, y: 0, width: 2, height: size.height)), with: .color(.cyan))
                    }
                }
                if let d = app.draft {
                    let y0: CGFloat = 0, y1 = size.height
                    ctx.fill(Path(CGRect(x: x(d.rangeLo), y: y0, width: x(d.rangeHi + 1) - x(d.rangeLo), height: y1)),
                             with: .color(.white.opacity(0.12)))
                }
                let px = x(app.frame)
                ctx.fill(Path(CGRect(x: px - 1, y: 0, width: 2, height: size.height)), with: .color(.white))
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                app.setFrame(Int((v.location.x / w * CGFloat(n)).rounded(.down)))
            })
        }
        .frame(height: CGFloat(rows) * (rowHeight + 3))
    }
}
