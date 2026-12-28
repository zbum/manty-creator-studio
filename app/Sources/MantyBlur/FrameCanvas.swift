import AppKit
import SwiftUI

/// Analysis frame + tracked-mask overlay + selection tools.
///
/// While a draft is active: drag = box, click = positive point, ⌥-click = negative point
/// (exclude, e.g. the person next to the target), click inside a yellow face box = quick pick.
struct FrameCanvas: View {
    @EnvironmentObject var app: AppModel
    @State private var dragStart: CGPoint?
    @State private var dragNow: CGPoint?

    var body: some View {
        GeometryReader { geo in
            let rect = fitRect(in: geo.size)
            ZStack(alignment: .topLeading) {
                Color.black
                if let img = app.frameImage {
                    Image(nsImage: img).resizable().frame(width: rect.width, height: rect.height).offset(x: rect.minX, y: rect.minY)
                }
                if let ov = app.overlayImage {
                    Image(nsImage: ov).resizable().opacity(app.draft == nil ? 0.45 : 0.25)
                        .frame(width: rect.width, height: rect.height).offset(x: rect.minX, y: rect.minY)
                }
                if let d = app.draft {
                    if let pv = d.preview {
                        Image(nsImage: pv).resizable().opacity(0.55)
                            .frame(width: rect.width, height: rect.height).offset(x: rect.minX, y: rect.minY)
                    }
                    draftMarks(d, in: rect)
                }
                if app.showFaces { faceBoxes(in: rect) }
                if let a = dragStart, let b = dragNow {
                    Rectangle().stroke(Color.white, style: StrokeStyle(lineWidth: 1.5, dash: [5, 3]))
                        .frame(width: abs(b.x - a.x), height: abs(b.y - a.y))
                        .offset(x: min(a.x, b.x), y: min(a.y, b.y))
                }
            }
            .contentShape(Rectangle())
            .gesture(selectionGesture(rect: rect))
        }
    }

    private func fitRect(in size: CGSize) -> CGRect {
        let a = app.project?.analysisSize ?? CGSize(width: 16, height: 9)
        let s = min(size.width / a.width, size.height / a.height)
        let w = a.width * s, h = a.height * s
        return CGRect(x: (size.width - w) / 2, y: (size.height - h) / 2, width: w, height: h)
    }

    private func norm(_ p: CGPoint, _ r: CGRect) -> CGPoint {
        CGPoint(x: min(max((p.x - r.minX) / r.width, 0), 1), y: min(max((p.y - r.minY) / r.height, 0), 1))
    }

    private func denorm(_ p: CGPoint, _ r: CGRect) -> CGPoint {
        CGPoint(x: r.minX + p.x * r.width, y: r.minY + p.y * r.height)
    }

    private func denorm(_ b: CGRect, _ r: CGRect) -> CGRect {
        CGRect(x: r.minX + b.minX * r.width, y: r.minY + b.minY * r.height, width: b.width * r.width, height: b.height * r.height)
    }

    private func selectionGesture(rect: CGRect) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { v in
                guard app.draft != nil else { return }
                if dragStart == nil { dragStart = v.startLocation }
                if hypot(v.translation.width, v.translation.height) > 4 { dragNow = v.location }
            }
            .onEnded { v in
                defer { dragStart = nil; dragNow = nil }
                guard app.draft != nil, rect.contains(v.startLocation) else { return }
                let moved = hypot(v.translation.width, v.translation.height) > 4
                if moved {
                    let a = norm(v.startLocation, rect), b = norm(v.location, rect)
                    let box = CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y))
                    if box.width > 0.005 && box.height > 0.005 { app.setDraftBox(box) }
                    return
                }
                let p = norm(v.location, rect)
                let negative = NSEvent.modifierFlags.contains(.option)
                if !negative, app.showFaces, let f = app.faces.first(where: { $0.box.contains(p) }) {
                    app.applyFace(f)
                } else {
                    app.addDraftPoint(p, negative: negative)
                }
            }
    }

    @ViewBuilder private func draftMarks(_ d: PromptDraft, in rect: CGRect) -> some View {
        let color = Color(nsColor: ObjectPalette.nsColor(d.obj))
        if let b = d.box {
            let r = denorm(b, rect)
            Rectangle().stroke(color, lineWidth: 2).frame(width: r.width, height: r.height).offset(x: r.minX, y: r.minY)
        }
        ForEach(Array(d.points.enumerated()), id: \.offset) { _, p in
            marker(at: denorm(p, rect), fill: .green, symbol: "plus")
        }
        ForEach(Array(d.negatives.enumerated()), id: \.offset) { _, p in
            marker(at: denorm(p, rect), fill: .red, symbol: "minus")
        }
    }

    private func marker(at p: CGPoint, fill: Color, symbol: String) -> some View {
        ZStack {
            Circle().fill(fill).frame(width: 16, height: 16)
            Image(systemName: symbol).font(.system(size: 9, weight: .black)).foregroundStyle(.white)
        }
        .overlay(Circle().stroke(.white, lineWidth: 1.5))
        .offset(x: p.x - 8, y: p.y - 8)
    }

    @ViewBuilder private func faceBoxes(in rect: CGRect) -> some View {
        ForEach(app.faces) { f in
            let r = denorm(f.box, rect)
            Rectangle().stroke(Color.yellow.opacity(0.9), style: StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
                .frame(width: r.width, height: r.height).offset(x: r.minX, y: r.minY)
                .allowsHitTesting(false)
        }
    }
}
