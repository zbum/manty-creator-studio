// Renders the Manty Creator Studio app icon: a person whose head is pixelated (mosaic), framed by yellow
// tracking brackets, on the same dark tile as MantyCue (sibling app).
// Usage: swift app/scripts/make-icon.swift <output-1024.png>
import AppKit

let size: CGFloat = 1024
let output = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "icon_1024.png"

func color(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(srgbRed: CGFloat((hex >> 16) & 0xff) / 255, green: CGFloat((hex >> 8) & 0xff) / 255,
            blue: CGFloat(hex & 0xff) / 255, alpha: alpha)
}

func mix(_ a: UInt32, _ b: UInt32, _ t: CGFloat) -> CGColor {
    func ch(_ v: UInt32, _ s: UInt32) -> CGFloat { CGFloat((v >> s) & 0xff) / 255 }
    let t = min(max(t, 0), 1)
    return CGColor(srgbRed: ch(a, 16) + (ch(b, 16) - ch(a, 16)) * t, green: ch(a, 8) + (ch(b, 8) - ch(a, 8)) * t,
                   blue: ch(a, 0) + (ch(b, 0) - ch(a, 0)) * t, alpha: 1)
}

let space = CGColorSpace(name: CGColorSpace.sRGB)!
let ctx = CGContext(data: nil, width: Int(size), height: Int(size), bitsPerComponent: 8, bytesPerRow: 0,
                    space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
ctx.translateBy(x: 0, y: size)   // top-left coordinates
ctx.scaleBy(x: 1, y: -1)

// macOS icon grid: 824pt rounded square centred on a 1024 canvas (same as MantyCue).
let tile = CGRect(x: 100, y: 100, width: 824, height: 824)
let tilePath = CGPath(roundedRect: tile, cornerWidth: 185, cornerHeight: 185, transform: nil)

ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: 12), blur: 28, color: color(0x000000, 0.45))
ctx.addPath(tilePath)
ctx.setFillColor(color(0x15181f))
ctx.fillPath()
ctx.restoreGState()

ctx.saveGState()
ctx.addPath(tilePath)
ctx.clip()
let bg = CGGradient(colorsSpace: space, colors: [color(0x2a2f3a), color(0x0c0e13)] as CFArray, locations: [0, 1])!
ctx.drawLinearGradient(bg, start: CGPoint(x: 512, y: 100), end: CGPoint(x: 512, y: 924), options: [])

// Shoulders (metallic, like MantyCue's lens ring), cut by the tile edge.
let shoulders = CGRect(x: 512 - 320, y: 716, width: 640, height: 480)
ctx.saveGState()
ctx.addEllipse(in: shoulders)
ctx.clip()
let metal = CGGradient(colorsSpace: space, colors: [color(0x6b7182), color(0x3a3f4b), color(0x23262e)] as CFArray,
                       locations: [0, 0.5, 1])!
ctx.drawLinearGradient(metal, start: CGPoint(x: 330, y: 712), end: CGPoint(x: 700, y: 980),
                       options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
ctx.restoreGState()

// Subtle top sheen
let sheen = CGGradient(colorsSpace: space, colors: [color(0xffffff, 0.08), color(0xffffff, 0)] as CFArray, locations: [0, 1])!
ctx.drawLinearGradient(sheen, start: CGPoint(x: 512, y: 100), end: CGPoint(x: 512, y: 420), options: [])
ctx.restoreGState()

// Pixelated head: grid-aligned blocks whose centres fall inside the head circle, coloured like
// MantyCue's lens glass (bright upper-left to deep blue), with a little per-block variation.
let head = CGPoint(x: 512, y: 452)
let radius: CGFloat = 172
let block: CGFloat = 49
var rng: UInt64 = 0x9E3779B97F4A7C15
func rand() -> CGFloat {   // deterministic xorshift, so the icon is reproducible
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17
    return CGFloat(rng % 10_000) / 10_000
}
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: 10), blur: 26, color: color(0x000000, 0.55))
ctx.beginTransparencyLayer(auxiliaryInfo: nil)
let x0 = (head.x - radius - block).rounded(.down), y0 = (head.y - radius - block).rounded(.down)
var y = y0
while y < head.y + radius + block {
    var x = x0
    while x < head.x + radius + block {
        let c = CGPoint(x: x + block / 2, y: y + block / 2)
        let d = hypot(c.x - head.x, c.y - head.y)
        if d <= radius {
            // light from the upper left, darker toward the lower right and the rim
            let t = ((c.x - (head.x - radius)) + (c.y - (head.y - radius))) / (4 * radius) + d / radius * 0.25
            let jitter = (rand() - 0.5) * 0.28
            ctx.setFillColor(mix(0x5ea2ff, 0x10245a, t + jitter))
            ctx.fill(CGRect(x: x + 2, y: y + 2, width: block - 4, height: block - 4))
        }
        x += block
    }
    y += block
}
ctx.endTransparencyLayer()
ctx.restoreGState()

// Glass highlight on the top-left blocks
ctx.setFillColor(color(0xffffff, 0.22))
ctx.fill(CGRect(x: x0 + block * 2 + 2, y: y0 + block * 2 + 2, width: block - 4, height: block - 4))
ctx.setFillColor(color(0xffffff, 0.12))
ctx.fill(CGRect(x: x0 + block * 3 + 2, y: y0 + block * 2 + 2, width: block - 4, height: block - 4))
ctx.fill(CGRect(x: x0 + block * 2 + 2, y: y0 + block * 3 + 2, width: block - 4, height: block - 4))

// Yellow tracking brackets around the head (MantyCue's reading-line yellow)
let frame = CGRect(x: head.x - 232, y: head.y - 232, width: 464, height: 464)
let arm: CGFloat = 92
ctx.setStrokeColor(color(0xffcc00))
ctx.setLineWidth(24)
ctx.setLineCap(.round)
ctx.setLineJoin(.round)
for (cx, cy, dx, dy) in [(frame.minX, frame.minY, 1.0, 1.0), (frame.maxX, frame.minY, -1.0, 1.0),
                         (frame.minX, frame.maxY, 1.0, -1.0), (frame.maxX, frame.maxY, -1.0, -1.0)] {
    ctx.move(to: CGPoint(x: cx, y: cy + arm * dy))
    ctx.addLine(to: CGPoint(x: cx, y: cy))
    ctx.addLine(to: CGPoint(x: cx + arm * dx, y: cy))
    ctx.strokePath()
}

// Tracking dot (MantyCue's record red)
ctx.saveGState()
ctx.setShadow(offset: .zero, blur: 22, color: color(0xff3b30, 0.8))
ctx.setFillColor(color(0xff3b30))
ctx.fillEllipse(in: CGRect(x: 770, y: 170, width: 58, height: 58))
ctx.restoreGState()

let image = ctx.makeImage()!
let rep = NSBitmapImageRep(cgImage: image)
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: output))
print("wrote \(output)")
