// Detect face rectangles in images with Apple Vision (on-device, no network).
//
// usage: swift detect_faces.swift IMG [IMG ...]
// prints one JSON object per line: {"path": ..., "w": W, "h": H, "faces": [[x0, y0, x1, y1, conf], ...]}
// Coordinates are pixels with a top-left origin.

import Foundation
import ImageIO
import Vision

for path in CommandLine.arguments.dropFirst() {
    let url = URL(fileURLWithPath: path) as CFURL
    guard let src = CGImageSourceCreateWithURL(url, nil),
          let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        FileHandle.standardError.write("cannot read \(path)\n".data(using: .utf8)!)
        continue
    }
    let w = Double(image.width), h = Double(image.height)
    let request = VNDetectFaceRectanglesRequest()
    do {
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    } catch {
        FileHandle.standardError.write("vision failed on \(path): \(error)\n".data(using: .utf8)!)
        continue
    }
    let faces: [[Double]] = (request.results ?? []).map { obs in
        let b = obs.boundingBox  // normalized, bottom-left origin
        return [b.minX * w, (1 - b.maxY) * h, b.maxX * w, (1 - b.minY) * h, Double(obs.confidence)]
    }
    let obj: [String: Any] = ["path": path, "w": w, "h": h, "faces": faces]
    let data = try JSONSerialization.data(withJSONObject: obj)
    print(String(data: data, encoding: .utf8)!)
}
