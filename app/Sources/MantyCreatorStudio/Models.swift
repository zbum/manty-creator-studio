import AppKit
import Foundation

/// How the clip's sound is replaced: a gain per separated stem, or off.
struct RemixGains: Equatable {
    struct Stem: Equatable { var on: Bool; var db: Double }
    var speech = Stem(on: true, db: 4)
    var effects = Stem(on: true, db: -6)
    var music = Stem(on: false, db: 0)

    static let range: ClosedRange<Double> = -24...12

    /// All stems off would leave silence: nothing worth making.
    var allMuted: Bool { !speech.on && !effects.on && !music.on }

    /// Engine `gains`: dB per stem, null = muted.
    var json: JSONValue {
        func v(_ s: Stem) -> JSONValue { s.on ? .num(s.db) : .null }
        return ["speech": v(speech), "effects": v(effects), "music": v(music)]
    }

    /// Suggested output name suffix.
    var suffix: String {
        if !music.on && !effects.on { return "_음성만" }
        if !music.on { return "_음악제거" }
        return "_소리조정"
    }
}

/// An opened audio-only file (music, narration): audio separation and subtitles work on it whole.
struct AudioFileInfo: Equatable {
    let url: URL
    let duration: Double
    let sampleRate: Int
    let channels: Int
    let timecode: String?

    init(_ r: JSONValue) throws {
        guard r["has_audio"]?.bool == true, let path = r["path"]?.string else {
            throw EngineError(message: "오디오가 없는 파일입니다")
        }
        url = URL(fileURLWithPath: path)
        duration = r["duration"]?.double ?? 0
        sampleRate = r["sample_rate"]?.int ?? 0
        channels = r["channels"]?.int ?? 0
        timecode = r["timecode"]?.string
    }
}

struct ProjectInfo: Equatable {
    let video: URL
    let work: URL
    let framesDir: URL
    let numFrames: Int
    let fps: Double
    let analysisSize: CGSize
    let displaySize: CGSize
    /// The part of the clip the user edits with ("사용 구간"): tracking defaults, review and
    /// output checks are limited to it. The whole clip unless set.
    var workRange: ClosedRange<Int>
    var hasWorkRange: Bool { workRange != 0...(numFrames - 1) }

    init(_ r: JSONValue) throws {
        guard let video = r["video"]?.string, let work = r["work"]?.string, let frames = r["frames_dir"]?.string,
              let n = r["num_frames"]?.int, let aw = r["analysis_w"]?.double, let ah = r["analysis_h"]?.double,
              let dw = r["display_w"]?.double, let dh = r["display_h"]?.double
        else { throw EngineError(message: "엔진 응답 형식 오류 (open)") }
        self.video = URL(fileURLWithPath: video)
        self.work = URL(fileURLWithPath: work)
        self.framesDir = URL(fileURLWithPath: frames)
        self.numFrames = n
        self.fps = r["fps"]?.double ?? 30
        self.analysisSize = CGSize(width: aw, height: ah)
        self.displaySize = CGSize(width: dw, height: dh)
        self.workRange = ProjectInfo.range(r["work_range"]) ?? 0...(n - 1)
    }

    static func range(_ v: JSONValue?) -> ClosedRange<Int>? {
        guard let a = v?.array, a.count == 2, let lo = a[0].int, let hi = a[1].int, lo <= hi else { return nil }
        return lo...hi
    }

    func frameURL(_ t: Int) -> URL { framesDir.appendingPathComponent(String(format: "%05d.jpg", t)) }

    func timecode(_ t: Int) -> String {
        let s = Double(t) / max(fps, 1)
        return String(format: "%d:%02d.%02d", Int(s) / 60, Int(s) % 60, Int((s - floor(s)) * 100))
    }
}

/// A stretch of a track between identity-break candidates (engine: masks.segments).
/// SAM 2 can latch onto another person after losing the target, with high confidence, so every
/// segment that does not contain a prompt frame is "suspect" until the user reviews it.
struct TrackSegment: Identifiable, Equatable {
    enum Status: String { case anchor, reviewed, suspect }
    let range: ClosedRange<Int>
    let reason: String   // start | reacquire | jump
    let status: Status
    /// Overlaps the work range (only active segments need review).
    let active: Bool
    var id: Int { range.lowerBound }

    init?(_ v: JSONValue) {
        guard let r = v["range"]?.array, r.count == 2, let a = r[0].int, let b = r[1].int, a <= b,
              let st = v["status"]?.string.flatMap(Status.init(rawValue:)) else { return nil }
        range = a...b
        reason = v["reason"]?.string ?? "start"
        status = st
        active = v["active"]?.bool ?? true
    }

    var reasonText: String {
        switch reason {
        case "reacquire": return "놓쳤다가 다시 잡힘"
        case "jump": return "마스크가 갑자기 바뀜"
        default: return "추적 시작"
        }
    }
}

struct TrackedObject: Identifiable, Equatable {
    let id: Int
    var present: [ClosedRange<Int>]
    var lost: [ClosedRange<Int>]
    var unanalysed: [ClosedRange<Int>]
    /// Set when the engine cannot read this object (interrupted first track, corrupt file):
    /// it must be deleted or re-tracked; rendering is refused until then.
    var error: String?
    var segments: [TrackSegment] = []
    /// Lost / never-analysed frames inside the work range (the ones that matter for output).
    var lostInRange: [ClosedRange<Int>] = []
    var unanalysedInRange: [ClosedRange<Int>] = []

    init(_ v: JSONValue) {
        id = v["obj"]?.int ?? 0
        error = v["error"]?.string
        present = v["present_ranges"]?.ranges ?? []
        lost = v["lost_ranges"]?.ranges ?? []
        unanalysed = v["unanalysed_ranges"]?.ranges ?? []
        segments = (v["segments"]?.array ?? []).compactMap(TrackSegment.init)
        lostInRange = v["lost_in_range"]?.ranges ?? lost
        unanalysedInRange = v["unanalysed_in_range"]?.ranges ?? unanalysed
    }

    var suspects: [TrackSegment] { segments.filter { $0.status == .suspect && $0.active } }
    var lostInRangeFrames: Int { lostInRange.reduce(0) { $0 + $1.count } }
    func suspect(containing t: Int) -> TrackSegment? { suspects.first { $0.range.contains(t) } }

    var presentFrames: Int { present.reduce(0) { $0 + $1.count } }
    var lostFrames: Int { lost.reduce(0) { $0 + $1.count } }

    func presentFrames(in r: ClosedRange<Int>) -> Int {
        // (clamped(to:) of disjoint ranges is a 1-element range, not an empty one)
        present.reduce(0) { acc, p in acc + (p.overlaps(r) ? p.clamped(to: r).count : 0) }
    }
    var unanalysedFrames: Int { unanalysed.reduce(0) { $0 + $1.count } }

    enum SegmentKind { case present, lost, unanalysed }

    /// The contiguous present/lost/unanalysed range containing `t`.
    func segment(containing t: Int) -> (range: ClosedRange<Int>, kind: SegmentKind)? {
        if let r = present.first(where: { $0.contains(t) }) { return (r, .present) }
        if let r = lost.first(where: { $0.contains(t) }) { return (r, .lost) }
        if let r = unanalysed.first(where: { $0.contains(t) }) { return (r, .unanalysed) }
        return nil
    }

    /// Default re-analysis range for a correction at `t`. It never reaches past the segment the
    /// frame is in, so frames already tracked correctly elsewhere are not re-tracked (and cannot be
    /// turned into "lost" by a weaker prompt):
    /// - in a lost/unanalysed stretch: exactly that stretch;
    /// - in a "found" stretch (wrong person, mask drifting): from `t` to the end of that stretch;
    /// - in an unreviewed (suspect) segment: the whole segment, since none of it is verified.
    func correctionRange(at t: Int, numFrames: Int) -> ClosedRange<Int> {
        if let s = suspect(containing: t) { return s.range }
        guard let seg = segment(containing: t) else { return t...t }
        switch seg.kind {
        case .lost, .unanalysed: return seg.range
        case .present: return t...seg.range.upperBound
        }
    }

    static func list(_ v: JSONValue?) -> [TrackedObject] { (v?.array ?? []).map(TrackedObject.init) }
}

struct DetectedFace: Identifiable, Equatable {
    let id: Int
    let box: CGRect  // normalised, top-left origin
    let confidence: Double
}

/// A person being selected (new) or corrected (existing) on one frame, before tracking.
struct PromptDraft: Equatable {
    var obj: Int
    var isNew: Bool
    var frame: Int
    var box: CGRect?
    var points: [CGPoint] = []
    var negatives: [CGPoint] = []
    var preview: NSImage?
    var previewScore: Double?
    var previewPresent = false
    var previewArea = 0.0
    var previewError: String?
    var rangeLo: Int
    var rangeHi: Int
    /// The user typed a range: moving to another frame inside it keeps it.
    var rangeEdited = false

    /// The prompt the current preview was computed for (nil: no preview yet / stale).
    var previewKey: Key?

    /// Model used for preview and tracking (part of the key: a preview made with one model does
    /// not vouch for tracking with another).
    var model: String = "small"

    struct Key: Equatable {
        let model: String
        let frame: Int
        let box: CGRect?
        let points: [CGPoint]
        let negatives: [CGPoint]
    }

    var key: Key { Key(model: model, frame: frame, box: box, points: points, negatives: negatives) }
    var hasPrompt: Bool { box != nil || !points.isEmpty }
    /// Tracking may start only from a prompt whose own preview showed the person.
    var canConfirm: Bool { hasPrompt && previewPresent && previewKey == key }

    mutating func clearPreview() {
        preview = nil; previewScore = nil; previewPresent = false; previewArea = 0; previewError = nil; previewKey = nil
    }

    mutating func clearPrompt() {
        box = nil; points = []; negatives = []
        clearPreview()
    }

    static func == (a: PromptDraft, b: PromptDraft) -> Bool {
        a.obj == b.obj && a.model == b.model && a.isNew == b.isNew && a.frame == b.frame && a.box == b.box && a.points == b.points
            && a.negatives == b.negatives && a.preview === b.preview && a.rangeLo == b.rangeLo && a.rangeHi == b.rangeHi && a.rangeEdited == b.rangeEdited
            && a.previewError == b.previewError && a.previewKey == b.previewKey && a.previewPresent == b.previewPresent
    }
}

struct EffectOptions: Equatable {
    var effect = "mosaic"      // mosaic | blur
    var region = "mask"        // mask | ellipse | rect
    var blockPx = 48.0
    var blurSigma = 40.0
    var expand = 0.12
    var featherPx = 12.0
    var codec = "hevc"         // hevc | h264
}

enum ObjectPalette {
    static let colors: [(Int, Int, Int)] = [(255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0), (175, 82, 222),
                                             (90, 200, 250), (255, 45, 85), (255, 204, 0)]

    static func rgb(_ obj: Int) -> (Int, Int, Int) { colors[(max(obj, 1) - 1) % colors.count] }

    static func nsColor(_ obj: Int) -> NSColor {
        let (r, g, b) = rgb(obj)
        return NSColor(srgbRed: CGFloat(r) / 255, green: CGFloat(g) / 255, blue: CGFloat(b) / 255, alpha: 1)
    }

    static func json(_ obj: Int) -> JSONValue {
        let (r, g, b) = rgb(obj)
        return [.num(r), .num(g), .num(b)]
    }
}

/// Prompt for a face picked from Apple Vision detection. Measured on real clips
/// (docs/phase1-report.md §6.3): the tight face box alone often segments only the glasses, so the
/// box is grown 25% and two positive points (chin, forehead) are added.
enum FacePrompt {
    static func make(from face: CGRect) -> (box: CGRect, points: [CGPoint]) {
        let w = face.width, h = face.height
        let box = CGRect(x: max(0, face.minX - w * 0.25), y: max(0, face.minY - h * 0.25),
                         width: w * 1.5, height: h * 1.5)
            .intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        let points = [CGPoint(x: face.midX, y: face.midY + h * 0.3), CGPoint(x: face.midX, y: face.minY + h * 0.05)]
        return (box, points)
    }
}


/// An edited timeline exported from DaVinci Resolve (engine `import_timeline`).
struct ImportedTimeline: Equatable {
    struct Clip: Equatable, Identifiable {
        let id: Int
        let track: String          // "V1", "A1"
        let isAudio: Bool
        let name: String
        let path: String?
        let exists: Bool
        let source: ClosedRange<Double>   // seconds from the file's start
        let record: ClosedRange<Double>   // seconds on the timeline
    }
    struct File: Equatable, Identifiable {
        var id: String { path }
        let path: String
        let exists: Bool
        let used: [ClosedRange<Double>]   // merged source ranges the edit uses (all tracks)
        let usedVideo: [ClosedRange<Double>]  // … on video tracks: what viewers see
        var name: String { (path as NSString).lastPathComponent }
        var usedSeconds: Double { used.reduce(0) { $0 + ($1.upperBound - $1.lowerBound) } }
    }

    let source: URL
    let name: String
    let fps: Double
    let duration: Double
    let clips: [Clip]
    let files: [File]
    /// What the import skipped or could not place (compound clips, unknown media start…).
    let warnings: [String]

    /// Track names, video first ("V2" above "V1" as in an editor), then audio.
    var tracks: [String] {
        let names = Set(clips.map(\.track))
        let v = names.filter { $0.hasPrefix("V") }.sorted { $0.localizedStandardCompare($1) == .orderedDescending }
        let a = names.filter { $0.hasPrefix("A") }.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
        return v + a
    }

    var start: Double { clips.map(\.record.lowerBound).min() ?? 0 }
    /// Timeline time the view spans (from `start`): the declared duration or the last clip end.
    var span: Double { max(duration, clips.map(\.record.upperBound).max() ?? 0) - start }

    func file(_ path: String?) -> File? { files.first { $0.path == path } }

    init(_ r: JSONValue, source: URL) throws {
        func range(_ v: JSONValue?) -> ClosedRange<Double>? {
            guard let a = v?.array, a.count == 2, let lo = a[0].double, let hi = a[1].double, hi >= lo else { return nil }
            return lo...hi
        }
        guard let clips = r["clips"]?.array, let files = r["files"]?.array else {
            throw EngineError(message: "타임라인 결과를 읽을 수 없습니다", code: nil)
        }
        self.source = source
        name = r["name"]?.string ?? source.deletingPathExtension().lastPathComponent
        fps = r["fps"]?.double ?? 0
        duration = r["duration"]?.double ?? 0
        self.clips = clips.enumerated().compactMap { i, c in
            guard let si = c["source_in"]?.double, let so = c["source_out"]?.double,
                  let ri = c["record_in"]?.double, let ro = c["record_out"]?.double else { return nil }
            return Clip(id: i, track: c["track"]?.string ?? "V1", isAudio: c["kind"]?.string == "audio",
                        name: c["name"]?.string ?? "", path: c["path"]?.string, exists: c["exists"]?.bool ?? false,
                        source: si...max(si, so), record: ri...max(ri, ro))
        }
        warnings = (r["warnings"]?.array ?? []).compactMap(\.string)
        self.files = files.compactMap { f in
            guard let p = f["path"]?.string else { return nil }
            return File(path: p, exists: f["exists"]?.bool ?? false,
                        used: (f["used"]?.array ?? []).compactMap { range($0) },
                        usedVideo: (f["used_video"]?.array ?? []).compactMap { range($0) })
        }
    }
}
