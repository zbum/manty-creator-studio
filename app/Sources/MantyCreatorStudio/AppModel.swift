import AppKit
import AVFoundation
import Foundation

@MainActor
final class AppModel: ObservableObject {
    enum EngineState: Equatable { case starting, ready(device: String), failed(String) }
    enum Mode: String, CaseIterable, Identifiable { case edit = "선택·검토", result = "결과 재생"; var id: String { rawValue } }

    /// The studio's tools (window toolbar). Mosaic, audio and subtitles work on the opened clip.
    /// Where a tool sits in a travel video's work order: shooting, before the edit (DaVinci),
    /// after the edit. The toolbar and the home screen follow this order.
    enum Stage: Int, CaseIterable, Identifiable {
        case shoot = 1, beforeEdit, afterEdit
        var id: Int { rawValue }
        var title: String {
            switch self {
            case .shoot: "① 촬영"
            case .beforeEdit: "② 편집 전"
            case .afterEdit: "③ 편집 후"
            }
        }
    }

    enum Tool: String, CaseIterable, Identifiable {
        case home = "작업 순서"
        case prompter = "프롬프터"
        case audio = "소리 정리"
        case timeline = "타임라인", mosaic = "모자이크", subtitles = "자막", routeMap = "동선 지도"
        var id: String { rawValue }
        var symbol: String {
            switch self {
            case .home: "list.number"
            case .prompter: "text.viewfinder"
            case .audio: "waveform"
            case .timeline: "rectangle.split.3x1"
            case .mosaic: "person.crop.rectangle"
            case .subtitles: "captions.bubble"
            case .routeMap: "map"
            }
        }
        /// Works on the one opened file.
        var usesClip: Bool { [.mosaic, .audio, .subtitles].contains(self) }
        var stage: Stage? {
            switch self {
            case .home: nil
            case .prompter: .shoot
            case .audio: .beforeEdit
            case .timeline, .mosaic, .subtitles, .routeMap: .afterEdit
            }
        }
    }

    struct Job: Equatable {
        var label: String
        var fraction: Double?
        var requestID: Int?
        var cancellable: Bool
        var done = 0
        var total = 0
        var unit = "프레임"
        /// First progress sample (time, done): the rate is measured from here, so model loading
        /// and the first chunk's frame loading do not distort it.
        var firstSample: (Date, Int)?
        var rate: Double?  // units per second

        static func == (a: Job, b: Job) -> Bool {
            a.label == b.label && a.fraction == b.fraction && a.requestID == b.requestID && a.done == b.done
                && a.total == b.total && a.rate == b.rate && a.cancellable == b.cancellable
        }

        mutating func update(_ p: EngineProgress) {
            fraction = p.fraction
            done = p.done
            total = p.total
            let now = Date()
            if let (t0, d0) = firstSample {
                let dt = now.timeIntervalSince(t0)
                if dt > 2, p.done > d0 { rate = Double(p.done - d0) / dt }
            } else {
                firstSample = (now, p.done)
            }
        }

        /// Processing speed: frames per second, or "× realtime" for jobs counted in seconds of media.
        var rateText: String? {
            guard let rate else { return nil }
            return unit == "초" ? String(format: "실시간의 %.1f배", rate) : String(format: "%.1f fps", rate)
        }

        var etaSeconds: Double? {
            guard let rate, rate > 0, total > done else { return nil }
            return Double(total - done) / rate
        }
    }

    /// The risks the user explicitly accepted for one output, each as the exact [obj, a, b] list
    /// they were shown (nil = not asked). The engine compares each list with the current state and
    /// refuses if it differs, so a "yes" can never cover frames the user did not see.
    struct Acceptance: Equatable {
        var suspects: [[Int]]?
        var unanalysed: [[Int]]?
        var lost: [[Int]]?
    }

    /// An output that needs an explicit "yes" first (frames with no or wrong effect would be published).
    struct RenderConfirmation: Identifiable {
        let id = UUID()
        let title: String
        let message: String
        let out: URL
        var kind: OutputKind = .video
        /// What "그래도 진행" accepts (the earlier answers plus this dialog's list).
        var accepted: Acceptance
    }

    private static func triples(_ objects: [TrackedObject], _ ranges: (TrackedObject) -> [ClosedRange<Int>]) -> [[Int]] {
        objects.flatMap { o in ranges(o).map { [o.id, $0.lowerBound, $0.upperBound] } }.sorted { $0.lexicographicallyPrecedes($1) }
    }

    var currentSuspects: [[Int]] { Self.triples(objects) { $0.suspects.map(\.range) } }
    var currentUnanalysed: [[Int]] { Self.triples(objects) { $0.unanalysedInRange } }
    var currentLost: [[Int]] { Self.triples(objects) { $0.lostInRange } }

    /// The next question to ask before `kind` can be written, or nil if everything is accepted.
    private func nextConfirmation(out: URL, kind: OutputKind, accepted: Acceptance) -> RenderConfirmation? {
        func detail(_ list: [[Int]], frames: Bool) -> String {
            Dictionary(grouping: list, by: { $0[0] }).sorted { $0.key < $1.key }.map { oid, rs in
                "인물 \(oid): \(rs.count)구간" + (frames ? " \(rs.reduce(0) { $0 + $1[2] - $1[1] + 1 })프레임" : "")
            }.joined(separator: ", ")
        }
        let scope = project?.hasWorkRange == true ? "사용 구간 안에 " : ""
        let s = currentSuspects, u = currentUnanalysed, l = currentLost
        var a = accepted
        if !s.isEmpty && accepted.suspects != s {
            a.suspects = s
            return RenderConfirmation(
                title: "확인하지 않은 구간이 있습니다",
                message: "\(scope)\(detail(s, frames: false)). 추적이 다른 사람이나 옷 등으로 옮겨갔을 수 있는 구간입니다(타임라인 노란색). "
                    + "그대로 진행하면 선택한 사람 대신 다른 사람이 가려지고, 선택한 사람은 노출될 수 있습니다.",
                out: out, kind: kind, accepted: a)
        }
        if !u.isEmpty && accepted.unanalysed != u {
            a.unanalysed = u
            return RenderConfirmation(
                title: "추적하지 않은 구간이 있습니다",
                message: "\(scope)\(detail(u, frames: true)). 이 프레임들은 분석하지 않아 인물이 보여도 가려지지 않습니다(타임라인 빗금).",
                out: out, kind: kind, accepted: a)
        }
        if !l.isEmpty && accepted.lost != l {
            a.lost = l
            return RenderConfirmation(
                title: "인물을 못 찾은 구간이 있습니다",
                message: "\(scope)\(detail(l, frames: true)). 이 구간에서 인물이 화면에 보이면 가려지지 않습니다. 타임라인의 회색 구간을 확인했나요?",
                out: out, kind: kind, accepted: a)
        }
        return nil
    }

    // engine
    @Published var engineState: EngineState = .starting
    struct LogLine: Identifiable { let id: Int; let text: String }
    /// Last 400 lines; ids only grow, so the panel can follow new lines after old ones drop off.
    @Published var log: [LogLine] = []
    private var logSeq = 0
    private var engine = EngineClient()

    // opened file: a video (analysed project: every clip tool) or an audio-only file (audio, subtitles)
    @Published var project: ProjectInfo?
    @Published var audioFile: AudioFileInfo?
    /// The file the clip tools work on.
    var mediaURL: URL? { project?.video ?? audioFile?.url }
    @Published var objects: [TrackedObject] = []
    @Published var model = "small" {
        didSet {
            // the shown preview was made with the old model: recompute it with the new one
            guard model != oldValue, draft != nil else { return }
            draft!.model = model
            promptChanged()
        }
    }

    // viewer
    @Published var tool: Tool = .home {
        // Frame playback and the result player live in the mosaic tool; don't keep them running unseen.
        didSet {
            if tool != .mosaic { stopPlaying(); resultPlayer?.pause() }
            if tool != .audio { mixer.stop() }
        }
    }
    @Published var mode: Mode = .edit
    @Published private(set) var frame = 0
    @Published var frameImage: NSImage?
    @Published var overlayImage: NSImage?
    @Published var overlayWarning: String?
    @Published var showFaces = true
    @Published var faces: [DetectedFace] = []
    @Published var isPlaying = false
    private var playTask: Task<Void, Never>?
    private var overlayInFlight = false
    private var overlayWanted: Int?
    private var facesInFlight = false
    private var facesWanted: Int?

    // selection
    @Published var draft: PromptDraft?
    private var previewInFlight = false
    private var previewAgain = false

    // jobs & output
    @Published var job: Job?
    @Published var effect = EffectOptions()
    @Published var lastOutput: URL?
    @Published var resultPlayer: AVPlayer?
    @Published var showingOriginal = false
    @Published var alertMessage: String?
    @Published var infoMessage: String?
    /// Files the "Finder에서 보기" button of the completion alert selects (matte, audio stems).
    @Published var revealTargets: [URL] = []
    /// Folder whose audio stem files already exist: the user is asked before they are replaced.
    @Published var audioOverwrite: URL?
    @Published var renderConfirmation: RenderConfirmation?
    private var openWhenReady: URL?

    var busy: Bool { job != nil || probing }
    /// A file is being probed before it opens (no job yet): a second open waits.
    @Published private var probing = false
    var engineReady: Bool { if case .ready = engineState { return true }; return false }

    // MARK: engine

    func startEngine() {
        if case .ready = engineState { return }
        engineState = .starting
        engine = EngineClient()
        engine.onLog = { [weak self] line in self?.appendLog(line) }
        engine.onExit = { [weak self] code, signaled in
            guard let self else { return }
            self.appendLog("엔진 종료 (\(signaled ? "signal" : "code") \(code))\(signaled && code == 6 ? " — SIGABRT, 크래시 리포트: ~/Library/Logs/DiagnosticReports/python3*.ips" : "")")
            self.engineState = .failed("엔진이 종료되었습니다 (code \(code)). 로그를 확인한 뒤 다시 시작하세요.")
            self.job = nil
            self.previewInFlight = false
            self.overlayInFlight = false
            self.facesInFlight = false
        }
        guard let dir = EngineClient.findEngineDir() else {
            engineState = .failed("엔진을 찾을 수 없습니다. make package 로 빌드하거나 MANTYBLUR_ENGINE_DIR 을 지정하세요.")
            return
        }
        let client = engine
        Task {
            do {
                let ready = try await client.start(engineDir: dir)
                engineState = .ready(device: ready["device"]?.string ?? "?")
                appendLog("engine ready: \(dir.path) device=\(ready["device"]?.string ?? "?")")
                reloadTimeline()
                if let url = openWhenReady {
                    openWhenReady = nil
                    openMedia(url)
                } else if let video = project?.video {
                    openVideo(video)  // after a restart this re-attaches the project (frames are cached)
                }
            } catch {
                engineState = .failed(error.localizedDescription)
            }
        }
    }

    func stopEngine() { engine.stop() }

    /// Open now if the engine is ready, otherwise as soon as it is.
    func requestOpen(_ url: URL) {
        if engineReady { openMedia(url) } else { openWhenReady = url }
    }

    private static let logTime: DateFormatter = {
        let f = DateFormatter(); f.dateFormat = "HH:mm:ss"; return f
    }()

    func appendLog(_ line: String) {
        logSeq += 1
        log.append(LogLine(id: logSeq, text: "\(Self.logTime.string(from: Date())) \(line)"))
        if log.count > 400 { log.removeFirst(log.count - 400) }
    }

    // MARK: jobs

    /// Mark a job as running *synchronously*, so no second click can slip in before the Task runs.
    private func beginJob(_ label: String, cancellable: Bool = true) -> Bool {
        guard job == nil, engineReady else { return false }
        job = Job(label: label, fraction: nil, requestID: nil, cancellable: cancellable)
        appendLog("\(label) 시작")
        return true
    }

    /// Run the current job's engine request. Returns nil on cancel/error (already reported).
    private func runJob(_ cmd: String, _ params: [String: JSONValue]) async -> JSONValue? {
        let label = job?.label ?? cmd
        defer { job = nil }
        do {
            return try await engine.call(cmd, params,
                                         started: { [weak self] id in self?.job?.requestID = id },
                                         progress: { [weak self] p in self?.job?.update(p) })
        } catch is EngineCancelled {
            appendLog("\(label): 취소됨")
        } catch {
            appendLog("\(label) 실패: \(error.localizedDescription)")
            alertMessage = "\(label) 실패: \(error.localizedDescription)"
        }
        return nil
    }

    func cancelJob() {
        if let j = job, j.cancellable, let id = j.requestID { engine.cancel(id) }
    }

    // MARK: project

    /// Open a video (analysis frames, every clip tool) or an audio-only file (audio and subtitle
    /// tools; nothing to prepare). The engine says which it is.
    func openMedia(_ url: URL, workSeconds: ClosedRange<Double>? = nil) {
        guard engineReady, !busy else { return }
        // from the timeline: the part the edit uses becomes the work range of this file only;
        // opened by hand: the file keeps its own work range
        pendingWork = workSeconds.map { (url, $0) }
        probing = true
        Task {
            do {
                let r = try await engine.call("probe", ["path": .string(url.path)])
                probing = false
                if r["has_video"]?.bool == true {
                    openVideo(url)
                } else {
                    pendingWork = nil
                    let info = try AudioFileInfo(r)
                    closeProject()
                    audioFile = info
                    if tool == .mosaic || !tool.usesClip { tool = .audio }
                    appendLog("오디오 파일 열기: \(info.url.lastPathComponent) (\(formatDuration(info.duration)))")
                }
            } catch {
                probing = false
                pendingWork = nil
                alertMessage = "열 수 없는 파일입니다: \(error.localizedDescription)"
            }
        }
    }

    /// Forget the opened video (its analysis stays cached by the engine).
    private func closeProject() {
        stopPlaying()
        resetSound()
        project = nil
        objects = []
        draft = nil
        resultPlayer = nil
        lastOutput = nil
        mode = .edit
        frameImage = nil
        overlayImage = nil
        faces = []
    }

    func openVideo(_ url: URL) {
        if !tool.usesClip { tool = .mosaic }
        stopPlaying()
        if let w = pendingWork, !Self.sameFile(w.url, url) { pendingWork = nil }
        guard beginJob("분석 프레임 준비") else { pendingWork = nil; return }
        Task {
            guard let r = await runJob("open", ["video": .string(url.path)]) else { pendingWork = nil; return }
            do {
                let p = try ProjectInfo(r)
                let same = p.video == project?.video
                if !same { resetSound() }
                project = p
                audioFile = nil
                objects = TrackedObject.list(r["objects"])
                draft = nil
                if !same {
                    resultPlayer = nil
                    lastOutput = nil
                    mode = .edit
                }
                setFrame(same ? frame : 0)
                applyPendingWorkRange()
            } catch {
                pendingWork = nil
                alertMessage = error.localizedDescription
            }
        }
    }

    private func refreshObjects() async {
        guard let r = try? await engine.call("status") else { return }
        objects = TrackedObject.list(r["objects"])
        if let wr = ProjectInfo.range(r["work_range"]) { project?.workRange = wr }
    }

    // MARK: frames

    func setFrame(_ t: Int) {
        guard let project else { return }
        let t = min(max(t, 0), project.numFrames - 1)
        frame = t
        frameImage = NSImage(contentsOf: project.frameURL(t))
        // never show another frame's masks on a paused frame; while playing, the previous
        // frame's overlay stays until this one's arrives (otherwise it would never be visible)
        if !isPlaying { overlayImage = nil }
        requestOverlay(t)
        faces = []
        if showFaces && !isPlaying { requestFaces(t) }
        if var d = draft, d.frame != t {
            // a prompt belongs to one frame; moving away starts the selection over on the new frame
            d.frame = t
            d.clearPrompt()
            if !(d.rangeEdited && (d.rangeLo...d.rangeHi).contains(t)) {
                let r = draftRange(obj: d.obj, isNew: d.isNew, at: t)
                d.rangeLo = r.lowerBound; d.rangeHi = r.upperBound
                d.rangeEdited = false
            }
            draft = d
        }
    }

    func step(_ delta: Int) { setFrame(frame + delta) }

    private func requestOverlay(_ t: Int) {
        overlayWanted = t
        guard !overlayInFlight, project != nil, engineReady else { return }
        overlayInFlight = true
        overlayWanted = nil
        var colors: [String: JSONValue] = [:]
        for o in objects { colors[String(o.id)] = ObjectPalette.json(o.id) }
        Task {
            defer {
                overlayInFlight = false
                if let next = overlayWanted { requestOverlay(next) }
            }
            let r: JSONValue
            do { r = try await engine.call("overlay", ["frame": .num(t), "colors": .object(colors)]) } catch {
                if t == frame { overlayWarning = "마스크 표시 실패: \(error.localizedDescription)" }
                return
            }
            guard t == frame || isPlaying else { return }
            overlayImage = r["mask_png"]?.string.flatMap { Data(base64Encoded: $0) }.flatMap(NSImage.init(data:))
            let failed = (r["failed"]?.array ?? []).compactMap(\.int)
            overlayWarning = failed.isEmpty ? nil : "인물 \(failed.map(String.init).joined(separator: ", ")) 마스크를 읽지 못했습니다 (표시가 불완전함)"
        }
    }

    func requestFaces(_ t: Int) {
        facesWanted = t
        guard !facesInFlight, project != nil, engineReady else { return }
        facesInFlight = true
        facesWanted = nil
        Task {
            defer {
                facesInFlight = false
                if let next = facesWanted { requestFaces(next) }
            }
            guard let r = try? await engine.call("faces", ["frame": .num(t)]) else { return }
            guard t == frame else { return }
            faces = (r["faces"]?.array ?? []).enumerated().compactMap { i, f in
                guard let b = f["box"]?.array?.compactMap(\.double), b.count == 4 else { return nil }
                return DetectedFace(id: i, box: CGRect(x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1]),
                                    confidence: f["confidence"]?.double ?? 0)
            }
        }
    }

    // MARK: playback (analysis frames, edit mode)

    func togglePlay() { isPlaying ? stopPlaying() : startPlaying() }

    func startPlaying() {
        guard let project, !isPlaying else { return }
        isPlaying = true
        faces = []
        let fps = min(project.fps, 30)
        let stride = max(1, Int((project.fps / fps).rounded()))
        playTask = Task { [weak self] in
            while let self, self.isPlaying, !Task.isCancelled {
                if self.frame + stride >= project.numFrames { self.stopPlaying(); break }
                self.setFrame(self.frame + stride)
                try? await Task.sleep(nanoseconds: UInt64(1_000_000_000 / fps))
            }
        }
    }

    func stopPlaying() {
        let was = isPlaying
        isPlaying = false
        playTask?.cancel()
        playTask = nil
        if was, project != nil {
            overlayImage = nil  // paused: show only this frame's own masks
            requestOverlay(frame)
            if showFaces { requestFaces(frame) }
        }
    }

    // MARK: selection

    func beginNewObject() {
        guard let project, !busy else { return }
        stopPlaying()
        let next = (objects.map(\.id).max() ?? 0) + 1
        let r = project.workRange
        draft = PromptDraft(obj: next, isNew: true, frame: frame, rangeLo: r.lowerBound, rangeHi: r.upperBound)
        draft!.model = model
    }

    func beginCorrection(_ obj: Int) {
        guard project != nil, !busy, objects.contains(where: { $0.id == obj }) else { return }
        stopPlaying()
        let r = draftRange(obj: obj, isNew: false, at: frame)
        draft = PromptDraft(obj: obj, isNew: false, frame: frame, rangeLo: r.lowerBound, rangeHi: r.upperBound)
        draft!.model = model
    }

    func cancelDraft() { draft = nil }

    func setDraftBox(_ r: CGRect) {
        guard draft != nil else { return }
        draft!.box = r.standardized.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        promptChanged()
    }

    func addDraftPoint(_ p: CGPoint, negative: Bool) {
        guard draft != nil else { return }
        if negative { draft!.negatives.append(p) } else { draft!.points.append(p) }
        promptChanged()
    }

    func applyFace(_ f: DetectedFace) {
        guard draft != nil else { return }
        let (box, pts) = FacePrompt.make(from: f.box)
        draft!.box = box
        draft!.points = pts
        draft!.negatives = []
        promptChanged()
    }

    func clearDraftPrompt() {
        draft?.clearPrompt()
    }

    /// Any prompt edit invalidates the shown preview at once, so "track" cannot start from a
    /// prompt whose mask the user has not seen.
    private func promptChanged() {
        draft?.clearPreview()
        requestPreview()
    }

    private func requestPreview() {
        guard let d = draft, d.hasPrompt, engineReady else { return }
        if previewInFlight { previewAgain = true; return }
        previewInFlight = true
        let key = d.key
        var params: [String: JSONValue] = [
            "frame": .num(d.frame), "model": .string(d.model), "color": ObjectPalette.json(d.obj),
            "points": .array(d.points.map(JSONValue.point)), "neg": .array(d.negatives.map(JSONValue.point)),
        ]
        if let b = d.box { params["box"] = [.num(b.minX), .num(b.minY), .num(b.maxX), .num(b.maxY)] }
        Task {
            defer {
                previewInFlight = false
                if previewAgain { previewAgain = false; requestPreview() }
            }
            do {
                let r = try await engine.call("preview", params)
                guard var cur = draft, cur.obj == d.obj, cur.key == key else { return }  // stale reply
                cur.preview = r["mask_png"]?.string.flatMap { Data(base64Encoded: $0) }.flatMap(NSImage.init(data:))
                cur.previewScore = r["score"]?.double
                cur.previewPresent = r["present"]?.bool ?? false
                cur.previewArea = r["area"]?.double ?? 0
                cur.previewError = nil
                cur.previewKey = key
                draft = cur
            } catch {
                guard draft?.key == key else { return }
                draft?.clearPreview()
                appendLog("미리보기 오류: \(error.localizedDescription)")
                draft?.previewError = error.localizedDescription
            }
        }
    }

    func confirmDraft() {
        guard let d = draft, d.canConfirm, d.rangeLo <= d.frame, d.frame <= d.rangeHi else { return }
        let label = d.isNew ? "인물 \(d.obj) 추적" : "인물 \(d.obj) 보정 (\(d.rangeLo)–\(d.rangeHi))"
        guard beginJob(label) else { return }
        var params: [String: JSONValue] = [
            "obj": .num(d.obj), "frame": .num(d.frame), "model": .string(d.model),
            "points": .array(d.points.map(JSONValue.point)), "neg": .array(d.negatives.map(JSONValue.point)),
            "range": [.num(d.rangeLo), .num(d.rangeHi)],
        ]
        if let b = d.box { params["box"] = [.num(b.minX), .num(b.minY), .num(b.maxX), .num(b.maxY)] }
        let range = d.rangeLo...d.rangeHi
        let before = objects.first { $0.id == d.obj }?.presentFrames(in: range)
        draft = nil
        Task {
            if let r = await runJob("track", params) {
                objects = TrackedObject.list(r["objects"])
                appendLog("\(label): \(r["frames_tracked"]?.int ?? 0)프레임, \(r["fps"]?.double ?? 0) fps")
                if let before, let after = objects.first(where: { $0.id == d.obj })?.presentFrames(in: range), after < before {
                    alertMessage = "보정 후 \(range.lowerBound)–\(range.upperBound) 구간에서 인물을 찾은 프레임이 \(before) → \(after)개로 줄었습니다. "
                        + "줄어든 프레임은 효과가 적용되지 않으니 '못 찾음' 구간을 확인하세요."
                }
            } else {
                await refreshObjects()  // a cancelled track keeps what it finished
            }
            requestOverlay(frame)
        }
    }

    enum ReviewVerdict: String { case ok, exclude }

    /// The user's verdict on a suspect segment: it is the selected person (`ok`) or someone else
    /// (`exclude`: those frames become "lost" and get no effect).
    func review(_ obj: Int, _ range: ClosedRange<Int>, _ verdict: ReviewVerdict) {
        let label = verdict == .ok ? "인물 \(obj) \(range.lowerBound)–\(range.upperBound) 확인" : "인물 \(obj) \(range.lowerBound)–\(range.upperBound) 제외"
        guard beginJob(label, cancellable: false) else { return }
        Task {
            if let r = await runJob("review", ["obj": .num(obj), "range": [.num(range.lowerBound), .num(range.upperBound)],
                                               "verdict": .string(verdict.rawValue)]) {
                objects = TrackedObject.list(r["objects"])
                appendLog(label)
            } else {
                await refreshObjects()  // a failed exclude may have changed masks already
            }
            requestOverlay(frame)
        }
    }

    /// Jump to the next unreviewed segment (any person) after the current frame, wrapping around.
    func gotoNextSuspect() {
        let starts = objects.flatMap(\.suspects).map(\.range.lowerBound).sorted()
        guard let next = starts.first(where: { $0 > frame }) ?? starts.first else { return }
        setFrame(next)
    }

    func deleteObject(_ obj: Int) {
        guard beginJob("인물 \(obj) 삭제", cancellable: false) else { return }
        Task {
            if let r = await runJob("delete_object", ["obj": .num(obj)]) {
                objects = TrackedObject.list(r["objects"])
            }
            requestOverlay(frame)
        }
    }

    // MARK: output (render / matte)

    enum OutputKind {
        case video, matte
        var noun: String { self == .video ? "렌더" : "매트 내보내기" }
    }

    func suggestedOutputURL(_ kind: OutputKind = .video) -> URL? {
        guard let project else { return nil }
        let stem = project.video.deletingPathExtension().lastPathComponent
        return project.video.deletingLastPathComponent()
            .appendingPathComponent(kind == .video ? "\(stem)_mantyblur.mov" : "\(stem)_matte.mov")
    }

    /// Render (`.video`) or export the matte (`.matte`) of every person. Risks inside the work
    /// range (unreviewed segments, untracked frames, lost frames) need the user's explicit "yes"
    /// first; the engine re-checks each accepted list and the work range itself.
    func render(to out: URL, kind: OutputKind = .video, accepted: Acceptance = Acceptance(), retried: Bool = false) {
        guard let project, !busy else { return }
        stopPlaying()
        if out.standardizedFileURL.resolvingSymlinksInPath() == project.video.standardizedFileURL.resolvingSymlinksInPath() {
            alertMessage = "출력 파일이 원본 영상과 같습니다. 다른 이름으로 저장하세요."
            return
        }
        if kind == .matte && out.pathExtension.lowercased() != "mov" {
            alertMessage = "매트는 .mov(ProRes)로만 저장합니다."
            return
        }
        if let broken = objects.first(where: { $0.error != nil }) {
            alertMessage = "인물 \(broken.id): \(broken.error!) \(kind.noun) 전에 삭제하거나 다시 추적하세요."
            return
        }
        if let ask = nextConfirmation(out: out, kind: kind, accepted: accepted) {
            renderConfirmation = ask
            return
        }
        guard beginJob(kind == .video ? "렌더링" : "매트 내보내기") else { return }
        let e = effect
        func list(_ l: [[Int]]?) -> JSONValue { .array((l ?? []).map { .array($0.map { .num($0) }) }) }
        let wr = project.workRange
        let params: [String: JSONValue] = [
            "out": .string(out.path), "effect": .string(e.effect), "region": .string(e.region),
            "block_px": .num(Int(e.blockPx)), "blur_sigma_px": .num(e.blurSigma), "expand": .num(e.expand),
            "feather_px": .num(Int(e.featherPx)), "codec": .string(e.codec),
            "work_range": [.num(wr.lowerBound), .num(wr.upperBound)],
            "accept_suspect": list(accepted.suspects), "accept_unanalysed": list(accepted.unanalysed),
            "accept_lost": list(accepted.lost),
        ]
        let outside = project.hasWorkRange ? " (사용 구간 \(wr.lowerBound)–\(wr.upperBound) 밖은 효과 없음)" : ""
        Task {
            do {
                let r = try await engine.call(kind == .video ? "render" : "export_matte", params,
                                              started: { [weak self] id in self?.job?.requestID = id },
                                              progress: { [weak self] p in self?.job?.update(p) })
                job = nil
                appendLog("\(kind.noun) 완료: \(r["frames"]?.int ?? 0)프레임, \(r["fps"]?.double ?? 0) fps → \(out.path)\(outside)")
                if let fb = r["box_fallback_frames"]?.object, !fb.isEmpty {
                    let detail = fb.map { "인물 \($0.key): \($0.value.int ?? 0)프레임" }.joined(separator: ", ")
                    alertMessage = "마스크가 없어 추적 박스로 대신 가린 프레임이 있습니다 (\(detail)). 엔진이 추적 중 비정상 종료된 흔적일 수 있으니 해당 인물을 보정하세요."
                }
                if kind == .video {
                    lastOutput = out
                    showResult()
                } else {
                    revealTargets = [out]
                    infoMessage = "매트를 저장했습니다: \(out.lastPathComponent)\(outside)\n\n"
                        + "원본과 같은 길이·해상도·타임코드의 흑백 ProRes 영상입니다(흰색 = 가릴 곳). "
                        + "다빈치에서 원본 클립에 매트로 붙인 뒤, 그 매트를 키로 쓰는 노드에 모자이크/블러를 거세요."
                }
            } catch is EngineCancelled {
                job = nil
                appendLog("\(kind.noun) 취소됨 (부분 파일은 삭제됨)")
            } catch let err as EngineError where ["suspect", "unanalysed", "lost", "range_changed"].contains(err.code ?? "") {
                job = nil
                // Our view of the project was stale: refresh, then ask about whatever changed.
                await refreshObjects()
                if retried {
                    alertMessage = "\(kind.noun)할 수 없습니다: \(err.message)"
                } else {
                    render(to: out, kind: kind, accepted: accepted, retried: true)
                }
            } catch {
                job = nil
                appendLog("\(kind.noun) 실패: \(error.localizedDescription)")
                alertMessage = "\(kind.noun) 실패: \(error.localizedDescription)"
            }
        }
    }

    func revealOutputs() {
        if !revealTargets.isEmpty { NSWorkspace.shared.activateFileViewerSelecting(revealTargets) }
    }

    // MARK: audio stems (music removal / dialogue)

    @Published var remixGains = RemixGains() { didSet { mixer.gains = remixGains } }
    /// The opened file's separated sound (nil: not analysed yet), played by `mixer`.
    @Published private(set) var soundAnalysis: SoundAnalysis?
    let mixer = SoundMixer()

    /// Engine `analyze_audio` parameters: the audio file as `source`, else the open video.
    static func analyzeParams(audioFile: URL?, onlyCached: Bool) -> [String: JSONValue] {
        var p: [String: JSONValue] = ["only_cached": .bool(onlyCached)]
        if let audioFile { p["source"] = .string(audioFile.path) }
        return p
    }

    /// Load the opened file's separated sound: from the engine's cache only (`separate` false,
    /// no job), or separating it now (a cancellable job, about a quarter of the clip's length).
    func loadSound(separate: Bool) {
        guard let media = mediaURL, engineReady else { return }
        let params = Self.analyzeParams(audioFile: audioFile?.url, onlyCached: !separate)
        let apply: (JSONValue) -> Void = { [weak self] r in
            guard let self, self.mediaURL == media else { return }  // another file opened meanwhile
            if r["cached"]?.bool == false && r["stems"] == nil { return }
            do {
                let a = try SoundAnalysis(r)
                self.mixer.gains = self.remixGains
                self.mixer.setMedia(video: self.project?.video, duration: self.mediaDuration)
                self.mixer.remixRange = self.remixRange
                try self.mixer.load(a)
                self.soundAnalysis = a
            } catch {
                self.resetSound()
                self.alertMessage = error.localizedDescription
            }
        }
        if separate {
            guard !busy, draft == nil else { return }
            stopPlaying()
            guard beginJob("소리 분석") else { return }
            job?.unit = "초"
            Task {
                guard let r = await runJob("analyze_audio", params) else { return }
                apply(r)
                appendLog("소리 분석 완료: \(r["seconds"]?.double ?? 0)초 → 재생하며 음량을 조절할 수 있습니다")
            }
        } else {
            guard !busy else { return }
            Task {
                if let r = try? await engine.call("analyze_audio", params) { apply(r) }
            }
        }
    }

    /// The work range and its handles in seconds (the part the export changes), nil = everywhere.
    var remixRange: ClosedRange<Double>? {
        guard let p = project, p.hasWorkRange else { return nil }
        let fps = max(p.fps, 1)
        return (Double(p.workRange.lowerBound) / fps - 0.5)...(Double(p.workRange.upperBound + 1) / fps + 0.5)
    }

    /// Length of the opened file in seconds.
    var mediaDuration: Double {
        if let p = project { return Double(p.numFrames) / max(p.fps, 1) }
        return audioFile?.duration ?? 0
    }

    /// Forget the separated sound of the previous file.
    func resetSound() {
        soundAnalysis = nil
        try? mixer.load(nil)
    }

    /// Engine `remix` parameters: `out` (suffix chosen by the engine: .mov / .wav), the gains, and
    /// either the opened video's work range (project) or the audio file as `source`.
    static func remixParams(out: URL, media: URL, workRange: ClosedRange<Int>?, gains: RemixGains,
                            overwrite: Bool) -> [String: JSONValue] {
        var p: [String: JSONValue] = ["out": .string(out.path), "gains": gains.json, "overwrite": .bool(overwrite)]
        if let workRange {
            p["work_range"] = [.num(workRange.lowerBound), .num(workRange.upperBound)]
        } else {
            p["source"] = .string(media.path)
        }
        return p
    }

    /// A new file with the clip's sound replaced (music removed, speech emphasised): the video
    /// is copied as is, so it can replace the source in the editor. The save panel has already
    /// asked before replacing an existing file.
    func remixAudio(to out: URL, retried: Bool = false) {
        guard let media = mediaURL, !busy, draft == nil else { return }
        stopPlaying()
        mixer.stop()
        guard beginJob("소리 바꾸기") else { return }
        job?.unit = "초"
        let hasWorkRange = project?.hasWorkRange ?? false
        let params = Self.remixParams(out: out, media: media, workRange: project?.workRange, gains: remixGains, overwrite: true)
        Task {
            do {
                let r = try await engine.call("remix", params,
                                              started: { [weak self] id in self?.job?.requestID = id },
                                              progress: { [weak self] p in self?.job?.update(p) })
                job = nil
                let file = URL(fileURLWithPath: r["out"]?.string ?? out.path)
                revealTargets = [file]
                let sep = r["separated"]?.array?.compactMap(\.double) ?? []
                let scope = hasWorkRange && sep.count == 2
                    ? "\n사용 구간(\(formatClock(sep[0]))–\(formatClock(sep[1])), 앞뒤 0.5초 포함)만 바꾸고 나머지는 원래 소리입니다."
                    : ""
                appendLog("소리 바꾸기 완료: \(r["seconds"]?.double ?? 0)초 (실시간의 \(r["speed"]?.double ?? 0)배) → \(file.path)")
                let isVideo = r["has_video"]?.bool ?? true
                infoMessage = "소리를 바꾼 파일을 만들었습니다: \(file.lastPathComponent)\(scope)"
                    + (r["warning"]?.string.map { "\n\n주의: \($0)" } ?? "")
                    + (isVideo ? "\n\n영상은 원본 그대로(재인코딩 없음), 길이·타임코드도 원본과 같습니다. 다빈치에서는 원본 클립 대신 이 파일을 쓰면 됩니다." : "")
            } catch is EngineCancelled {
                job = nil
                appendLog("소리 바꾸기 취소됨 (부분 파일은 삭제됨)")
            } catch let err as EngineError where err.code == "range_changed" {
                job = nil
                await refreshObjects()
                if retried {
                    alertMessage = "소리를 바꿀 수 없습니다: \(err.message)"
                } else {
                    remixAudio(to: out, retried: true)
                }
            } catch {
                job = nil
                appendLog("소리 바꾸기 실패: \(error.localizedDescription)")
                alertMessage = "소리 바꾸기 실패: \(error.localizedDescription)"
            }
        }
    }

    static let audioStems = ["speech", "effects", "music"]
    static let audioStemNames = ["speech": "음성", "effects": "현장음", "music": "음악"]

    /// File name stem of the WAVs (`<stem>_speech.wav`...): the source's name, so stems of
    /// different clips never collide in an editor's media pool.
    func audioStemURLs(in dir: URL) -> [URL] {
        guard let mediaURL else { return [] }
        let base = mediaURL.deletingPathExtension().lastPathComponent
        return Self.audioStems.map { dir.appendingPathComponent("\(base)_\($0).wav") }
    }

    /// `workRange`: the opened video's (engine uses its project); nil for an audio-only file,
    /// which is sent as `source` and separated whole.
    static func audioParams(dir: URL, video: URL, workRange: ClosedRange<Int>?, overwrite: Bool) -> [String: JSONValue] {
        var p: [String: JSONValue] = ["out_dir": .string(dir.path), "base": .string(video.deletingPathExtension().lastPathComponent),
                                      "overwrite": .bool(overwrite)]
        if let workRange {
            p["work_range"] = [.num(workRange.lowerBound), .num(workRange.upperBound)]
        } else {
            p["source"] = .string(video.path)
        }
        return p
    }

    /// Split the clip's sound into speech / ambience / music WAVs in `dir` (engine `export_audio`).
    /// Needs no tracked person. Existing files are replaced only after the user says so.
    func exportAudio(to dir: URL, overwrite: Bool = false, retried: Bool = false) {
        guard let media = mediaURL, !busy, draft == nil else { return }
        stopPlaying()
        guard beginJob("오디오 분리") else { return }
        job?.unit = "초"
        let hasWorkRange = project?.hasWorkRange ?? false
        let params = Self.audioParams(dir: dir, video: media, workRange: project?.workRange, overwrite: overwrite)
        Task {
            do {
                let r = try await engine.call("export_audio", params,
                                              started: { [weak self] id in self?.job?.requestID = id },
                                              progress: { [weak self] p in self?.job?.update(p) })
                job = nil
                let urls = Self.audioStems.compactMap { r["paths"]?[$0]?.string }.map { URL(fileURLWithPath: $0) }
                revealTargets = urls
                let levels = Self.audioStems.compactMap { s in
                    r["level_db"]?[s]?.double.map { "\(Self.audioStemNames[s]!) \(String(format: "%.0f", $0)) dB" }
                }.joined(separator: " · ")
                let sep = r["separated"]?.array?.compactMap(\.double) ?? []
                let scope = hasWorkRange && sep.count == 2
                    ? "\n사용 구간만 분리했습니다(\(formatClock(sep[0]))–\(formatClock(sep[1])), 앞뒤 0.5초 여유 포함). 나머지는 무음입니다."
                    : ""
                appendLog("오디오 분리 완료: \(r["seconds"]?.double ?? 0)초 (실시간의 \(r["speed"]?.double ?? 0)배) → \(dir.path)")
                infoMessage = "오디오를 분리했습니다: " + urls.map(\.lastPathComponent).joined(separator: ", ")
                    + "\n평균 음량: \(levels)\(scope)"
                    + (r["warning"]?.string.map { "\n\n주의: \($0)" } ?? "") + "\n\n"
                    + "원본과 같은 길이에 타임코드(없으면 0)가 기록된 WAV입니다. 다빈치에서 원본 클립과 함께 선택해 "
                    + "'오디오 자동 싱크 → 타임코드 기준'으로 붙인 뒤, Fairlight에서 음악 트랙을 끄고 음성·현장음 크기를 조절하세요."
            } catch is EngineCancelled {
                job = nil
                appendLog("오디오 분리 취소됨 (부분 파일은 삭제됨)")
            } catch let err as EngineError where err.code == "exists" {
                job = nil
                audioOverwrite = dir
            } catch let err as EngineError where err.code == "range_changed" {
                job = nil
                await refreshObjects()
                if retried {
                    alertMessage = "오디오 분리를 할 수 없습니다: \(err.message)"
                } else {
                    exportAudio(to: dir, overwrite: overwrite, retried: true)
                }
            } catch {
                job = nil
                appendLog("오디오 분리 실패: \(error.localizedDescription)")
                alertMessage = "오디오 분리 실패: \(error.localizedDescription)"
            }
        }
    }

    // MARK: work range ("사용 구간")

    // MARK: edited timeline (after the edit)

    /// The DaVinci timeline last imported; reopened when the app starts.
    @Published private(set) var timeline: ImportedTimeline?
    private static let timelineKey = "lastTimelinePath"
    /// Source seconds to use as the work range once this video (and only this one) is open.
    private var pendingWork: (url: URL, seconds: ClosedRange<Double>)?
    private var timelineLoads = 0

    func importTimeline(_ url: URL, quiet: Bool = false) {
        guard engineReady else { return }
        timelineLoads += 1
        let load = timelineLoads
        Task {
            do {
                let r = try await engine.call("import_timeline", ["path": .string(url.path)])
                guard load == timelineLoads else { return }  // a later import wins
                let t = try ImportedTimeline(r, source: url)
                timeline = t
                UserDefaults.standard.set(url.path, forKey: Self.timelineKey)
                let missing = t.files.filter { !$0.exists }.count
                appendLog("타임라인 가져오기: \(t.name) — 클립 \(t.clips.count)개, 파일 \(t.files.count)개"
                          + (missing > 0 ? ", 찾을 수 없는 파일 \(missing)개" : ""))
                for w in t.warnings { appendLog("타임라인 주의: \(w)") }
                if !quiet { tool = .timeline }
            } catch {
                if !quiet { alertMessage = "타임라인을 가져올 수 없습니다: \(error.localizedDescription)" }
            }
        }
    }

    /// Reopen the last imported timeline (at engine start).
    func reloadTimeline() {
        guard timeline == nil, let p = UserDefaults.standard.string(forKey: Self.timelineKey),
              FileManager.default.fileExists(atPath: p) else { return }
        importTimeline(URL(fileURLWithPath: p), quiet: true)
    }

    func forgetTimeline() {
        timeline = nil
        UserDefaults.standard.removeObject(forKey: Self.timelineKey)
    }

    /// Open a file of the timeline in a tool with the part the edit uses as its work range
    /// (whole span of its uses), so tracking and review cover only what viewers see.
    func openFromTimeline(_ file: ImportedTimeline.File, in tool: Tool) {
        guard file.exists, engineReady, !busy, draft == nil else { return }
        let url = URL(fileURLWithPath: file.path)
        // mosaic: only what viewers see (video tracks); sound: every use
        let ranges = tool == .mosaic && !file.usedVideo.isEmpty ? file.usedVideo : file.used
        let used = ranges.first.flatMap { lo in ranges.last.map { lo.lowerBound...$0.upperBound } }
        self.tool = tool
        if project.map({ Self.sameFile($0.video, url) }) == true {
            pendingWork = used.map { (url, $0) }
            applyPendingWorkRange()
        } else {
            openMedia(url, workSeconds: used)  // probes: an audio-only file opens in the sound tool
        }
    }

    /// Frames of a source-seconds range on the open video (fps-based).
    /// Same file on disk, whatever the path spelling (symlinks, `..`, Unicode form).
    nonisolated static func sameFile(_ a: URL, _ b: URL) -> Bool {
        let ra = a.standardizedFileURL.resolvingSymlinksInPath(), rb = b.standardizedFileURL.resolvingSymlinksInPath()
        if ra.path.precomposedStringWithCanonicalMapping == rb.path.precomposedStringWithCanonicalMapping { return true }
        let ia = try? ra.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier
        let ib = try? rb.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier
        if let ia, let ib { return ia.isEqual(ib) }
        return false
    }

    nonisolated static func frames(of seconds: ClosedRange<Double>, fps: Double, numFrames: Int) -> ClosedRange<Int> {
        // seconds come rounded to 1 µs: snap values within 1/1000 frame of a frame boundary to it
        func snap(_ v: Double) -> Double { abs(v - v.rounded()) < 1e-3 ? v.rounded() : v }
        let lo = max(0, min(numFrames - 1, Int(snap(seconds.lowerBound * fps).rounded(.down))))
        let hi = max(lo, min(numFrames - 1, Int(snap(seconds.upperBound * fps).rounded(.up)) - 1))
        return lo...hi
    }

    private func applyPendingWorkRange() {
        guard let (url, s) = pendingWork, let p = project else { return }
        pendingWork = nil
        guard Self.sameFile(p.video, url) else { return }
        let r = Self.frames(of: s, fps: p.fps, numFrames: p.numFrames)
        if r != p.workRange { setWorkRange(r) }
        setFrame(r.lowerBound)
    }

    /// In after the current Out (or Out before In) resets the other bound to the clip end
    /// (start), as editors do, instead of collapsing the range to one frame.
    func setWorkStart() {
        guard let p = project else { return }
        setWorkRange(frame...(frame <= p.workRange.upperBound ? p.workRange.upperBound : p.numFrames - 1))
    }

    func setWorkEnd() {
        guard let p = project else { return }
        setWorkRange((frame >= p.workRange.lowerBound ? p.workRange.lowerBound : 0)...frame)
    }
    func clearWorkRange() { setWorkRange(nil) }

    private func setWorkRange(_ r: ClosedRange<Int>?) {
        guard project != nil, draft == nil, beginJob("사용 구간 설정", cancellable: false) else { return }
        let param: JSONValue = r.map { [.num($0.lowerBound), .num($0.upperBound)] } ?? .null
        Task {
            if let res = await runJob("set_range", ["range": param]), let wr = ProjectInfo.range(res["work_range"]) {
                project?.workRange = wr
                objects = TrackedObject.list(res["objects"])
            }
        }
    }

    /// Default tracking range for a draft on frame `t`: the work range for a new person; for a
    /// correction, the stretch being fixed (kept inside the work range when it overlaps it).
    func draftRange(obj: Int, isNew: Bool, at t: Int) -> ClosedRange<Int> {
        guard let project else { return t...t }
        let work = project.workRange
        if isNew { return work }
        let r = objects.first { $0.id == obj }?.correctionRange(at: t, numFrames: project.numFrames) ?? t...t
        return r.overlaps(work) && work.contains(t) ? r.clamped(to: work) : r
    }

    // MARK: result review

    func showResult() {
        guard let out = lastOutput else { return }
        showingOriginal = false
        resultPlayer = AVPlayer(url: out)
        mode = .result
    }

    /// Swap between rendered output and the original at the same playback time.
    func toggleOriginal() {
        guard let player = resultPlayer, let out = lastOutput, let project else { return }
        let t = player.currentTime()
        let wasPlaying = player.rate != 0
        showingOriginal.toggle()
        player.replaceCurrentItem(with: AVPlayerItem(url: showingOriginal ? project.video : out))
        player.seek(to: t, toleranceBefore: .zero, toleranceAfter: .zero)
        if wasPlaying { player.play() }
    }

    /// Jump from the result player to the same frame in the editor (to correct it).
    /// Uses the average frame rate: exact for constant-rate clips, approximate for VFR ones.
    func editAtPlayerTime() {
        guard let player = resultPlayer, let project else { return }
        player.pause()
        let t = Int((player.currentTime().seconds * project.fps).rounded())
        mode = .edit
        setFrame(t)
    }
}
