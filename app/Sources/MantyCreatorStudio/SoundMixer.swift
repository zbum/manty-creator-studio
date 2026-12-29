import AVFoundation
import Combine
import Foundation

/// The whole clip's separated sound as the engine keeps it (`analyze_audio`).
struct SoundAnalysis: Equatable {
    let stems: [String: URL]   // speech / effects / music
    let original: URL
    let sampleRate: Double
    let numSamples: Int
    /// Seconds of the video timeline at the files' first sample.
    let offset: Double
    /// Movie time of the first video frame (the video timeline's 0) in a player.
    let videoOrigin: Double

    var duration: Double { Double(numSamples) / sampleRate }

    init(_ r: JSONValue) throws {
        guard let s = r["stems"], let orig = r["original"]?.string, let sr = r["sample_rate"]?.double,
              let n = r["num_samples"]?.int else { throw EngineError(message: "소리 분석 결과를 읽을 수 없습니다", code: nil) }
        var stems: [String: URL] = [:]
        for k in ["speech", "effects", "music"] {
            guard let p = s[k]?.string else { throw EngineError(message: "소리 분석 결과에 \(k)가 없습니다", code: nil) }
            stems[k] = URL(fileURLWithPath: p)
        }
        self.stems = stems
        original = URL(fileURLWithPath: orig)
        sampleRate = sr
        numSamples = n
        offset = r["offset"]?.double ?? 0
        videoOrigin = r["video_origin"]?.double ?? 0
    }
}

/// Min/max peaks of a sound file in `bins` columns, for drawing a waveform.
struct Waveform: Equatable {
    var peaks: [Float]  // max |sample| per bin, 0...1

    static func load(_ url: URL, bins: Int = 1600) -> Waveform? {
        guard let f = try? AVAudioFile(forReading: url), f.length > 0 else { return nil }
        let fmt = f.processingFormat
        let per = max(1, Int(f.length) / bins)
        guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(per)) else { return nil }
        var peaks: [Float] = []
        peaks.reserveCapacity(bins + 1)
        while f.framePosition < f.length {
            do { try f.read(into: buf, frameCount: AVAudioFrameCount(per)) } catch { break }
            guard let ch = buf.floatChannelData, buf.frameLength > 0 else { break }
            var m: Float = 0
            for c in 0..<Int(fmt.channelCount) {
                let p = ch[c]
                for i in 0..<Int(buf.frameLength) { m = max(m, abs(p[i])) }
            }
            peaks.append(min(1, m))
        }
        return Waveform(peaks: peaks)
    }
}

/// Where playing from `t` starts in the sound files (sample 0 sits at `offset` on the video
/// timeline): the first frame to play and how long to wait before it (when the files start later).
func soundStart(at t: Double, offset: Double, sampleRate: Double) -> (first: Int64, lead: Double) {
    (Int64(max(0, (t - offset) * sampleRate)), max(0, offset - t))
}

/// Plays the clip's sound on the timeline: the three separated tracks mixed live (gain, mute,
/// solo), or the original sound, in step with a muted video player. Like the export, the remix is
/// heard only inside `remixRange` (the work range and its handles); the original sound outside it.
@MainActor
final class SoundMixer: ObservableObject {
    enum Listen: String, CaseIterable, Identifiable {
        case remix = "바꾼 소리", original = "원본"
        var id: String { rawValue }
    }

    @Published private(set) var isPlaying = false
    @Published private(set) var time: Double = 0          // video timeline, seconds
    @Published var listen: Listen = .remix { didSet { applyLevels() } }
    @Published var solo: Set<String> = [] { didSet { applyLevels() } }
    @Published private(set) var waveforms: [String: Waveform] = [:]   // stems + "original"
    @Published private(set) var analysis: SoundAnalysis?
    /// Seconds of the video timeline where the remix applies (nil: everywhere).
    @Published var remixRange: ClosedRange<Double>? { didSet { applyLevels() } }

    /// Video shown above the tracks (muted: the sound comes from here). Its item time is the
    /// video timeline plus `videoOrigin` (the first frame's time in the movie).
    let video = AVPlayer()
    private var videoURL: URL?
    private var videoOrigin: Double = 0
    private var mediaDuration: Double = 0
    var gains = RemixGains() { didSet { applyLevels() } }

    private let engine = AVAudioEngine()
    private var players: [String: AVAudioPlayerNode] = [:]
    private var eqs: [String: AVAudioUnitEQ] = [:]
    private var files: [String: AVAudioFile] = [:]
    private var startTime: Double = 0
    private var startFrame: Int64 = 0
    private var ticker: Timer?
    private var waveTask: Task<Void, Never>?
    private var scrubResume = false
    private var lastInRange: Bool?
    private static let tracks = AppModel.audioStems + ["original"]

    private var configObserver: NSObjectProtocol?

    init() {
        video.isMuted = true
        video.automaticallyWaitsToMinimizeStalling = false
        // Headphones plugged in, AirPods connected, another rate: the engine stops by itself.
        // Restart from the same place so the sound (and the new latency) follows.
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.isPlaying else { return }
                self.play(from: self.time)
            }
        }
    }

    /// Length of the timeline: the video, or the sound where it runs longer.
    var duration: Double { max(mediaDuration, analysis.map { $0.offset + $0.duration } ?? 0) }

    /// The opened file: its video (nil for audio files), shown before any analysis exists.
    func setMedia(video url: URL?, duration: Double) {
        mediaDuration = duration
        guard url != videoURL else { return }
        stop()
        videoURL = url
        video.replaceCurrentItem(with: url.map { AVPlayerItem(url: $0) })
        time = 0
    }

    struct LoadError: LocalizedError {
        let file: String
        var errorDescription: String? { "소리 분석 파일을 열 수 없습니다(\(file)). 소리 분석을 다시 하세요." }
    }

    /// Use a (new) analysis; stops playback. Throws when one of its files cannot be read.
    func load(_ a: SoundAnalysis?) throws {
        if a == analysis { return }  // the same result twice (job and cache lookup): keep playing
        stop()
        waveTask?.cancel()
        analysis = nil
        waveforms = [:]
        files = [:]
        for n in players.values { engine.detach(n) }
        for e in eqs.values { engine.detach(e) }
        players = [:]; eqs = [:]
        guard let a else { return }
        let urls = a.stems.merging(["original": a.original]) { x, _ in x }
        var opened: [String: AVAudioFile] = [:]
        for name in Self.tracks {
            guard let u = urls[name], let f = try? AVAudioFile(forReading: u) else { throw LoadError(file: name) }
            opened[name] = f
        }
        files = opened
        for (name, f) in opened {
            let p = AVAudioPlayerNode(), eq = AVAudioUnitEQ(numberOfBands: 0)
            engine.attach(p); engine.attach(eq)
            engine.connect(p, to: eq, format: f.processingFormat)
            engine.connect(eq, to: engine.mainMixerNode, format: f.processingFormat)
            players[name] = p; eqs[name] = eq
        }
        analysis = a
        videoOrigin = a.videoOrigin
        lastInRange = nil
        applyLevels()
        waveTask = Task.detached(priority: .utility) { [weak self] in
            var w: [String: Waveform] = [:]
            for (k, u) in urls {
                if Task.isCancelled { return }
                w[k] = Waveform.load(u)
            }
            let loaded = w
            await MainActor.run { [weak self] in
                guard let self, self.analysis == a else { return }
                self.waveforms = loaded
            }
        }
    }

    func toggle() { isPlaying ? stop() : play(from: time >= duration - 0.05 ? 0 : time) }

    func seek(_ t: Double) {
        let t = min(max(0, t), duration)
        if isPlaying { play(from: t) } else { time = t; showFrame(t, exact: true) }
    }

    /// Dragging the playhead: pause, follow the pointer cheaply; `endScrub` resumes.
    private var scrubbing = false

    func scrub(_ t: Double) {
        if isPlaying { scrubbing = true; scrubResume = true; stop(); scrubbing = false }
        time = min(max(0, t), duration)
        showFrame(time, exact: false)
    }

    func endScrub() {
        showFrame(time, exact: true)
        if scrubResume { scrubResume = false; play(from: time) }
    }

    private func showFrame(_ t: Double, exact: Bool) {
        guard video.currentItem != nil else { return }
        let tol: CMTime = exact ? .zero : CMTime(seconds: 0.1, preferredTimescale: 600)
        video.seek(to: CMTime(seconds: t + videoOrigin, preferredTimescale: 600), toleranceBefore: tol, toleranceAfter: tol)
    }

    private var playToken = 0

    /// Play from `t`: the picture is sought and prerolled first, then picture and sound start
    /// together at one host time (a picture still seeking would start late).
    func play(from t: Double) {
        guard analysis != nil, files.count == Self.tracks.count else { return }
        halt()
        playToken += 1
        let token = playToken
        startTime = t
        time = t
        isPlaying = true
        guard video.currentItem != nil else { start(at: t); return }
        let vt = CMTime(seconds: t + videoOrigin, preferredTimescale: 600)
        // a picture the player cannot show (not loaded, unsupported): play the sound alone
        guard video.status == .readyToPlay, video.currentItem?.status == .readyToPlay else { start(at: t); return }
        video.seek(to: vt, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] done in
            Task { @MainActor [weak self] in
                guard let self, token == self.playToken, self.isPlaying else { return }
                guard done, self.video.status == .readyToPlay else { self.start(at: t); return }
                self.video.preroll(atRate: 1) { [weak self] _ in
                    Task { @MainActor [weak self] in
                        guard let self, token == self.playToken, self.isPlaying else { return }
                        self.start(at: t)
                    }
                }
            }
        }
    }

    private func start(at t: Double) {
        guard let a = analysis else { return }
        do { if !engine.isRunning { try engine.start() } } catch {
            isPlaying = false
            return
        }
        let (first, lead) = soundStart(at: t, offset: a.offset, sampleRate: a.sampleRate)
        for (name, f) in files {
            guard let p = players[name], first < f.length else { continue }
            p.scheduleSegment(f, startingFrame: first, frameCount: AVAudioFrameCount(f.length - first), at: nil)
        }
        // One host time for everything, after the scheduling above; the picture waits for the
        // output latency so it lines up with what is heard.
        let host = mach_absolute_time() + AVAudioTime.hostTime(forSeconds: 0.06 + lead)
        for p in players.values { p.play(at: AVAudioTime(hostTime: host)) }
        let latency = engine.outputNode.presentationLatency
        let videoHost = host - AVAudioTime.hostTime(forSeconds: lead) + AVAudioTime.hostTime(forSeconds: latency)
        if video.currentItem != nil {
            video.setRate(1, time: CMTime(seconds: t + videoOrigin, preferredTimescale: 600),
                          atHostTime: CMClockMakeHostTimeFromSystemUnits(videoHost))
        }
        startFrame = first
        let startHost = videoHost
        let timer = Timer(timeInterval: 1.0 / 30, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.isPlaying else { return }
                let now = mach_absolute_time()
                let el = now > startHost ? AVAudioTime.seconds(forHostTime: now - startHost) : 0
                self.time = min(self.duration, self.startTime + el)
                self.applyRangeIfChanged()
                if self.time >= self.duration { self.stop() }
            }
        }
        RunLoop.main.add(timer, forMode: .common)  // keeps running while a fader is dragged
        ticker = timer
    }

    func stop() {
        halt()
        isPlaying = false
        if !scrubbing { scrubResume = false }
        engine.pause()  // no silent rendering (device, power) while nothing plays
    }

    private func halt() {
        playToken += 1  // a start still waiting for the picture is dropped
        ticker?.invalidate(); ticker = nil
        for p in players.values { p.stop() }
        video.pause()
    }

    /// Where the heard sound is (the player's rendered samples less the output latency), on the
    /// video timeline;
    /// nil when not playing.
    func soundPosition() -> Double? {
        guard isPlaying, let a = analysis, let p = players["original"], let nt = p.lastRenderTime,
              let pt = p.playerTime(forNodeTime: nt), pt.sampleTime >= 0 else { return nil }
        // rendered samples run ahead of what is heard by the output latency
        return (Double(startFrame) + Double(pt.sampleTime)) / pt.sampleRate + a.offset - outputLatency
    }

    /// Seconds between a sample being rendered and being heard (device and stream latency).
    var outputLatency: Double { engine.outputNode.presentationLatency }

    /// Where the picture is, on the video timeline.
    func videoPosition() -> Double { video.currentTime().seconds - videoOrigin }

    private var inRange: Bool { remixRange?.contains(time) ?? true }

    private func applyRangeIfChanged() {
        if inRange != lastInRange { applyLevels() }
    }

    /// Volumes from the gains, mute/solo, A/B choice and the remix range; applied while playing.
    private func applyLevels() {
        let remix = listen == .remix && inRange
        lastInRange = inRange
        for name in Self.tracks {
            guard let p = players[name], let eq = eqs[name] else { continue }
            if name == "original" {
                p.volume = remix ? 0 : 1
                eq.globalGain = 0
                continue
            }
            let s = gains[name]
            let audible = remix && s.on && (solo.isEmpty || solo.contains(name))
            p.volume = audible ? 1 : 0
            eq.globalGain = Float(s.db)
        }
    }
}

extension RemixGains {
    subscript(_ name: String) -> Stem {
        get { name == "speech" ? speech : name == "effects" ? effects : music }
        set {
            switch name {
            case "speech": speech = newValue
            case "effects": effects = newValue
            default: music = newValue
            }
        }
    }
}
