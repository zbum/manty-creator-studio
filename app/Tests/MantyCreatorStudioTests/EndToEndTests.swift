import AppKit
import SwiftUI
import XCTest

@testable import MantyCreatorStudio

/// Full app flow on a real clip with the real SAM model, driving the same AppModel the UI uses
/// and snapshotting the real ContentView after each step (offscreen window, no screen access).
///
/// Needs user media, so it runs only when MANTYBLUR_E2E_VIDEO points at a clip with a visible
/// face at MANTYBLUR_E2E_FRAME (default 300). Snapshots go to MANTYBLUR_E2E_OUT (default /tmp).
///     MANTYBLUR_E2E_VIDEO=/path/clip.MOV swift test --filter EndToEndTests
@MainActor
final class EndToEndTests: XCTestCase {
    private var window: NSWindow!
    private var outDir: URL!

    func testSelectTrackRenderReview() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let videoPath = env["MANTYBLUR_E2E_VIDEO"] else {
            throw XCTSkip("set MANTYBLUR_E2E_VIDEO to run the end-to-end flow on a real clip")
        }
        let startFrame = Int(env["MANTYBLUR_E2E_FRAME"] ?? "300") ?? 300
        outDir = URL(fileURLWithPath: env["MANTYBLUR_E2E_OUT"] ?? NSTemporaryDirectory()).appendingPathComponent("mantyblur-e2e")
        try? FileManager.default.removeItem(at: outDir)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let engineDir = try XCTUnwrap(EngineClient.findEngineDir(searchingUpFrom: [URL(fileURLWithPath: #filePath)]))
        setenv("MANTYBLUR_ENGINE_DIR", engineDir.path, 1)
        setenv("MANTYBLUR_PROJECTS_DIR", outDir.appendingPathComponent("projects").path, 1)

        let model = AppModel()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1400, height: 900), styleMask: [.titled, .resizable],
                          backing: .buffered, defer: false)
        window.contentView = NSHostingView(rootView: ContentView().environmentObject(model))

        model.startEngine()
        try await waitUntil(60, "engine ready") { if case .ready = model.engineState { return true }; return false }

        model.openVideo(URL(fileURLWithPath: videoPath))
        try await waitUntil(600, "video opened") { model.project != nil && !model.busy }
        let project = try XCTUnwrap(model.project)

        model.setFrame(startFrame)
        try await waitUntil(30, "faces detected") { !model.faces.isEmpty }
        try await snapshot("1_frame_with_faces")

        model.beginNewObject()
        let face = try XCTUnwrap(model.faces.max { $0.box.width * $0.box.height < $1.box.width * $1.box.height })
        model.applyFace(face)
        try await waitUntil(60, "preview mask") { model.draft?.preview != nil || model.draft?.previewError != nil }
        let draft = try XCTUnwrap(model.draft)
        XCTAssertNil(draft.previewError)
        XCTAssertTrue(draft.previewPresent, "the picked face must produce a mask")
        try await snapshot("2_preview_mask")

        // keep the run short: track ~300 frames around the prompt
        let lo = max(0, startFrame - 100), hi = min(project.numFrames - 1, startFrame + 200)
        model.draft?.rangeLo = lo
        model.draft?.rangeHi = hi
        model.confirmDraft()
        try await waitUntil(5, "track started") { model.busy }
        try await snapshot("3_tracking_progress")
        try await waitUntil(900, "track finished") { !model.busy }
        XCTAssertEqual(model.objects.map(\.id), [1], "fresh project: exactly the one person we picked")
        let obj = try XCTUnwrap(model.objects.first)
        XCTAssertEqual(obj.present.first?.lowerBound ?? -1, lo, "found from the start of the range")
        XCTAssertGreaterThan(obj.presentFrames, (hi - lo) / 2)
        model.setFrame(startFrame + 50)
        try await waitUntil(10, "overlay") { model.overlayImage != nil }
        try await snapshot("4_tracked_overlay")
        XCTAssertEqual(obj.segments.filter { $0.status == .anchor }.first?.range.contains(startFrame), true,
                       "the segment holding the prompt frame is the verified one")

        // identity review: a suspect segment shows the review bar; "맞음" clears it
        if let s = obj.suspects.first {
            model.setFrame(s.range.lowerBound)
            try await waitUntil(10, "overlay") { model.overlayImage != nil || !model.busy }
            try await snapshot("4b_review_bar")
            let before = obj.suspects.count
            model.review(obj.id, s.range, .ok)
            try await waitUntil(5, "review started") { model.busy }
            try await waitUntil(30, "review finished") { !model.busy }
            XCTAssertEqual(model.objects.first?.suspects.count, before - 1)
        }

        // whole-video render must be refused (frames outside the range were never analysed) ...
        let out = outDir.appendingPathComponent("e2e_out.mov")
        // the source itself is never accepted as output
        model.render(to: URL(fileURLWithPath: videoPath))
        XCTAssertNotNil(model.alertMessage)
        model.alertMessage = nil
        model.render(to: out)
        try await waitUntil(30, "render confirmation") { model.renderConfirmation != nil }
        let confirm = try XCTUnwrap(model.renderConfirmation)
        XCTAssertTrue(confirm.accepted.suspects != nil || confirm.accepted.unanalysed != nil || confirm.accepted.lost != nil,
                      "first warning is about unreviewed, lost or unanalysed frames")
        try await snapshot("5_render_confirmation")
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        // walk the confirmations the way the dialog's "그래도 렌더" button does
        while let c = model.renderConfirmation {
            model.renderConfirmation = nil
            model.render(to: c.out, kind: c.kind, accepted: c.accepted)
            try await waitUntil(60, "next step") { model.renderConfirmation != nil || model.busy }
        }
        try await waitUntil(5, "render started") { model.busy }
        try await waitUntil(1800, "render finished") { !model.busy }
        XCTAssertNil(model.alertMessage)
        XCTAssertEqual(model.lastOutput, out)
        XCTAssertEqual(model.mode, .result)
        XCTAssertTrue(FileManager.default.fileExists(atPath: out.path))
        try await snapshot("6_result_view")

        model.stopEngine()
    }

    /// Identity review on an already tracked project (no SAM run): suspect segments are listed,
    /// the review bar appears inside one, "exclude" turns it into lost frames, "ok" verifies one,
    /// and render asks about the remaining ones first. Mutates the project, so point it at a copy.
    ///     MANTYBLUR_E2E_VIDEO=/path/clip.MP4 MANTYBLUR_E2E_REVIEW_PROJECTS=/tmp/copy/projects \
    ///     swift test --filter EndToEndTests/testReviewSuspectSegments
    func testReviewSuspectSegments() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let videoPath = env["MANTYBLUR_E2E_VIDEO"], let projects = env["MANTYBLUR_E2E_REVIEW_PROJECTS"] else {
            throw XCTSkip("set MANTYBLUR_E2E_VIDEO and MANTYBLUR_E2E_REVIEW_PROJECTS (a tracked project copy)")
        }
        outDir = URL(fileURLWithPath: env["MANTYBLUR_E2E_OUT"] ?? NSTemporaryDirectory()).appendingPathComponent("mantyblur-e2e-review")
        try? FileManager.default.removeItem(at: outDir)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let engineDir = try XCTUnwrap(EngineClient.findEngineDir(searchingUpFrom: [URL(fileURLWithPath: #filePath)]))
        setenv("MANTYBLUR_ENGINE_DIR", engineDir.path, 1)
        setenv("MANTYBLUR_PROJECTS_DIR", projects, 1)

        let model = AppModel()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1400, height: 900), styleMask: [.titled, .resizable],
                          backing: .buffered, defer: false)
        window.contentView = NSHostingView(rootView: ContentView().environmentObject(model))
        model.startEngine()
        try await waitUntil(60, "engine ready") { if case .ready = model.engineState { return true }; return false }
        model.openVideo(URL(fileURLWithPath: videoPath))
        try await waitUntil(600, "video opened") { model.project != nil && !model.busy }
        let obj = try XCTUnwrap(model.objects.first, "the project must already have a tracked person")
        XCTAssertGreaterThan(obj.suspects.count, 1, "needs at least two suspect segments")
        XCTAssertFalse(obj.segments.filter { $0.status != .suspect }.isEmpty, "a verified segment exists")

        model.setFrame(0)
        model.gotoNextSuspect()
        let first = try XCTUnwrap(obj.suspects.first)
        XCTAssertEqual(model.frame, first.range.lowerBound)
        model.setFrame((first.range.lowerBound + first.range.upperBound) / 2)
        try await waitUntil(10, "overlay") { model.overlayImage != nil }
        try await snapshot("1_review_bar")

        model.review(obj.id, first.range, .exclude)
        try await waitUntil(5, "review started") { model.busy }
        try await waitUntil(60, "review finished") { !model.busy }
        var now = try XCTUnwrap(model.objects.first)
        XCTAssertEqual(now.suspects.count, obj.suspects.count - 1)
        XCTAssertEqual(now.presentFrames(in: first.range), 0, "excluded frames get no effect")
        XCTAssertTrue(now.lost.contains { $0.contains(first.range.lowerBound) })
        try await waitUntil(10, "overlay cleared") { model.overlayImage == nil }
        try await snapshot("2_after_exclude")

        let second = try XCTUnwrap(now.suspects.first)
        model.review(obj.id, second.range, .ok)
        try await waitUntil(5, "review started") { model.busy }
        try await waitUntil(60, "review finished") { !model.busy }
        now = try XCTUnwrap(model.objects.first)
        XCTAssertEqual(now.suspects.count, obj.suspects.count - 2)
        XCTAssertEqual(now.segments.first { $0.range == second.range }?.status, .reviewed)

        if !now.suspects.isEmpty {
            model.render(to: outDir.appendingPathComponent("never.mov"))
            let c = try XCTUnwrap(model.renderConfirmation)
            XCTAssertEqual(c.accepted.suspects, model.currentSuspects, "unreviewed segments are asked about first")
            XCTAssertNil(c.accepted.lost)
            try await snapshot("3_render_asks_about_suspects")
            model.renderConfirmation = nil
        }
        model.stopEngine()
    }

    /// Work range + matte export on an already tracked project (no SAM run). Point it at a copy.
    ///     MANTYBLUR_E2E_VIDEO=/path/clip.MP4 MANTYBLUR_E2E_REVIEW_PROJECTS=/tmp/copy/projects \
    ///     MANTYBLUR_E2E_RANGE=3000-3600 swift test --filter EndToEndTests/testWorkRangeAndMatteExport
    /// The range must lie inside verified (anchor/reviewed) tracking with no lost frames.
    func testWorkRangeAndMatteExport() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let videoPath = env["MANTYBLUR_E2E_VIDEO"], let projects = env["MANTYBLUR_E2E_REVIEW_PROJECTS"],
              let rangeText = env["MANTYBLUR_E2E_RANGE"] else {
            throw XCTSkip("set MANTYBLUR_E2E_VIDEO, MANTYBLUR_E2E_REVIEW_PROJECTS and MANTYBLUR_E2E_RANGE=lo-hi")
        }
        let parts = rangeText.split(separator: "-").compactMap { Int($0) }
        let (lo, hi) = (parts[0], parts[1])
        outDir = URL(fileURLWithPath: env["MANTYBLUR_E2E_OUT"] ?? NSTemporaryDirectory()).appendingPathComponent("mantyblur-e2e-matte")
        try? FileManager.default.removeItem(at: outDir)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let engineDir = try XCTUnwrap(EngineClient.findEngineDir(searchingUpFrom: [URL(fileURLWithPath: #filePath)]))
        setenv("MANTYBLUR_ENGINE_DIR", engineDir.path, 1)
        setenv("MANTYBLUR_PROJECTS_DIR", projects, 1)

        let model = AppModel()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1400, height: 900), styleMask: [.titled, .resizable],
                          backing: .buffered, defer: false)
        window.contentView = NSHostingView(rootView: ContentView().environmentObject(model))
        model.startEngine()
        try await waitUntil(60, "engine ready") { if case .ready = model.engineState { return true }; return false }
        model.openVideo(URL(fileURLWithPath: videoPath))
        try await waitUntil(600, "video opened") { model.project != nil && !model.busy }
        if model.project!.hasWorkRange {
            model.clearWorkRange()
            try await waitUntil(30, "range cleared") { !model.busy }
        }
        XCTAssertFalse(model.currentSuspects.isEmpty, "the whole clip has unreviewed segments")

        model.setFrame(lo)
        model.setWorkStart()
        try await waitUntil(30, "start set") { !model.busy }
        model.setFrame(hi)
        model.setWorkEnd()
        try await waitUntil(30, "end set") { !model.busy }
        XCTAssertEqual(model.project?.workRange, lo...hi)
        XCTAssertTrue(model.currentSuspects.isEmpty, "nothing to review inside the work range")
        model.setFrame((lo + hi) / 2)
        try await waitUntil(10, "overlay") { model.overlayImage != nil }
        try await snapshot("1_work_range")

        // a new person's draft defaults to the work range
        model.beginNewObject()
        XCTAssertEqual(model.draft.map { $0.rangeLo...$0.rangeHi }, lo...hi)
        try await snapshot("2_new_person_range")
        model.cancelDraft()

        let out = outDir.appendingPathComponent("matte.mov")
        model.render(to: outDir.appendingPathComponent("matte.mp4"), kind: .matte)
        XCTAssertNotNil(model.alertMessage, "matte must be .mov")
        model.alertMessage = nil
        model.render(to: out, kind: .matte)
        XCTAssertNil(model.renderConfirmation, "verified range: no confirmation needed")
        try await waitUntil(5, "matte started") { model.busy }
        try await waitUntil(1800, "matte finished") { !model.busy }
        XCTAssertNil(model.alertMessage)
        XCTAssertNotNil(model.infoMessage)
        XCTAssertEqual(model.revealTargets, [out])
        XCTAssertTrue(FileManager.default.fileExists(atPath: out.path))
        try await snapshot("3_matte_done")
        model.stopEngine()
    }

    /// Audio stems on the real clip with the real BandIt model: export, the overwrite question,
    /// then files that line up with the source (same sample count, timecode-stamped).
    func testAudioStemExport() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let videoPath = env["MANTYBLUR_E2E_VIDEO"], let projects = env["MANTYBLUR_E2E_REVIEW_PROJECTS"] else {
            throw XCTSkip("set MANTYBLUR_E2E_VIDEO and MANTYBLUR_E2E_REVIEW_PROJECTS (optional MANTYBLUR_E2E_RANGE=lo-hi)")
        }
        outDir = URL(fileURLWithPath: env["MANTYBLUR_E2E_OUT"] ?? NSTemporaryDirectory()).appendingPathComponent("mantyblur-e2e-audio")
        try? FileManager.default.removeItem(at: outDir)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let engineDir = try XCTUnwrap(EngineClient.findEngineDir(searchingUpFrom: [URL(fileURLWithPath: #filePath)]))
        setenv("MANTYBLUR_ENGINE_DIR", engineDir.path, 1)
        setenv("MANTYBLUR_PROJECTS_DIR", projects, 1)

        let model = AppModel()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1400, height: 900), styleMask: [.titled, .resizable],
                          backing: .buffered, defer: false)
        window.contentView = NSHostingView(rootView: ContentView().environmentObject(model))
        model.startEngine()
        try await waitUntil(60, "engine ready") { if case .ready = model.engineState { return true }; return false }
        model.openVideo(URL(fileURLWithPath: videoPath))
        try await waitUntil(600, "video opened") { model.project != nil && !model.busy }
        if let rangeText = env["MANTYBLUR_E2E_RANGE"] {
            let parts = rangeText.split(separator: "-").compactMap { Int($0) }
            model.setFrame(parts[0]); model.setWorkStart()
            try await waitUntil(30, "start set") { !model.busy }
            model.setFrame(parts[1]); model.setWorkEnd()
            try await waitUntil(30, "end set") { !model.busy }
        } else if model.project!.hasWorkRange {
            model.clearWorkRange()
            try await waitUntil(30, "range cleared") { !model.busy }
        }

        model.tool = .audio
        model.exportAudio(to: outDir)
        try await waitUntil(5, "audio started") { model.busy }
        try await snapshot("1_audio_running")
        try await waitUntil(1800, "audio finished") { !model.busy }
        XCTAssertNil(model.alertMessage)
        let message = try XCTUnwrap(model.infoMessage)
        XCTAssertTrue(message.contains("타임코드"), message)
        let urls = model.audioStemURLs(in: outDir)
        // the engine reports resolved paths (/tmp -> /private/tmp)
        XCTAssertEqual(model.revealTargets.map { $0.resolvingSymlinksInPath() }, urls.map { $0.resolvingSymlinksInPath() })
        model.infoMessage = nil
        try await snapshot("2_audio_done")

        // a second export into the same folder asks first, and replaces only after "yes"
        model.exportAudio(to: outDir)
        try await waitUntil(30, "overwrite question") { model.audioOverwrite != nil && !model.busy }
        XCTAssertEqual(model.audioOverwrite, outDir)
        model.audioOverwrite = nil

        let source = try probeAudio(URL(fileURLWithPath: videoPath))
        for url in urls {
            let wav = try probeAudio(url)
            XCTAssertEqual(wav["duration_ts"], source["duration_ts"], url.lastPathComponent)
            XCTAssertEqual(wav["sample_rate"], source["sample_rate"])
            XCTAssertNotNil(wav["time_reference"], "BWF timecode missing in \(url.lastPathComponent)")
        }
        model.stopEngine()
    }

    /// Replacing the clip's sound in a new .mov: video copied, same length, PCM audio, timecode kept.
    func testRemixVideo() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let videoPath = env["MANTYBLUR_E2E_VIDEO"], let projects = env["MANTYBLUR_E2E_REVIEW_PROJECTS"] else {
            throw XCTSkip("set MANTYBLUR_E2E_VIDEO and MANTYBLUR_E2E_REVIEW_PROJECTS")
        }
        outDir = URL(fileURLWithPath: env["MANTYBLUR_E2E_OUT"] ?? NSTemporaryDirectory()).appendingPathComponent("mantyblur-e2e-remix")
        try? FileManager.default.removeItem(at: outDir)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let engineDir = try XCTUnwrap(EngineClient.findEngineDir(searchingUpFrom: [URL(fileURLWithPath: #filePath)]))
        setenv("MANTYBLUR_ENGINE_DIR", engineDir.path, 1)
        setenv("MANTYBLUR_PROJECTS_DIR", projects, 1)

        let model = AppModel()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1400, height: 900), styleMask: [.titled, .resizable],
                          backing: .buffered, defer: false)
        window.contentView = NSHostingView(rootView: ContentView().environmentObject(model))
        model.startEngine()
        try await waitUntil(60, "engine ready") { if case .ready = model.engineState { return true }; return false }
        model.openVideo(URL(fileURLWithPath: videoPath))
        try await waitUntil(600, "video opened") { model.project != nil && !model.busy }
        model.tool = .audio
        // separate once, then play: the video follows the mixed sound
        model.loadSound(separate: true)
        try await waitUntil(5, "analysis started") { model.busy }
        try await waitUntil(1800, "analysis finished") { !model.busy && model.soundAnalysis != nil }
        let analysis = try XCTUnwrap(model.soundAnalysis)
        XCTAssertEqual(analysis.sampleRate, 48000)
        try await waitUntil(60, "waveforms") { model.mixer.waveforms.count == 4 }
        model.mixer.play(from: 10)
        try await waitUntil(5, "sound started") { model.mixer.soundPosition() != nil }
        try await Task.sleep(nanoseconds: 2_000_000_000)
        XCTAssertTrue(model.mixer.isPlaying)
        // the sound actually rendered vs the picture (both on the video timeline)
        let heard = try XCTUnwrap(model.mixer.soundPosition()), seen = model.mixer.videoPosition()
        XCTAssertEqual(heard, 12, accuracy: 0.3)  // 2 s after the sound started at 10
        XCTAssertEqual(seen, heard, accuracy: 0.1, "video \(seen) vs sound \(heard), output latency \(model.mixer.outputLatency)")
        // scrubbing pauses, and playing resumes where it was let go
        model.mixer.scrub(30); model.mixer.scrub(40)
        XCTAssertFalse(model.mixer.isPlaying)
        model.mixer.endScrub()
        XCTAssertTrue(model.mixer.isPlaying)
        XCTAssertEqual(model.mixer.time, 40, accuracy: 0.05)
        try await snapshot("0_sound_editor")
        model.mixer.stop()

        let out = outDir.appendingPathComponent("clip_음악제거.mov")
        model.remixAudio(to: out)
        try await waitUntil(5, "remix started") { model.busy }
        try await snapshot("1_remix_running")
        try await waitUntil(1800, "remix finished") { !model.busy }
        XCTAssertNil(model.alertMessage)
        XCTAssertTrue(try XCTUnwrap(model.infoMessage).contains("clip_음악제거.mov"))
        XCTAssertEqual(model.revealTargets.map { $0.resolvingSymlinksInPath() }, [out.resolvingSymlinksInPath()])
        let src = try probeAudio(URL(fileURLWithPath: videoPath)), mixed = try probeAudio(out)
        XCTAssertEqual(mixed["sample_rate"], src["sample_rate"])
        XCTAssertEqual(mixed["duration_ts"], src["duration_ts"])
        model.stopEngine()
    }

    /// sample_rate / duration_ts of the first audio stream and the BWF time_reference, via ffprobe.
    private func probeAudio(_ url: URL) throws -> [String: String] {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/ffprobe")
        p.arguments = ["-v", "error", "-select_streams", "a:0", "-show_entries",
                       "stream=sample_rate,duration_ts:format_tags=time_reference", "-of", "default=nw=1", url.path]
        let pipe = Pipe()
        p.standardOutput = pipe
        try p.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        var out: [String: String] = [:]
        for line in String(decoding: data, as: UTF8.self).split(separator: "\n") {
            let kv = line.split(separator: "=", maxSplits: 1).map(String.init)
            if kv.count == 2 { out[kv[0].replacingOccurrences(of: "TAG:", with: "")] = kv[1] }
        }
        return out
    }

    private func waitUntil(_ seconds: Double, _ what: String, _ cond: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(seconds)
        while !cond() {
            if Date() > deadline { XCTFail("timed out waiting for \(what)"); throw CancellationError() }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
    }

    private func snapshot(_ name: String) async throws {
        try await Task.sleep(nanoseconds: 400_000_000)  // let SwiftUI apply the latest state
        let view = try XCTUnwrap(window.contentView)
        view.layoutSubtreeIfNeeded()
        let rep = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: rep)
        let png = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        try png.write(to: outDir.appendingPathComponent("\(name).png"))
    }
}
