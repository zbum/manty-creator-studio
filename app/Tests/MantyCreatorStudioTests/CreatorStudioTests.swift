import Foundation
import XCTest

@testable import MantyCreatorStudio

final class ToolTests: XCTestCase {
    func testClipToolsAndShortcutsOrder() {
        // work order: home, shooting, before the edit, after the edit (⌘0…⌘6)
        XCTAssertEqual(AppModel.Tool.allCases, [.home, .prompter, .audio, .timeline, .mosaic, .subtitles, .routeMap])
        XCTAssertEqual(AppModel.Tool.allCases.filter(\.usesClip), [.audio, .mosaic, .subtitles])
        XCTAssertEqual(AppModel.Tool.allCases.compactMap(\.stage),
                       [.shoot, .beforeEdit, .afterEdit, .afterEdit, .afterEdit, .afterEdit])
    }

    func testImportedTimelineAndUsedFrames() throws {
        let r: JSONValue = [
            "name": "편집", "fps": .number(29.97), "duration": .number(20),
            "clips": [
                ["track": "V1", "kind": "video", "name": "a", "path": "/x/a.MP4", "exists": .bool(true),
                 "source_in": .number(10), "source_out": .number(15), "record_in": .number(0), "record_out": .number(5)],
                ["track": "V2", "kind": "video", "name": "b", "path": .null, "exists": .bool(false),
                 "source_in": .number(0), "source_out": .number(2), "record_in": .number(1), "record_out": .number(3)],
                ["track": "A1", "kind": "audio", "name": "a", "path": "/x/a.MP4", "exists": .bool(true),
                 "source_in": .number(10), "source_out": .number(15), "record_in": .number(0), "record_out": .number(5)],
            ],
            "files": [["path": "/x/a.MP4", "exists": .bool(true), "used": [[.number(10), .number(15)], [.number(30), .number(31)]],
                       "used_video": [[.number(10), .number(15)]]]],
        ]
        let t = try ImportedTimeline(r, source: URL(fileURLWithPath: "/x/e.otio"))
        XCTAssertEqual(t.tracks, ["V2", "V1", "A1"])  // editor order: upper video tracks first
        XCTAssertEqual(t.clips.count, 3)
        XCTAssertTrue(t.clips[2].isAudio)
        XCTAssertEqual(t.file("/x/a.MP4")?.usedSeconds ?? 0, 6, accuracy: 1e-9)
        XCTAssertNil(t.file(nil))
        XCTAssertEqual(t.file("/x/a.MP4")?.usedVideo, [10...15])
        // used seconds → frames on the open video: 10 s–31 s at 30 fps of a 1000-frame clip
        XCTAssertEqual(AppModel.frames(of: 10...31, fps: 30, numFrames: 1000), 300...929)
        XCTAssertEqual(AppModel.frames(of: 10...99, fps: 30, numFrames: 1000), 300...999)  // clamped
        XCTAssertThrowsError(try ImportedTimeline(["name": "x"], source: URL(fileURLWithPath: "/x")))
    }
}

final class ProtocolTests: XCTestCase {
    func testEngineEnvironmentDropsXcodeMetalValidation() {
        let env = EngineClient.engineEnvironment([
            "MTL_DEBUG_LAYER": "1", "METAL_DEVICE_WRAPPER_TYPE": "1",
            "DYLD_INSERT_LIBRARIES": "/x/libMainThreadChecker.dylib",
            "HOME": "/Users/me", "MANTYBLUR_ENGINE_DIR": "/e", "PATH": "/usr/bin",
        ])
        XCTAssertNil(env["MTL_DEBUG_LAYER"])
        XCTAssertNil(env["METAL_DEVICE_WRAPPER_TYPE"])
        XCTAssertNil(env["DYLD_INSERT_LIBRARIES"])
        XCTAssertEqual(env["HOME"], "/Users/me")
        XCTAssertEqual(env["MANTYBLUR_ENGINE_DIR"], "/e")
        XCTAssertTrue(env["PATH"]!.hasPrefix("/opt/homebrew/bin"))
        XCTAssertEqual(env["PYTHONUNBUFFERED"], "1")
    }

    func testJSONValueRoundTripAndAccessors() throws {
        let line = #"{"id":3,"event":"result","ok":true,"score":null,"r":[[0,4],[9,9]],"faces":[{"box":[0.1,0.2,0.3,0.4]}]}"#
        let v = try JSONDecoder().decode(JSONValue.self, from: Data(line.utf8))
        XCTAssertEqual(v["id"]?.int, 3)
        XCTAssertEqual(v["ok"]?.bool, true)
        XCTAssertEqual(v["score"], .null)
        XCTAssertNil(v["score"]?.double)
        XCTAssertEqual(v["r"]?.ranges, [0...4, 9...9])
        XCTAssertEqual(v["faces"]?.array?.first?["box"]?.array?.compactMap(\.double), [0.1, 0.2, 0.3, 0.4])
        let again = try JSONDecoder().decode(JSONValue.self, from: JSONEncoder().encode(v))
        XCTAssertEqual(again, v)
    }

    func testLineSplitterHandlesPartialChunksAndCarriageReturns() {
        let s = LineSplitter(splitOnCR: true)
        XCTAssertEqual(s.feed(Data("ab".utf8)), [])
        XCTAssertEqual(s.feed(Data("c\nprog 1\rprog 2\r".utf8)), ["abc", "prog 1", "prog 2"])
        let j = LineSplitter(splitOnCR: false)
        XCTAssertEqual(j.feed(Data("{\"a\":\"x\ry\"}\n".utf8)), ["{\"a\":\"x\ry\"}"])
    }

    func testFacePromptGrowsBoxAndAddsChinAndForeheadPoints() {
        let face = CGRect(x: 0.4, y: 0.2, width: 0.1, height: 0.2)
        let (box, pts) = FacePrompt.make(from: face)
        XCTAssertEqual(box.minX, 0.375, accuracy: 1e-9)
        XCTAssertEqual(box.width, 0.15, accuracy: 1e-9)
        XCTAssertEqual(box.minY, 0.15, accuracy: 1e-9)
        XCTAssertEqual(pts.count, 2)
        XCTAssertTrue(pts.allSatisfy { face.insetBy(dx: -1e-9, dy: -1e-9).contains($0) })
        // clamped at the frame edge
        let edge = FacePrompt.make(from: CGRect(x: 0, y: 0, width: 0.2, height: 0.2)).box
        XCTAssertEqual(edge.minX, 0)
        XCTAssertEqual(edge.minY, 0)
    }

    func testObjectSegmentLookup() throws {
        let v = try JSONDecoder().decode(JSONValue.self, from: Data(
            #"{"obj":2,"present_ranges":[[0,99],[200,299]],"lost_ranges":[[100,199]],"unanalysed_ranges":[[300,399]]}"#.utf8))
        let o = TrackedObject(v)
        XCTAssertEqual(o.segment(containing: 150)?.range, 100...199)
        XCTAssertEqual(o.segment(containing: 350)?.range, 300...399)
        XCTAssertEqual(o.presentFrames, 200)
        XCTAssertEqual(o.unanalysedFrames, 100)
        XCTAssertEqual(o.presentFrames(in: 50...249), 100)
        XCTAssertEqual(o.presentFrames(in: 120...180), 0, "no present range overlaps")
        XCTAssertEqual(o.presentFrames(in: 300...399), 0)
        XCTAssertNil(o.error)
    }

    /// A correction must not re-track frames outside the stretch being fixed (re-tracking good
    /// frames with a weaker prompt can turn them into "lost", i.e. unblurred).
    func testCorrectionRangeStaysInsideTheSegment() throws {
        let v = try JSONDecoder().decode(JSONValue.self, from: Data(
            #"{"obj":1,"present_ranges":[[0,99],[200,299]],"lost_ranges":[[100,199]],"unanalysed_ranges":[[300,399]]}"#.utf8))
        let o = TrackedObject(v)
        XCTAssertEqual(o.correctionRange(at: 150, numFrames: 400), 100...199)  // lost: just that stretch
        XCTAssertEqual(o.correctionRange(at: 250, numFrames: 400), 250...299)  // wrong person from here on
        XCTAssertEqual(o.correctionRange(at: 320, numFrames: 400), 300...399)  // never analysed
        XCTAssertEqual(o.correctionRange(at: 10, numFrames: 400), 10...99)
    }

    /// Only segments holding a prompt frame (or reviewed) are trusted; a correction inside an
    /// unreviewed segment re-analyses that whole segment.
    func testSuspectSegmentsAreParsedAndDriveCorrection() throws {
        let v = try JSONDecoder().decode(JSONValue.self, from: Data(#"""
            {"obj":1,"present_ranges":[[0,299]],"lost_ranges":[],"unanalysed_ranges":[],
             "segments":[{"range":[0,99],"reason":"start","status":"anchor"},
                         {"range":[100,199],"reason":"jump","status":"suspect"},
                         {"range":[200,299],"reason":"reacquire","status":"reviewed"},
                         {"range":[5,1],"reason":"jump","status":"suspect"},
                         {"range":[300,310],"status":"bogus"}]}
            """#.utf8))
        let o = TrackedObject(v)
        XCTAssertEqual(o.segments.map(\.range), [0...99, 100...199, 200...299], "malformed segments are dropped")
        XCTAssertEqual(o.suspects.map(\.range), [100...199])
        XCTAssertEqual(o.suspect(containing: 150)?.reasonText, "마스크가 갑자기 바뀜")
        XCTAssertNil(o.suspect(containing: 250))
        XCTAssertEqual(o.correctionRange(at: 150, numFrames: 300), 100...199)
        XCTAssertEqual(o.correctionRange(at: 50, numFrames: 300), 50...299)
    }

    func testWorkRangeAndInRangeFieldsAreParsed() throws {
        let v = try JSONDecoder().decode(JSONValue.self, from: Data(#"""
            {"video":"/v.mp4","work":"/w","frames_dir":"/w/frames","num_frames":100,"analysis_w":160,"analysis_h":90,
             "display_w":320,"display_h":180,"fps":30,"work_range":[10,49],
             "objects":[{"obj":1,"present_ranges":[[0,99]],"lost_ranges":[[60,69]],"unanalysed_ranges":[],
                         "lost_in_range":[],"unanalysed_in_range":[],
                         "segments":[{"range":[0,59],"reason":"start","status":"anchor","active":true},
                                     {"range":[70,99],"reason":"reacquire","status":"suspect","active":false}]}]}
            """#.utf8))
        let p = try ProjectInfo(v)
        XCTAssertEqual(p.workRange, 10...49)
        XCTAssertTrue(p.hasWorkRange)
        let o = try XCTUnwrap(TrackedObject.list(v["objects"]).first)
        XCTAssertTrue(o.suspects.isEmpty, "a suspect segment outside the work range needs no review")
        XCTAssertEqual(o.lost, [60...69])
        XCTAssertTrue(o.lostInRange.isEmpty)

        var full = v.object!
        full["work_range"] = nil
        XCTAssertFalse(try ProjectInfo(.object(full)).hasWorkRange, "no work range = the whole clip")
    }

    func testObjectErrorIsCarried() throws {
        let v = try JSONDecoder().decode(JSONValue.self, from: Data(#"{"obj":3,"error":"broken"}"#.utf8))
        XCTAssertEqual(TrackedObject(v).error, "broken")
    }

    /// "Track" is allowed only for the exact prompt whose preview showed the person.
    func testDraftConfirmRequiresFreshPreview() {
        var d = PromptDraft(obj: 1, isNew: true, frame: 10, rangeLo: 0, rangeHi: 99)
        d.box = CGRect(x: 0.1, y: 0.1, width: 0.2, height: 0.2)
        XCTAssertFalse(d.canConfirm)
        d.previewPresent = true
        d.previewKey = d.key
        XCTAssertTrue(d.canConfirm)
        d.negatives.append(CGPoint(x: 0.15, y: 0.15))  // edited after the preview
        XCTAssertFalse(d.canConfirm)
        d.previewKey = d.key
        d.previewPresent = false  // new preview found nobody
        XCTAssertFalse(d.canConfirm)
        d.previewPresent = true
        d.previewKey = d.key
        XCTAssertTrue(d.canConfirm)
        d.model = "large"  // previewed with another model
        XCTAssertFalse(d.canConfirm)
        d.clearPreview()
        XCTAssertNil(d.previewKey)
    }
}

/// Swift client ↔ real Python engine (no SAM model needed: open/status/faces/overlay/errors).
@MainActor
final class EngineIntegrationTests: XCTestCase {
    private func ffmpeg(_ args: [String]) throws {
        let ff = Process()
        ff.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/ffmpeg")
        ff.arguments = ["-v", "error", "-y"] + args
        try ff.run(); ff.waitUntilExit()
        XCTAssertEqual(ff.terminationStatus, 0)
    }

    private func waitUntil(_ seconds: Double, _ what: String, _ cond: () -> Bool) async throws {
        let end = Date().addingTimeInterval(seconds)
        while !cond() {
            if Date() > end { XCTFail("timed out waiting for \(what)"); throw CancellationError() }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
    }

    /// One opened file for the clip tools: an audio file opens without analysis (mosaic is
    /// not available for it), a video replaces it.
    func testOpenAudioFileThenVideo() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mb-open-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp); unsetenv("MANTYBLUR_PROJECTS_DIR") }
        setenv("MANTYBLUR_PROJECTS_DIR", tmp.appendingPathComponent("projects").path, 1)  // never the user's cache
        let wav = tmp.appendingPathComponent("narration.wav"), clip = tmp.appendingPathComponent("clip.mov")
        try ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.5", "-ac", "2", wav.path])
        try ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", clip.path])

        let model = AppModel()
        model.startEngine()
        defer { model.stopEngine() }
        try await waitUntil(60, "engine ready") { model.engineReady }

        model.tool = .mosaic
        model.openMedia(wav)
        try await waitUntil(20, "audio file opened") { model.audioFile != nil }
        XCTAssertNil(model.project)
        XCTAssertEqual(model.mediaURL?.lastPathComponent, "narration.wav")
        XCTAssertEqual(model.tool, .audio)  // the mosaic tool has nothing to show for audio
        XCTAssertEqual(model.audioFile?.sampleRate, 48000)
        XCTAssertEqual(model.audioFile?.duration ?? 0, 1.5, accuracy: 0.05)
        XCTAssertEqual(model.audioStemURLs(in: tmp).map(\.lastPathComponent),
                       ["narration_speech.wav", "narration_effects.wav", "narration_music.wav"])

        model.openMedia(clip)
        try await waitUntil(60, "video opened") { model.project != nil && !model.busy }
        XCTAssertNil(model.audioFile)
        XCTAssertEqual(model.mediaURL?.lastPathComponent, "clip.mov")
        XCTAssertEqual(model.tool, .audio)  // a clip tool stays as it is

        model.openMedia(tmp.appendingPathComponent("missing.wav"))
        try await waitUntil(20, "error shown") { model.alertMessage != nil }
        XCTAssertEqual(model.mediaURL?.lastPathComponent, "clip.mov")  // a failed open changes nothing
    }

    func testClientTalksToRealEngine() async throws {
        let engineDir = try XCTUnwrap(EngineClient.findEngineDir(searchingUpFrom: [URL(fileURLWithPath: #filePath)]), "engine/.venv not found above the test bundle")
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mb-swift-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let clip = tmp.appendingPathComponent("clip.mov")
        let ff = Process()
        ff.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/ffmpeg")
        ff.arguments = ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", clip.path]
        try ff.run(); ff.waitUntilExit()
        XCTAssertEqual(ff.terminationStatus, 0)

        let client = EngineClient()
        let ready = try await client.start(engineDir: engineDir)
        XCTAssertEqual(ready["protocol"]?.int, 1)

        do {
            _ = try await client.call("status")
            XCTFail("status without an open video must fail")
        } catch let e as EngineError {
            XCTAssertTrue(e.message.contains("no video open"), e.message)
        }

        var progressEvents = 0
        let r = try await client.call("open", ["video": .string(clip.path), "projects_root": .string(tmp.appendingPathComponent("projects").path)],
                                      progress: { _ in progressEvents += 1 })
        let project = try ProjectInfo(r)
        XCTAssertEqual(project.numFrames, 30)
        XCTAssertEqual(project.fps, 30, accuracy: 0.01)
        XCTAssertTrue(FileManager.default.fileExists(atPath: project.frameURL(29).path))
        XCTAssertTrue(project.work.path.hasPrefix(tmp.path))

        let faces = try await client.call("faces", ["frame": 0])
        XCTAssertEqual(faces["faces"]?.array?.count, 0)
        let ov = try await client.call("overlay", ["frame": 3])
        XCTAssertEqual(ov["mask_png"], .null)

        do {
            _ = try await client.call("render", ["out": .string(tmp.appendingPathComponent("o.mov").path)])
            XCTFail("render without objects must fail")
        } catch let e as EngineError {
            XCTAssertTrue(e.message.contains("no tracked objects"), e.message)
        }

        // audio stems need no tracked person; a clip without sound is refused with a code
        let stems = tmp.appendingPathComponent("stems")
        do {
            _ = try await client.call("export_audio", AppModel.audioParams(dir: stems, video: clip, workRange: 0...29, overwrite: false))
            XCTFail("a clip without audio has no stems")
        } catch let e as EngineError {
            XCTAssertEqual(e.code, "no_audio", e.message)
        }

        // closing stdin shuts the engine down cleanly
        let exited = expectation(description: "engine exited")
        client.onExit = { code, signaled in XCTAssertEqual(code, 0); XCTAssertFalse(signaled); exited.fulfill() }
        client.stop()
        await fulfillment(of: [exited], timeout: 20)
    }
}

final class JobProgressTests: XCTestCase {
    @MainActor
    func testRateAndEtaFromProgressSamples() {
        var job = AppModel.Job(label: "t", fraction: nil, requestID: nil, cancellable: true)
        job.update(EngineProgress(stage: "track", done: 0, total: 1000))
        XCTAssertNil(job.rate)
        XCTAssertNil(job.etaSeconds)
        // pretend the first sample was 10 s ago
        job.firstSample = (Date().addingTimeInterval(-10), 0)
        job.update(EngineProgress(stage: "track", done: 100, total: 1000))
        XCTAssertEqual(job.rate ?? 0, 10, accuracy: 0.2)
        XCTAssertEqual(job.etaSeconds ?? 0, 90, accuracy: 2)
        XCTAssertEqual(job.fraction ?? 0, 0.1, accuracy: 1e-9)
    }

    func testAudioJobShowsSpeedAsRealtimeMultiple() {
        var job = AppModel.Job(label: "오디오 분리", fraction: nil, requestID: nil, cancellable: true)
        job.unit = "초"
        job.firstSample = (Date().addingTimeInterval(-10), 0)
        job.update(EngineProgress(stage: "audio", done: 43, total: 188))
        XCTAssertEqual(job.rateText, "실시간의 4.3배")
        job.unit = "프레임"
        XCTAssertEqual(job.rateText, "4.3 fps")
        XCTAssertEqual(formatClock(125.34), "2:05.3")
        XCTAssertEqual(formatClock(-1), "0:00.0")
    }

    func testFormatDuration() {
        XCTAssertEqual(formatDuration(42), "42초")
        XCTAssertEqual(formatDuration(125), "2분 5초")
        XCTAssertEqual(formatDuration(3725), "1시간 2분")
    }
}

@MainActor
final class OutputConfirmationTests: XCTestCase {
    private func json(_ s: String) throws -> JSONValue { try JSONDecoder().decode(JSONValue.self, from: Data(s.utf8)) }

    /// Each risk is asked about in turn and accepted as the exact list shown; a changed state
    /// (e.g. after the work range moved) is asked about again instead of riding on the old "yes".
    func testRisksAreAskedOneByOneAndAcceptedAsExactLists() throws {
        let model = AppModel()
        model.project = try ProjectInfo(json(#"""
            {"video":"/v.mp4","work":"/w","frames_dir":"/w/f","num_frames":100,"analysis_w":160,"analysis_h":90,
             "display_w":320,"display_h":180,"fps":30,"work_range":[0,99]}
            """#))
        model.objects = TrackedObject.list(try json(#"""
            [{"obj":1,"present_ranges":[[0,49]],"lost_ranges":[[50,59]],"unanalysed_ranges":[[60,99]],
              "lost_in_range":[[50,59]],"unanalysed_in_range":[[60,99]],
              "segments":[{"range":[0,19],"reason":"start","status":"anchor","active":true},
                          {"range":[20,49],"reason":"jump","status":"suspect","active":true}]}]
            """#))
        let out = URL(fileURLWithPath: "/tmp/never.mov")

        model.render(to: out)
        let c1 = try XCTUnwrap(model.renderConfirmation)
        XCTAssertEqual(c1.accepted, AppModel.Acceptance(suspects: [[1, 20, 49]]))
        model.renderConfirmation = nil

        model.render(to: out, accepted: c1.accepted)
        let c2 = try XCTUnwrap(model.renderConfirmation)
        XCTAssertEqual(c2.accepted, AppModel.Acceptance(suspects: [[1, 20, 49]], unanalysed: [[1, 60, 99]]))
        model.renderConfirmation = nil

        model.render(to: out, accepted: c2.accepted)
        let c3 = try XCTUnwrap(model.renderConfirmation)
        XCTAssertEqual(c3.accepted.lost, [[1, 50, 59]])
        XCTAssertTrue(c3.message.contains("10프레임"), c3.message)
        model.renderConfirmation = nil

        // the state changes before the last "yes" is used: the new lost stretch is asked about
        model.objects[0].lostInRange = [50...64]
        model.render(to: out, accepted: c3.accepted)
        XCTAssertEqual(model.renderConfirmation?.accepted.lost, [[1, 50, 64]])
        model.renderConfirmation = nil

        // audio stems: named after the clip, sent with the shown work range
        let p = AppModel.audioParams(dir: URL(fileURLWithPath: "/out"), video: URL(fileURLWithPath: "/a/GX01.MP4"),
                                     workRange: 10...20, overwrite: true)
        XCTAssertEqual(p["out_dir"], .string("/out"))
        XCTAssertEqual(p["base"], .string("GX01"))
        XCTAssertEqual(p["work_range"], [.number(10), .number(20)])
        XCTAssertEqual(p["overwrite"], .bool(true))
        XCTAssertNil(p["source"])
        // an audio-only file: separated whole, sent as `source` (no project, no work range)
        let a = AppModel.audioParams(dir: URL(fileURLWithPath: "/out"), video: URL(fileURLWithPath: "/m/narration.m4a"),
                                     workRange: nil, overwrite: false)
        XCTAssertEqual(a["source"], .string("/m/narration.m4a"))
        XCTAssertEqual(a["base"], .string("narration"))
        XCTAssertNil(a["work_range"])
        // replacing the sound: default gains (music off, speech +4, effects -6), work range or source
        var g = RemixGains()
        XCTAssertEqual(g.json, ["speech": .number(4), "effects": .number(-6), "music": .null])
        XCTAssertEqual(g.suffix, "_음악제거")
        let r = AppModel.remixParams(out: URL(fileURLWithPath: "/o/x.mov"), media: URL(fileURLWithPath: "/a/GX01.MP4"),
                                     workRange: 10...20, gains: g, overwrite: true)
        XCTAssertEqual(r["out"], .string("/o/x.mov"))
        XCTAssertEqual(r["work_range"], [.number(10), .number(20)])
        XCTAssertNil(r["source"])
        g.effects.on = false
        XCTAssertEqual(g.suffix, "_음성만")
        XCTAssertFalse(g.allMuted)
        var silent = g; silent.speech.on = false
        XCTAssertTrue(silent.allMuted)
        let ra = AppModel.remixParams(out: URL(fileURLWithPath: "/o/n.wav"), media: URL(fileURLWithPath: "/m/n.m4a"),
                                      workRange: nil, gains: g, overwrite: true)
        XCTAssertEqual(ra["source"], .string("/m/n.m4a"))
        XCTAssertEqual(ra["gains"], ["speech": .number(4), "effects": .null, "music": .null])
        XCTAssertNil(ra["work_range"])
        XCTAssertEqual(AppModel.analyzeParams(audioFile: nil, onlyCached: true), ["only_cached": .bool(true)])
        // where playback starts in the sound files: sound starting late waits, early skips
        XCTAssertEqual(soundStart(at: 10, offset: 0, sampleRate: 48000).first, 480_000)
        XCTAssertEqual(soundStart(at: 10, offset: -0.5, sampleRate: 48000).first, 504_000)
        let late = soundStart(at: 0.2, offset: 0.5, sampleRate: 48000)
        XCTAssertEqual(late.first, 0)
        XCTAssertEqual(late.lead, 0.3, accuracy: 1e-9)
        XCTAssertEqual(AppModel.analyzeParams(audioFile: URL(fileURLWithPath: "/m/n.m4a"), onlyCached: false),
                       ["only_cached": .bool(false), "source": .string("/m/n.m4a")])
        XCTAssertEqual(model.audioStemURLs(in: URL(fileURLWithPath: "/o")).map(\.lastPathComponent),
                       ["v_speech.wav", "v_effects.wav", "v_music.wav"])

        // a matte to .mp4 is refused before any question
        model.render(to: URL(fileURLWithPath: "/tmp/m.mp4"), kind: .matte)
        XCTAssertNil(model.renderConfirmation)
        XCTAssertNotNil(model.alertMessage)
    }
}
