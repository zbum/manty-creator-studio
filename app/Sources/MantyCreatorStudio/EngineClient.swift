import Foundation

struct EngineError: LocalizedError {
    let message: String
    /// Stable reason for errors the app reacts to ("unanalysed", "suspect"); nil otherwise.
    var code: String? = nil
    var errorDescription: String? { message }
}

struct EngineCancelled: Error {}

struct EngineProgress: Sendable {
    let stage: String
    let done: Int
    let total: Int
    var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }
}

/// Splits a byte stream into lines (`\n`; also `\r` for tqdm-style log output).
final class LineSplitter: @unchecked Sendable {
    private var buffer = Data()
    private let splitOnCR: Bool

    init(splitOnCR: Bool) { self.splitOnCR = splitOnCR }

    func feed(_ data: Data) -> [String] {
        buffer.append(data)
        var lines: [String] = []
        while let i = buffer.firstIndex(where: { $0 == 0x0A || (splitOnCR && $0 == 0x0D) }) {
            let line = buffer[buffer.startIndex..<i]
            buffer.removeSubrange(buffer.startIndex...i)
            if let s = String(data: line, encoding: .utf8), !s.isEmpty { lines.append(s) }
        }
        return lines
    }
}

/// Owns the Python engine child process and speaks its JSON-lines protocol
/// (engine/src/mantyblur_engine/server/main.py). All state lives on the main actor; pipe reads
/// happen on background queues and are delivered to the main queue in order.
@MainActor
final class EngineClient {
    private struct Pending {
        let continuation: CheckedContinuation<JSONValue, Error>
        let progress: ((EngineProgress) -> Void)?
    }

    private var process: Process?
    private var stdin: FileHandle?
    private var nextID = 0
    private var pending: [Int: Pending] = [:]
    private var readyContinuation: CheckedContinuation<JSONValue, Error>?

    var onLog: ((String) -> Void)?
    /// Exit status, and whether it is a signal number (crash) rather than an exit code.
    var onExit: ((Int32, Bool) -> Void)?

    var isRunning: Bool { process?.isRunning ?? false }

    /// Python inside an engine directory: the checkout's uv `.venv`, or the standalone Python
    /// that `make package` embeds in `Manty Creator Studio.app/Contents/Resources/engine/`.
    nonisolated static func python(in engineDir: URL) -> URL? {
        [".venv/bin/python", "python/bin/python3"].map { engineDir.appendingPathComponent($0) }
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    /// An engine embedded in the app bundle (as opposed to a source checkout's).
    nonisolated static func isEmbedded(_ engineDir: URL) -> Bool {
        FileManager.default.isExecutableFile(atPath: engineDir.appendingPathComponent("python/bin/python3").path)
    }

    /// Locate the engine: Info.plist `MBEngineDir`, the `MANTYBLUR_ENGINE_DIR` environment
    /// variable, the one embedded in the bundle, then `engine/` in the directories above the
    /// executable and, in debug builds, above this source file (Xcode runs from DerivedData).
    static func findEngineDir(searchingUpFrom extra: [URL] = []) -> URL? {
        var candidates: [URL] = []
        if let s = Bundle.main.object(forInfoDictionaryKey: "MBEngineDir") as? String { candidates.append(URL(fileURLWithPath: s)) }
        if let s = ProcessInfo.processInfo.environment["MANTYBLUR_ENGINE_DIR"] { candidates.append(URL(fileURLWithPath: s)) }
        if let r = Bundle.main.resourceURL { candidates.append(r.appendingPathComponent("engine")) }
        var starts = [Bundle.main.executableURL].compactMap { $0 } + extra
        #if DEBUG
        starts.append(URL(fileURLWithPath: #filePath))  // .../app/Sources/MantyCreatorStudio/EngineClient.swift
        #endif
        for start in starts {
            var dir: URL? = start.deletingLastPathComponent()
            while let d = dir, d.path != "/" {
                candidates.append(d.appendingPathComponent("engine"))
                dir = d.deletingLastPathComponent()
            }
        }
        return candidates.first { python(in: $0) != nil }
    }

    /// The engine's environment, derived from the app's. Xcode's debug run adds Metal API
    /// validation (`MTL_DEBUG_LAYER`, …) and injected dylibs; inherited by the engine, the
    /// validator aborts PyTorch's MPS attention kernels (SIGABRT, exit code 6), so drop them.
    nonisolated static func engineEnvironment(_ base: [String: String]) -> [String: String] {
        var env = base.filter { key, _ in
            !(key.hasPrefix("MTL_") || key.hasPrefix("METAL_") || key == "DYLD_INSERT_LIBRARIES")
        }
        // GUI apps get a minimal PATH; ffmpeg/ffprobe come from Homebrew, swiftc from /usr/bin.
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        env["PYTHONUNBUFFERED"] = "1"
        env["TQDM_DISABLE"] = "1"  // progress comes through the protocol, not tqdm bars
        return env
    }

    /// Start the engine and wait for its `ready` event.
    func start(engineDir: URL) async throws -> JSONValue {
        // Writing to the pipe of an engine that just died must fail with EPIPE (handled below),
        // not kill the app with SIGPIPE.
        signal(SIGPIPE, SIG_IGN)
        let p = Process()
        guard let python = Self.python(in: engineDir) else {
            throw EngineError(message: "엔진 Python을 찾을 수 없습니다: \(engineDir.path)")
        }
        p.executableURL = python
        p.arguments = ["-m", "mantyblur_engine.server"]
        if let projects = ProcessInfo.processInfo.environment["MANTYBLUR_PROJECTS_DIR"] {
            p.arguments! += ["--projects", projects]  // tests: keep their projects apart from the user's
        }
        p.currentDirectoryURL = engineDir
        var env = Self.engineEnvironment(ProcessInfo.processInfo.environment)
        if Self.isEmbedded(engineDir) {
            // The bundle is sealed by its signature and holds precompiled bytecode: write nothing
            // into it, and ignore the user's own site-packages.
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONNOUSERSITE"] = "1"
            for k in ["PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"] { env[k] = nil }  // only the bundle's packages
            let detector = engineDir.appendingPathComponent("bin/detect_faces")
            if FileManager.default.isExecutableFile(atPath: detector.path) { env["MANTYBLUR_FACE_DETECTOR"] = detector.path }
        }
        p.environment = env

        let inPipe = Pipe(), outPipe = Pipe(), errPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = errPipe

        let outLines = LineSplitter(splitOnCR: false)
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty {
                h.readabilityHandler = nil
                DispatchQueue.main.async { MainActor.assumeIsolated { self?.stdoutClosed() } }
                return
            }
            let msgs = outLines.feed(data).compactMap { try? JSONDecoder().decode(JSONValue.self, from: Data($0.utf8)) }
            DispatchQueue.main.async { MainActor.assumeIsolated { msgs.forEach { self?.handle($0) } } }
        }
        let errLines = LineSplitter(splitOnCR: true)
        errPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            let lines = errLines.feed(data)
            DispatchQueue.main.async { MainActor.assumeIsolated { lines.forEach { self?.onLog?($0) } } }
        }
        p.terminationHandler = { [weak self] proc in
            let code = proc.terminationStatus, signaled = proc.terminationReason == .uncaughtSignal
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.processExited(code, signaled: signaled) } }
        }

        try p.run()
        process = p
        stdin = inPipe.fileHandleForWriting
        return try await withCheckedThrowingContinuation { readyContinuation = $0 }
    }

    /// Close stdin: the engine cancels running work (partial renders are deleted) and exits.
    func stop() {
        try? stdin?.close()
        stdin = nil
    }

    /// Send a request; returns the `result` event. `started` receives the request id (for cancel).
    func call(_ cmd: String, _ params: [String: JSONValue] = [:],
              started: ((Int) -> Void)? = nil,
              progress: ((EngineProgress) -> Void)? = nil) async throws -> JSONValue {
        guard let stdin else { throw EngineError(message: "엔진이 실행 중이 아닙니다") }
        nextID += 1
        let id = nextID
        let req: JSONValue = ["id": .num(id), "cmd": .string(cmd), "params": .object(params)]
        var line = try JSONEncoder().encode(req)
        line.append(0x0A)
        started?(id)
        return try await withCheckedThrowingContinuation { cont in
            pending[id] = Pending(continuation: cont, progress: progress)
            do { try stdin.write(contentsOf: line) } catch {
                pending.removeValue(forKey: id)
                cont.resume(throwing: EngineError(message: "엔진에 요청을 보낼 수 없습니다: \(error.localizedDescription)"))
            }
        }
    }

    func cancel(_ id: Int) {
        Task { _ = try? await call("cancel", ["target": .num(id)]) }
    }

    private func handle(_ msg: JSONValue) {
        let event = msg["event"]?.string
        if event == "ready" {
            readyContinuation?.resume(returning: msg)
            readyContinuation = nil
            return
        }
        guard let id = msg["id"]?.int, let p = pending[id] else {
            if event == "error" { onLog?("engine: \(msg["message"]?.string ?? "error")") }
            return
        }
        switch event {
        case "progress":
            p.progress?(EngineProgress(stage: msg["stage"]?.string ?? "", done: msg["done"]?.int ?? 0,
                                       total: msg["total"]?.int ?? 0))
        case "result":
            pending.removeValue(forKey: id)
            p.continuation.resume(returning: msg)
        case "cancelled":
            pending.removeValue(forKey: id)
            p.continuation.resume(throwing: EngineCancelled())
        default:
            pending.removeValue(forKey: id)
            p.continuation.resume(throwing: EngineError(message: msg["message"]?.string ?? "알 수 없는 엔진 오류",
                                                               code: msg["code"]?.string))
        }
    }

    private var exitCode: Int32?
    private var exitSignaled = false
    private var stdoutEOF = false

    /// The exit is handled only after both the process ended *and* every stdout line was
    /// delivered, so a result sent just before exiting is never reported as a crash.
    private func stdoutClosed() {
        stdoutEOF = true
        if let code = exitCode { finish(code) }
    }

    private func processExited(_ code: Int32, signaled: Bool) {
        exitCode = code
        exitSignaled = signaled
        stdin = nil  // no more writes to a dead pipe
        if stdoutEOF { finish(code) }
    }

    private func finish(_ code: Int32) {
        let what = exitSignaled ? "signal \(code)" : "code \(code)"
        let err = EngineError(message: "엔진 프로세스가 종료되었습니다 (\(what)). 로그를 확인하세요.")
        readyContinuation?.resume(throwing: err)
        readyContinuation = nil
        for (_, p) in pending { p.continuation.resume(throwing: err) }
        pending.removeAll()
        process = nil
        stdin = nil
        onExit?(code, exitSignaled)
    }
}
