import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    var model: AppModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Also works when launched as a bare executable (swift run), not only as a .app bundle.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Finder "Open With" / `open -a "Manty Creator Studio" clip.mov`. Before the engine is ready the URL is
    /// queued by the model and opened once it is.
    func application(_ application: NSApplication, open urls: [URL]) {
        guard let url = urls.first else { return }
        MainActor.assumeIsolated {
            if let model { model.requestOpen(url) } else { pendingOpen = url }
        }
    }

    var pendingOpen: URL?

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { model?.stopEngine() }
    }
}

@main
struct CreatorStudioApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var model = AppModel()

    var body: some Scene {
        // One window: opening files (Finder, `open -a`) goes to the app delegate instead of
        // creating another window that would share — and restart — the same engine.
        Window("Manty Creator Studio", id: "main") {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 1100, minHeight: 700)
                .onAppear {
                    delegate.model = model
                    model.startEngine()
                    if let url = delegate.pendingOpen { delegate.pendingOpen = nil; model.requestOpen(url) }
                }
        }
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("파일 열기…") { openPanel(model) }.keyboardShortcut("o")
            }
            CommandMenu("도구") {
                // ⌘0 = work order, then the tools in work order
                ForEach(Array(AppModel.Tool.allCases.enumerated()), id: \.element) { i, t in
                    Button(t.rawValue) { model.tool = t }
                        .keyboardShortcut(KeyEquivalent(Character("\(i)")), modifiers: .command)
                }
                Divider()
                Button("타임라인 가져오기…") { timelinePanel(model) }.keyboardShortcut("i", modifiers: [.command, .shift])
            }
        }
    }
}
