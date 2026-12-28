import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    var model: AppModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Also works when launched as a bare executable (swift run), not only as a .app bundle.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Finder "Open With" / `open -a MantyBlur clip.mov`. Before the engine is ready the URL is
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
struct MantyBlurApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup("MantyBlur") {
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
                Button("영상 열기…") { openPanel(model) }.keyboardShortcut("o")
            }
        }
    }
}
