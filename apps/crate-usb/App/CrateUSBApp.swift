/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

import AVFoundation
import SwiftUI

/// The driver's devices and the server, as the screen shows them.
@MainActor
final class Model: ObservableObject {
    struct Device: Identifiable {
        let id: Int
        let text: String
        let inUse: Bool
    }

    static let port: UInt16 = 3240

    @Published var devices: [Device] = []
    @Published var log: [String] = []
    @Published var listening = false
    @Published var problem: String?
    @Published var stayAwake = false {
        didSet { awake.set(stayAwake) { [weak self] in self?.add("background: \($0)") } }
    }

    private var host: OpaquePointer?
    private let awake = Awake()

    func start() {
        guard host == nil else { return }
        // The host lives until the app ends, and so does this model.
        let context = Unmanaged.passRetained(self).toOpaque()
        var events = usb_host_events(
            context: context,
            changed: { context in
                let model = Unmanaged<Model>.fromOpaque(context!).takeUnretainedValue()
                Task { @MainActor in model.refresh() }
            },
            log: { context, line in
                let model = Unmanaged<Model>.fromOpaque(context!).takeUnretainedValue()
                let text = String(cString: line!)
                Task { @MainActor in model.add(text) }
            })
        var error = [CChar](repeating: 0, count: 256)
        host = usb_host_start(Self.port, &events, &error, error.count)
        if host == nil {
            problem = String(cString: error)
        }
        refresh()
    }

    func refresh() {
        guard let host else { return }
        listening = usb_host_listening(host)
        var text = [CChar](repeating: 0, count: 4096)
        var inUse = false
        var found: [Device] = []
        for n in 0..<usb_host_count(host) where usb_host_describe(host, n, &text, text.count, &inUse) {
            found.append(Device(id: n, text: String(cString: text), inUse: inUse))
        }
        devices = found
    }

    func add(_ line: String) {
        log.append(Date.now.formatted(date: .omitted, time: .standard) + "  " + line)
        if log.count > 200 { log.removeFirst(log.count - 200) }
    }
}

/// Keeps the app running behind others: iPadOS suspends one that isn't seen
/// unless it plays something, and a suspended server answers nobody.
@MainActor
final class Awake {
    private var engine: AVAudioEngine?

    func set(_ on: Bool, log: (String) -> Void) {
        if !on {
            engine?.stop()
            engine = nil
            try? AVAudioSession.sharedInstance().setActive(false)
            log("off")
            return
        }
        do {
            try AVAudioSession.sharedInstance().setCategory(.playback, options: .mixWithOthers)
            try AVAudioSession.sharedInstance().setActive(true)
            let engine = AVAudioEngine()
            let silence = AVAudioSourceNode { _, _, _, buffers -> OSStatus in
                for buffer in UnsafeMutableAudioBufferListPointer(buffers) {
                    if let data = buffer.mData { memset(data, 0, Int(buffer.mDataByteSize)) }
                }
                return noErr
            }
            engine.attach(silence)
            engine.connect(silence, to: engine.mainMixerNode, format: nil)
            try engine.start()
            self.engine = engine
            log("on")
        } catch {
            log(error.localizedDescription)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject private var model: Model
    @Environment(\.openURL) private var openURL

    var body: some View {
        NavigationStack {
            List {
                Section {
                    if model.devices.isEmpty {
                        Text("No device. Plug one in, and allow the driver once: Settings > General > Drivers, or Settings > crate USB > Drivers.")
                            .foregroundStyle(.secondary)
                        Button("Open Settings") {
                            if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                        }
                    }
                    ForEach(model.devices) { device in
                        VStack(alignment: .leading, spacing: 6) {
                            Label(device.inUse ? "Linux is using it" : "Waiting for Linux",
                                  systemImage: device.inUse ? "checkmark.circle.fill" : "cable.connector")
                                .foregroundStyle(device.inUse ? .green : .primary)
                            Text(device.text).font(.caption.monospaced()).textSelection(.enabled)
                        }
                    }
                } header: {
                    Text("USB devices")
                }
                Section {
                    LabeledContent("Server", value: model.problem ?? (model.listening ? "127.0.0.1:\(String(Model.port))" : "not listening"))
                    Toggle("Keep serving in the background", isOn: $model.stayAwake)
                } footer: {
                    Text("Ubuntu in crate finds the devices by itself once crate-usb.sh is installed there. This app has to be on the screen beside crate, or keep serving in the background.")
                }
                Section("Log") {
                    ForEach(Array(model.log.enumerated().reversed()), id: \.offset) { Text($0.element).font(.caption.monospaced()) }
                }
            }
            .navigationTitle("crate USB")
            .toolbar {
                ShareLink(item: (model.devices.map(\.text) + model.log).joined(separator: "\n"))
            }
        }
        .task { model.start() }
    }
}

@main
struct CrateUSBApp: App {
    @StateObject private var model = Model()

    var body: some Scene {
        WindowGroup { ContentView().environmentObject(model) }
    }
}
