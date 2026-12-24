import SwiftUI
import AppKit
import Metal
import UniformTypeIdentifiers

struct ModelOption: Identifiable, Hashable {
    let id: String
    let label: String
    let kind: String // "rrdb", "lite", "stock"
}

let kModels: [ModelOption] = [
    ModelOption(id: "high-fidelity-4x",     label: "High Fidelity",     kind: "rrdb"),
    ModelOption(id: "upscayl-standard-4x",  label: "Upscayl Standard",  kind: "rrdb"),
    ModelOption(id: "ultrasharp-4x",        label: "UltraSharp",        kind: "rrdb"),
    ModelOption(id: "remacri-4x",           label: "Remacri",           kind: "rrdb"),
    ModelOption(id: "ultramix-balanced-4x", label: "Ultramix Balanced", kind: "rrdb"),
    ModelOption(id: "upscayl-lite-4x",      label: "Upscayl Lite",      kind: "lite"),
    ModelOption(id: "digital-art-4x",       label: "Digital Art",       kind: "stock"),
]

let kDefaultModelsDir = "/Applications/Upscayl.app/Contents/Resources/models"
let kStockBin         = "/Applications/Upscayl.app/Contents/Resources/bin/upscayl-bin"

private func convertAndResizeImage(at url: URL, toWidth w: Int?, height h: Int?, format: String, destURL: URL) -> Bool {
    guard let img = NSImage(contentsOf: url),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return false }
    let targetW = w ?? cg.width
    let targetH = h ?? cg.height
    let hasAlpha = (cg.alphaInfo == .first || cg.alphaInfo == .last || cg.alphaInfo == .premultipliedFirst || cg.alphaInfo == .premultipliedLast) && format == "png"
    let cs = (cg.colorSpace?.model == .rgb ? cg.colorSpace : nil) ?? CGColorSpace(name: CGColorSpace.sRGB)!
    let bi: UInt32 = (hasAlpha ? CGImageAlphaInfo.premultipliedLast.rawValue : CGImageAlphaInfo.noneSkipLast.rawValue) | CGBitmapInfo.byteOrder32Big.rawValue
    guard let ctx = CGContext(data: nil, width: targetW, height: targetH, bitsPerComponent: 8, bytesPerRow: targetW * 4, space: cs, bitmapInfo: bi) else { return false }
    ctx.interpolationQuality = .high
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: targetW, height: targetH))
    guard let outCG = ctx.makeImage() else { return false }
    let rep = NSBitmapImageRep(cgImage: outCG)
    let fileType: NSBitmapImageRep.FileType = (format == "jpg") ? .jpeg : .png
    let props: [NSBitmapImageRep.PropertyKey: Any] = (format == "jpg") ? [.compressionFactor: 0.92] : [:]
    guard let data = rep.representation(using: fileType, properties: props) else { return false }
    do {
        if destURL != url { try? FileManager.default.removeItem(at: url) }
        try data.write(to: destURL)
        return true
    } catch { return false }
}

final class UpscalerModel: ObservableObject {
    @Published var inputURL: URL?
    @Published var outputURL: URL?
    @Published var beforeImage: NSImage?
    @Published var afterImage: NSImage?
    @Published var inputSize: (Int, Int)?
    @Published var selectedModel: ModelOption = kModels[0]
    @Published var scaleFactor: Double = 4.0
    @Published var acceleratorOn: Bool
    @Published var doubleUpscayl: Bool = false
    let isM5Supported: Bool
    @Published var outputFormat: String = "png"
    @Published var customOutputDir: URL?
    @Published var modelsDir: String = kDefaultModelsDir
    @Published var isRunning: Bool = false

    private static func detectAppleM5() -> Bool {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let metal4 = MTLGPUFamily(rawValue: 5002) else {
            return false
        }
        return dev.supportsFamily(.apple10) && dev.supportsFamily(metal4)
    }

    init() {
        let supported = UpscalerModel.detectAppleM5()
        self.isM5Supported = supported
        self.acceleratorOn = supported
    }
    @Published var isDropTargeted: Bool = false
    @Published var splitPos: CGFloat = 0.5
    @Published var statusText: String = "Select an image to begin."
    @Published var lastTiming: String?
    @Published var elapsedSeconds: Double = 0.0
    @Published var progress: Double = 0.0
    private var runTimer: Timer?
    private var runStart: CFAbsoluteTime = 0

    func pickImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            setInput(url)
        }
    }

    func setInput(_ url: URL) {
        inputURL = url
        outputURL = nil
        afterImage = nil
        lastTiming = nil
        let img = NSImage(contentsOf: url)
        beforeImage = img
        if let cg = img?.cgImage(forProposedRect: nil, context: nil, hints: nil) {
            inputSize = (cg.width, cg.height)
            statusText = "\(url.lastPathComponent) (\(cg.width)×\(cg.height))"
        } else {
            inputSize = nil
            statusText = "Ready: \(url.lastPathComponent)"
        }
    }

    func pickOutputFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            customOutputDir = url
        }
    }

    func pickModelsFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            modelsDir = url.path
        }
    }

    private static func parseProgressPercent(_ chunk: String) -> Double? {
        // Matches either "PROGRESS 42" (metalupscaler_rrdb) or "42.50%" (upscayl-bin)
        let patterns = [#"PROGRESS\s+(\d+(?:\.\d+)?)"#, #"(\d+(?:\.\d+)?)%"#]
        var best: Double?
        for pat in patterns {
            if let rx = try? NSRegularExpression(pattern: pat) {
                let ns = chunk as NSString
                for m in rx.matches(in: chunk, range: NSRange(location: 0, length: ns.length)) {
                    if let val = Double(ns.substring(with: m.range(at: 1))) {
                        best = max(0, min(100, val)) / 100.0
                    }
                }
            }
        }
        return best
    }

    private func runEnginePass(
        input: URL, output: URL, model: ModelOption, useAccel: Bool,
        stockScale: Int, modelsDir: String, rrdbBin: String, liteBin: String,
        progressRange: ClosedRange<Double>
    ) -> (Bool, Int32, String) {
        guard FileManager.default.fileExists(atPath: useAccel ? (model.kind == "lite" ? liteBin : rrdbBin) : kStockBin) else {
            return (false, 127, useAccel ? "Metal 4 engine missing" : "Fallback upscayl-bin missing (/Applications/Upscayl.app)")
        }
        let proc = Process()
        if useAccel {
            proc.executableURL = URL(fileURLWithPath: model.kind == "lite" ? liteBin : rrdbBin)
            let binFile = "\(modelsDir)/\(model.id).bin"
            proc.arguments = model.kind == "lite"
                ? [binFile, input.path, output.path, "--runs", "1"]
                : [binFile, input.path, output.path, "--runs", "1"]
        } else {
            proc.executableURL = URL(fileURLWithPath: kStockBin)
            proc.arguments = ["-i", input.path, "-o", output.path, "-m", modelsDir, "-n", model.id, "-s", "\(stockScale)", "-f", "png"]
        }
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        let lock = NSLock()
        var logBuffer = ""
        let lo = progressRange.lowerBound
        let span = progressRange.upperBound - lo

        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
            lock.lock()
            logBuffer += text
            lock.unlock()
            if let p = UpscalerModel.parseProgressPercent(text) {
                let mapped = lo + p * span
                DispatchQueue.main.async {
                    if mapped > self.progress { self.progress = mapped }
                }
            }
        }
        do {
            try proc.run()
            proc.waitUntilExit()
        } catch {
            pipe.fileHandleForReading.readabilityHandler = nil
            return (false, -1, error.localizedDescription)
        }
        pipe.fileHandleForReading.readabilityHandler = nil
        let tailData = pipe.fileHandleForReading.availableData
        if !tailData.isEmpty, let tail = String(data: tailData, encoding: .utf8) {
            lock.lock()
            logBuffer += tail
            lock.unlock()
        }
        let ok = (proc.terminationStatus == 0) && FileManager.default.fileExists(atPath: output.path)
        return (ok, proc.terminationStatus, logBuffer)
    }

    func runUpscale() {
        guard let inp = inputURL, !isRunning else { return }
        let sInt = max(1, min(16, Int(scaleFactor.rounded())))
        let useAccel = isM5Supported && acceleratorOn && selectedModel.kind != "stock"
        let useDouble = doubleUpscayl
        let fmt = outputFormat
        let baseName = inp.deletingPathExtension().lastPathComponent
        let tagSuffix = useAccel ? "m5" : "stock"
        let dblSuffix = useDouble ? "_dbl" : ""
        let outDir = customOutputDir ?? inp.deletingLastPathComponent()
        let rawOutURL = outDir.appendingPathComponent("\(baseName)_\(selectedModel.id)_\(tagSuffix)_\(sInt)x\(dblSuffix).png")
        let finalOutURL = outDir.appendingPathComponent("\(baseName)_\(selectedModel.id)_\(tagSuffix)_\(sInt)x\(dblSuffix).\(fmt)")
        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("metalupscaler_pass1_\(UUID().uuidString).png")
        let mDir = modelsDir

        isRunning = true
        lastTiming = nil
        progress = 0.0
        elapsedSeconds = 0.0
        runStart = CFAbsoluteTimeGetCurrent()
        runTimer?.invalidate()
        runTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            guard let self = self, self.isRunning else { return }
            self.elapsedSeconds = CFAbsoluteTimeGetCurrent() - self.runStart
        }

        let engineLabel = useAccel ? "Metal 4 Accelerator" : "stock MoltenVK"
        statusText = useDouble ? "Pass 1/2 with \(engineLabel)..." : "Upscaling \(sInt)x with \(engineLabel)..."

        let resDir = Bundle.main.resourceURL?.path
            ?? URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().path
        let rrdbBin = "\(resDir)/metalupscaler_rrdb"
        let liteBin = "\(resDir)/metalupscaler_lite"
        let model = selectedModel
        let origSize = inputSize

        DispatchQueue.global(qos: .userInitiated).async {
            let t0 = CFAbsoluteTimeGetCurrent()
            let stockPassScale = (useDouble || sInt > 4) ? 4 : sInt
            var ok = false
            var code: Int32 = 0
            var logText = ""

            if useDouble {
                (ok, code, logText) = self.runEnginePass(
                    input: inp, output: tmpURL, model: model, useAccel: useAccel,
                    stockScale: 4, modelsDir: mDir, rrdbBin: rrdbBin, liteBin: liteBin,
                    progressRange: 0.0...0.5
                )
                if ok {
                    DispatchQueue.main.async {
                        self.progress = max(self.progress, 0.5)
                        self.statusText = "Pass 2/2 with \(engineLabel)..."
                    }
                    (ok, code, logText) = self.runEnginePass(
                        input: tmpURL, output: rawOutURL, model: model, useAccel: useAccel,
                        stockScale: 4, modelsDir: mDir, rrdbBin: rrdbBin, liteBin: liteBin,
                        progressRange: 0.5...1.0
                    )
                }
                try? FileManager.default.removeItem(at: tmpURL)
            } else {
                (ok, code, logText) = self.runEnginePass(
                    input: inp, output: rawOutURL, model: model, useAccel: useAccel,
                    stockScale: stockPassScale, modelsDir: mDir, rrdbBin: rrdbBin, liteBin: liteBin,
                    progressRange: 0.0...1.0
                )
            }

            var nativeScale = useDouble ? 16 : (useAccel ? 4 : stockPassScale)
            var usedFallback = false
            if !ok && useAccel {
                usedFallback = true
                nativeScale = useDouble ? 16 : stockPassScale
                DispatchQueue.main.async {
                    self.progress = 0.0
                    self.statusText = "Metal 4 failed — falling back to stock MoltenVK..."
                }
                if useDouble {
                    (ok, code, logText) = self.runEnginePass(
                        input: inp, output: tmpURL, model: model, useAccel: false,
                        stockScale: 4, modelsDir: mDir, rrdbBin: rrdbBin, liteBin: liteBin,
                        progressRange: 0.0...0.5
                    )
                    if ok {
                        (ok, code, logText) = self.runEnginePass(
                            input: tmpURL, output: rawOutURL, model: model, useAccel: false,
                            stockScale: 4, modelsDir: mDir, rrdbBin: rrdbBin, liteBin: liteBin,
                            progressRange: 0.5...1.0
                        )
                    }
                    try? FileManager.default.removeItem(at: tmpURL)
                } else {
                    (ok, code, logText) = self.runEnginePass(
                        input: inp, output: rawOutURL, model: model, useAccel: false,
                        stockScale: stockPassScale, modelsDir: mDir, rrdbBin: rrdbBin, liteBin: liteBin,
                        progressRange: 0.0...1.0
                    )
                }
            }
            if ok && (sInt != nativeScale || fmt != "png") {
                if sInt != nativeScale, let (ow, oh) = origSize {
                    ok = convertAndResizeImage(at: rawOutURL, toWidth: ow * sInt, height: oh * sInt, format: fmt, destURL: finalOutURL)
                } else {
                    ok = convertAndResizeImage(at: rawOutURL, toWidth: nil, height: nil, format: fmt, destURL: finalOutURL)
                }
            }
            let elapsed = CFAbsoluteTimeGetCurrent() - t0

            DispatchQueue.main.async {
                self.runTimer?.invalidate()
                self.runTimer = nil
                self.elapsedSeconds = elapsed
                self.progress = ok ? 1.0 : 0.0
                self.isRunning = false
                if ok {
                    self.outputURL = finalOutURL
                    self.afterImage = NSImage(contentsOf: finalOutURL)
                    self.splitPos = 0.5
                    let tag = (useAccel && !usedFallback) ? "Metal 4" : (usedFallback ? "MoltenVK (fallback)" : "MoltenVK")
                    let passTag = useDouble ? " (2×)" : ""
                    self.lastTiming = String(format: "%.2f s • %dx%@ • %@", elapsed, sInt, passTag, tag)
                    self.statusText = "Saved \(finalOutURL.lastPathComponent)"
                } else {
                    let tail = logText.split(separator: "\n").suffix(2).joined(separator: " | ")
                    self.statusText = "Failed (code \(code)): \(tail)"
                }
            }
        }
    }

    func revealOutput() {
        if let url = outputURL {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        }
    }
}

struct CompareSliderView: View {
    let before: NSImage
    let after: NSImage
    @Binding var splitPos: CGFloat

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let x = max(0, min(w, splitPos * w))
            ZStack(alignment: .leading) {
                Image(nsImage: before)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                Image(nsImage: after)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                    .mask(HStack(spacing: 0) {
                        Spacer().frame(width: x)
                        Rectangle().frame(width: max(0, w - x))
                    })
                Rectangle()
                    .fill(Color.white.opacity(0.9))
                    .frame(width: 2, height: h)
                    .offset(x: x - 1)
                Circle()
                    .fill(Color.white)
                    .frame(width: 28, height: 28)
                    .shadow(radius: 3)
                    .overlay(Image(systemName: "arrow.left.and.right").font(.system(size: 11, weight: .bold)).foregroundColor(.black))
                    .offset(x: x - 14)
            }
            .overlay(alignment: .topLeading) {
                Text("BEFORE").font(.caption2.bold()).padding(.horizontal, 6).padding(.vertical, 3).background(Color.black.opacity(0.6)).foregroundColor(.white).cornerRadius(4).padding(10)
            }
            .overlay(alignment: .topTrailing) {
                Text("AFTER").font(.caption2.bold()).padding(.horizontal, 6).padding(.vertical, 3).background(Color.black.opacity(0.6)).foregroundColor(.white).cornerRadius(4).padding(10)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        splitPos = max(0.02, min(0.98, value.location.x / max(1, w)))
                    }
            )
        }
    }
}

struct ContentView: View {
    @StateObject private var vm = UpscalerModel()

    var body: some View {
        HStack(spacing: 0) {
            // Left Upscayl-style dark sidebar
            VStack(alignment: .leading, spacing: 18) {
                HStack(spacing: 8) {
                    Image(systemName: "sparkles")
                        .font(.title3.bold())
                        .foregroundColor(.white)
                        .frame(width: 30, height: 30)
                        .background(Color.indigo)
                        .cornerRadius(8)
                    VStack(alignment: .leading, spacing: 0) {
                        Text("METALUPSCALER").font(.headline.bold()).foregroundColor(.white)
                        Text("Metal 4 Engine (M5)").font(.caption2).foregroundColor(.white.opacity(0.6))
                    }
                }

                Divider().background(Color.white.opacity(0.15))

                // Step 1
                VStack(alignment: .leading, spacing: 6) {
                    Text("STEP 1").font(.caption2.bold()).foregroundColor(.white.opacity(0.55))
                    Button(action: { vm.pickImage() }) {
                        Label("Select Image", systemImage: "photo")
                            .frame(maxWidth: .infinity)
                    }
                    .controlSize(.large)
                    .buttonStyle(.bordered)
                }

                // Step 2
                VStack(alignment: .leading, spacing: 6) {
                    Text("STEP 2 — MODEL").font(.caption2.bold()).foregroundColor(.white.opacity(0.55))
                    Picker("Model", selection: $vm.selectedModel) {
                        ForEach(kModels) { m in
                            Text(m.label).tag(m)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: .infinity)

                    Toggle(isOn: $vm.acceleratorOn) {
                        HStack(spacing: 5) {
                            Image(systemName: "bolt.fill")
                                .foregroundColor(vm.acceleratorOn ? .green : .secondary)
                            Text("Accelerator")
                                .font(.subheadline.weight(.medium))
                                .foregroundColor(.white)
                        }
                    }
                    .toggleStyle(.switch)
                    .padding(.top, 4)
                    .disabled(!vm.isM5Supported)
                    .help("Native Apple M5 Metal 4 kernels (locked off on non-M5 Macs)")

                    if !vm.isM5Supported {
                        Text("M5 GPU required — use Upscayl directly on older Macs.")
                            .font(.caption2)
                            .foregroundColor(.orange)
                    }

                    Toggle(isOn: $vm.doubleUpscayl) {
                        HStack(spacing: 5) {
                            Image(systemName: "square.stack.fill")
                                .foregroundColor(vm.doubleUpscayl ? .indigo : .secondary)
                            Text("Double Upscayl")
                                .font(.subheadline.weight(.medium))
                                .foregroundColor(.white)
                        }
                    }
                    .toggleStyle(.switch)
                    .help("Runs the 4x model twice (native 16x pass)")
                }

                // Step 3: Scale slider (1x - 16x)
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("STEP 3 — SCALE").font(.caption2.bold()).foregroundColor(.white.opacity(0.55))
                        Spacer()
                        Text("\(Int(vm.scaleFactor.rounded()))×")
                            .font(.subheadline.bold().monospacedDigit())
                            .foregroundColor(.indigo)
                            .padding(.horizontal, 7).padding(.vertical, 2)
                            .background(Color.white.opacity(0.9))
                            .cornerRadius(5)
                    }
                    Slider(value: $vm.scaleFactor, in: 1...16, step: 1)
                        .tint(.indigo)
                    if let (ow, oh) = vm.inputSize {
                        let s = Int(vm.scaleFactor.rounded())
                        Text("\(ow)×\(oh) → \(ow*s)×\(oh*s)")
                            .font(.caption2.monospacedDigit())
                            .foregroundColor(.white.opacity(0.6))
                        if vm.doubleUpscayl && s < 16 {
                            Text("Runs 4× twice (16×), then resizes to \(s)×")
                                .font(.caption2)
                                .foregroundColor(.orange)
                        }
                        if ow * s > 12000 || oh * s > 12000 {
                            Text("Very large output — may take longer")
                                .font(.caption2)
                                .foregroundColor(.orange)
                        }
                    }

                    HStack(spacing: 8) {
                        Picker("Format", selection: $vm.outputFormat) {
                            Text("PNG").tag("png")
                            Text("JPG").tag("jpg")
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()

                        Button(action: { vm.pickOutputFolder() }) {
                            Image(systemName: "folder.badge.plus")
                        }
                        .help("Choose output folder (default: same as input)")

                        Button(action: { vm.pickModelsFolder() }) {
                            Image(systemName: "shippingbox")
                        }
                        .help("Choose models folder")
                    }
                    .padding(.top, 2)
                }

                Spacer()

                // Step 4
                VStack(alignment: .leading, spacing: 8) {
                    Text("STEP 4").font(.caption2.bold()).foregroundColor(.white.opacity(0.55))
                    Button(action: { vm.runUpscale() }) {
                        Text(vm.isRunning ? "Upscaling..." : "Upscale")
                            .font(.headline)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.indigo)
                    .disabled(vm.inputURL == nil || vm.isRunning)

                    if vm.outputURL != nil {
                        Button(action: { vm.revealOutput() }) {
                            Label("Reveal in Finder", systemImage: "folder")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                    }
                }

                if vm.isRunning {
                    VStack(spacing: 4) {
                        ProgressView(value: vm.progress)
                            .tint(.indigo)
                        HStack {
                            Text(String(format: "%.0f%%", vm.progress * 100))
                                .font(.caption2.monospacedDigit().bold())
                                .foregroundColor(.white)
                            Spacer()
                            Text(String(format: "%.1f s", vm.elapsedSeconds))
                                .font(.caption2.monospacedDigit().bold())
                                .foregroundColor(.white.opacity(0.85))
                        }
                    }
                } else if let timing = vm.lastTiming {
                    Text(timing)
                        .font(.caption2.monospacedDigit().bold())
                        .foregroundColor(.white)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 5)
                        .background(vm.acceleratorOn ? Color.green.opacity(0.35) : Color.orange.opacity(0.35))
                        .cornerRadius(6)
                }

                Text(vm.statusText)
                    .font(.caption2)
                    .foregroundColor(.white.opacity(0.65))
                    .lineLimit(2)

                Text("Designed for M5 • Non-M5: use Upscayl")
                    .font(.caption2)
                    .foregroundColor(.white.opacity(0.38))
            }
            .padding(18)
            .frame(width: 265)
            .background(Color(red: 0.08, green: 0.09, blue: 0.12))

            // Right preview / compare area
            ZStack {
                Color(red: 0.05, green: 0.05, blue: 0.07)
                if let before = vm.beforeImage, let after = vm.afterImage {
                    CompareSliderView(before: before, after: after, splitPos: $vm.splitPos)
                        .padding(16)
                } else if let before = vm.beforeImage {
                    Image(nsImage: before)
                        .resizable()
                        .scaledToFit()
                        .padding(16)
                } else {
                    VStack(spacing: 12) {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.system(size: 48))
                            .foregroundColor(.white.opacity(0.25))
                        Text("Drag & drop an image here")
                            .font(.title3.weight(.semibold))
                            .foregroundColor(.white.opacity(0.75))
                        Text("PNG • JPG • WebP")
                            .font(.caption)
                            .foregroundColor(.white.opacity(0.4))
                    }
                }
            }
            .overlay(
                RoundedRectangle(cornerRadius: 0)
                    .strokeBorder(vm.isDropTargeted ? Color.indigo : Color.clear, lineWidth: 4)
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .onDrop(of: [.fileURL], isTargeted: $vm.isDropTargeted) { providers in
                guard let provider = providers.first else { return false }
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    if let url = url {
                        DispatchQueue.main.async { vm.setInput(url) }
                    }
                }
                return true
            }
        }
        .frame(minWidth: 920, minHeight: 620)
        .preferredColorScheme(.dark)
    }
}

@main
struct MetalUpscalerApp: App {
    var body: some Scene {
        WindowGroup("MetalUpscaler") {
            ContentView()
        }
        .windowResizability(.contentMinSize)
    }
}
