import Recon3DCore
import SwiftUI
import WebKit

/// The Gaussian-splat viewer: the same three.js + Spark page as the Android app (Resources/viewer), in a
/// WKWebView that can only reach the bundled page and this room's files through the r3d:// scheme.
struct ViewerScreen: View {
    @EnvironmentObject var model: AppModel
    let roomId: String
    @StateObject private var bridge = ViewerBridge()
    @State private var showObjects = false

    var body: some View {
        let r = model.room(roomId)
        ZStack {
            Color(white: 0.07).ignoresSafeArea()
            if let r = r {
                ViewerWebView(room: r, useSH: model.useSH && r.hasSpz, bridge: bridge).ignoresSafeArea(edges: .bottom)
            }
            if bridge.loaded == nil && bridge.error == nil {
                ProgressView("加载场景中…").tint(.white).foregroundStyle(.white)
            }
            if let e = bridge.error {
                Text(e).foregroundStyle(.white).padding().background(.red.opacity(0.8), in: RoundedRectangle(cornerRadius: 10))
            }
        }
        .navigationTitle(r?.name ?? "")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .navigationBarTrailing) {
                if !bridge.objects.isEmpty {
                    Button("物体 \(bridge.objects.filter { !$0.isStructure }.count)") { showObjects = true }
                }
            }
        }
        .sheet(isPresented: $showObjects) {
            ObjectsList(objects: bridge.objects) { o in
                showObjects = false
                if let js = o.flyToJS { bridge.run(js) }
            } onClear: {
                showObjects = false
                bridge.run("window.highlightObject(0)")
            }
            .presentationDetents([.medium, .large])
        }
    }
}

struct ObjectsList: View {
    let objects: [SceneObject]
    let onPick: (SceneObject) -> Void
    let onClear: () -> Void

    var body: some View {
        NavigationStack {
            List {
                Section("物体") {
                    ForEach(objects.filter { !$0.isStructure }) { o in row(o) }
                }
                Section("房间结构") {
                    ForEach(objects.filter(\.isStructure)) { o in row(o) }
                }
            }
            .navigationTitle("物体")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("取消高亮") { onClear() } } }
        }
    }

    private func row(_ o: SceneObject) -> some View {
        Button {
            onPick(o)
        } label: {
            HStack {
                Text(o.name)
                Spacer()
                if let s = o.size, s.count == 3 {
                    Text(String(format: "%.2f×%.2f×%.2f m", s[0], s[1], s[2])).font(.caption).foregroundStyle(.secondary)
                }
                Text("#\(o.id)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
    }
}

/// Used on the main thread only (SwiftUI and WebKit callbacks).
final class ViewerBridge: ObservableObject {
    @Published var loaded: Int?
    @Published var error: String?
    @Published var objects: [SceneObject] = []
    weak var webView: WKWebView?
    var objectsDir: URL?

    func run(_ js: String) { webView?.evaluateJavaScript(js) }

    func handle(kind: String, number: Int?, text: String?) {
        switch kind {
        case "loaded":
            loaded = number ?? 0
            loadObjects()
        case "error":
            error = text ?? "场景加载失败"
        default:
            break
        }
    }

    private func loadObjects() {
        guard let dir = objectsDir,
              FileManager.default.fileExists(atPath: dir.appendingPathComponent("objects.bin").path),
              let data = try? Data(contentsOf: dir.appendingPathComponent("objects.json")),
              let table = try? ObjectsTable.parse(data) else { return }
        objects = table.sorted
        run("window.loadObjects('/scene/objects.bin')")
    }
}

/// Receives the page's messages (WebKit delivers them on the main thread) and hands them to the bridge.
final class MessageProxy: NSObject, WKScriptMessageHandler {
    weak var bridge: ViewerBridge?

    init(bridge: ViewerBridge) { self.bridge = bridge }

    func userContentController(_ ucc: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any], let kind = body["kind"] as? String else { return }
        let number = (body["arg"] as? NSNumber)?.intValue
        let text = body["arg"] as? String
        let target = bridge
        Task { @MainActor in target?.handle(kind: kind, number: number, text: text) }
    }
}

struct ViewerWebView: UIViewRepresentable {
    let room: Room
    let useSH: Bool
    let bridge: ViewerBridge

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.setURLSchemeHandler(SceneSchemeHandler(room: room), forURLScheme: SceneSchemeHandler.scheme)
        let ucc = WKUserContentController()
        // The page reports through window.Android (the Android app's bridge); map it to WebKit messages.
        let shim = """
        window.Android = {
          onLoaded: function (n) { window.webkit.messageHandlers.r3d.postMessage({kind: "loaded", arg: n}); },
          onError: function (m) { window.webkit.messageHandlers.r3d.postMessage({kind: "error", arg: String(m)}); },
          onRoam: function (on) { window.webkit.messageHandlers.r3d.postMessage({kind: "roam", arg: !!on}); }
        };
        """
        ucc.addUserScript(WKUserScript(source: shim, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        ucc.add(MessageProxy(bridge: bridge), name: "r3d")
        cfg.userContentController = ucc
        let wv = WKWebView(frame: .zero, configuration: cfg)
        wv.isOpaque = false
        wv.backgroundColor = UIColor(white: 0.07, alpha: 1)
        wv.scrollView.isScrollEnabled = false
        if #available(iOS 16.4, *) { wv.isInspectable = true }  // Safari > Develop for debugging
        bridge.webView = wv
        bridge.objectsDir = room.objectsDir
        var q = "?scene=/scene/scene.splat"
        if useSH { q += "&sh=/scene/scene.spz" }
        q += room.home?.query ?? ""
        wv.load(URLRequest(url: URL(string: "\(SceneSchemeHandler.scheme)://app/viewer/index.html\(q)")!))
        return wv
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}

    static func dismantleUIView(_ uiView: WKWebView, coordinator: ()) {
        uiView.configuration.userContentController.removeScriptMessageHandler(forName: "r3d")
    }
}

/// Serves r3d://app/viewer/* from the app bundle and r3d://app/scene/{scene.splat,scene.spz,objects.bin}
/// from the room's folder; nothing else.
final class SceneSchemeHandler: NSObject, WKURLSchemeHandler {
    static let scheme = "r3d"
    let room: Room

    init(room: Room) { self.room = room }

    func resolve(_ path: String) -> (URL, String)? {
        switch path {
        case "/viewer/index.html": return Bundle.main.url(forResource: "index", withExtension: "html", subdirectory: "viewer").map { ($0, "text/html; charset=utf-8") }
        case "/viewer/viewer.js": return Bundle.main.url(forResource: "viewer", withExtension: "js", subdirectory: "viewer").map { ($0, "text/javascript; charset=utf-8") }
        case "/scene/scene.splat": return (room.sceneURL, "application/octet-stream")
        case "/scene/scene.spz": return (room.spzURL, "application/octet-stream")
        case "/scene/objects.bin": return (room.objectsDir.appendingPathComponent("objects.bin"), "application/octet-stream")
        default: return nil
        }
    }

    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url else { return }
        guard let (file, mime) = resolve(url.path), let data = try? Data(contentsOf: file, options: .mappedIfSafe) else {
            let resp = HTTPURLResponse(url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: ["Content-Length": "0"])!
            task.didReceive(resp)
            task.didFinish()
            return
        }
        let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1",
                                   headerFields: ["Content-Type": mime, "Content-Length": String(data.count),
                                                  "Access-Control-Allow-Origin": "*"])!
        task.didReceive(resp)
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}
}
