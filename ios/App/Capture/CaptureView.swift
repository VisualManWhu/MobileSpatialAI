import ARKit
import Recon3DCore
import SceneKit
import SwiftUI

struct CaptureView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.dismiss) var dismiss
    @StateObject private var engine = CaptureEngine()
    @State private var name = "房间 " + Date().formatted(.dateTime.month().day().hour().minute())
    @State private var error: String?

    var body: some View {
        ZStack {
            ARPreview(session: engine.session, delegate: engine).ignoresSafeArea()
            VStack {
                HStack {
                    Button {
                        engine.pause()
                        dismiss()
                    } label: {
                        Image(systemName: "xmark").font(.title2).padding(12).background(.ultraThinMaterial, in: Circle())
                    }
                    .disabled(engine.phase == .recording || engine.phase == .finishing)
                    Spacer()
                    Text(engine.trackingText)
                        .font(.subheadline).padding(.horizontal, 12).padding(.vertical, 6)
                        .background(engine.trackingOK ? Color.green.opacity(0.7) : Color.orange.opacity(0.85), in: Capsule())
                        .foregroundStyle(.white)
                }
                .padding()
                Spacer()
                if engine.phase == .idle {
                    TextField("房间名", text: $name)
                        .textFieldStyle(.roundedBorder).padding(.horizontal, 40)
                }
                stats
                controls.padding(.bottom, 30)
            }
        }
        .onAppear { engine.start() }
        .onDisappear { engine.pause() }
        .alert("拍摄失败", isPresented: .constant(error != nil)) {
            Button("好") { dismiss() }
        } message: {
            Text(error ?? "")
        }
    }

    private var stats: some View {
        HStack(spacing: 18) {
            Label("\(engine.keyframes)", systemImage: "photo.stack")
            Label(String(format: "%.0f s", engine.seconds), systemImage: "timer")
            Label(String(format: "%.1f m", engine.pathM), systemImage: "figure.walk")
        }
        .font(.headline.monospacedDigit()).foregroundStyle(.white)
        .padding(.horizontal, 16).padding(.vertical, 8).background(.black.opacity(0.45), in: Capsule())
        .opacity(engine.phase == .idle ? 0 : 1)
    }

    @ViewBuilder private var controls: some View {
        switch engine.phase {
        case .idle:
            Button {
                engine.beginRecording()
            } label: {
                Circle().fill(.red).frame(width: 74, height: 74).overlay(Circle().stroke(.white, lineWidth: 4))
            }
            .disabled(!engine.trackingOK)
        case .recording:
            Button {
                let home = engine.homeView
                engine.stopRecording(roomName: name) { result in
                    switch result {
                    case .success(let (zip, s)):
                        engine.pause()
                        model.addCapture(id: engine.captureId, name: name, stats: s, zip: zip, home: home)
                        dismiss()
                    case .failure(let e):
                        error = e.localizedDescription
                    }
                }
            } label: {
                RoundedRectangle(cornerRadius: 8).fill(.red).frame(width: 44, height: 44)
                    .padding(15).overlay(Circle().stroke(.white, lineWidth: 4))
            }
        case .finishing:
            ProgressView("正在打包…").tint(.white).foregroundStyle(.white)
                .padding().background(.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
        case .done:
            EmptyView()
        case .failed(let msg):
            Text(msg).foregroundStyle(.white).padding().background(.red.opacity(0.8), in: RoundedRectangle(cornerRadius: 12))
        }
    }
}

/// Camera feed of the capture session (no virtual content).
struct ARPreview: UIViewRepresentable {
    let session: ARSession
    let delegate: ARSessionDelegate

    func makeUIView(context: Context) -> ARSCNView {
        let v = ARSCNView(frame: .zero)
        v.session = session
        v.automaticallyUpdatesLighting = false
        v.rendersCameraGrain = false
        session.delegate = delegate  // the engine keeps receiving every frame
        return v
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}
