import Recon3DCore
import SwiftUI

@main
struct Recon3DApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            RoomsView().environmentObject(model)
        }
    }
}

struct RoomsView: View {
    @EnvironmentObject var model: AppModel
    @State private var capturing = false
    @State private var settings = false

    var body: some View {
        NavigationStack {
            List {
                if model.rooms.isEmpty {
                    Text("还没有拍摄。点右下角“拍摄”开始：在房间里慢慢走一圈，镜头对着墙面和家具，避免快速转动。")
                        .foregroundStyle(.secondary)
                }
                ForEach(model.rooms) { r in
                    NavigationLink(value: r.id) { RoomRow(room: r) }
                }
            }
            .navigationTitle("Recon3D")
            .navigationDestination(for: String.self) { id in RoomDetailView(roomId: id) }
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button { settings = true } label: { Image(systemName: "gearshape") }
                }
                ToolbarItem(placement: .bottomBar) {
                    Button {
                        capturing = true
                    } label: {
                        Label("拍摄", systemImage: "camera.viewfinder").font(.headline)
                    }
                    .disabled(!CaptureEngine.isSupported)
                }
            }
            .refreshable { await model.refreshAll() }
            .sheet(isPresented: $settings) { SettingsView() }
            .fullScreenCover(isPresented: $capturing) { CaptureView() }
            .overlay(alignment: .bottom) {
                if !CaptureEngine.isSupported {
                    Text("这台设备没有 LiDAR，无法拍摄（需要 iPhone 12 Pro 及以后的 Pro 机型）")
                        .font(.footnote).padding().background(.thinMaterial).padding(.bottom, 60)
                }
            }
        }
    }
}

struct RoomRow: View {
    let room: Room

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(room.name).font(.headline)
            Text("\(room.createdAt.formatted(date: .abbreviated, time: .shortened)) · \(room.frames) 帧 · \(String(format: "%.0f", room.durationS)) 秒 · \(room.mode == "precise" ? "高精" : "快速")")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                if room.isActive || room.uploadProgress != nil { ProgressView().controlSize(.small) }
                Text(room.statusText).font(.subheadline).foregroundStyle(room.error == nil ? Color.primary : Color.red)
            }
        }
        .padding(.vertical, 2)
    }
}

struct SettingsView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.dismiss) var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("例如 100.123.221.8:8765", text: $model.serverText)
                        .keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                    Button("测试连接") { Task { await model.checkServer() } }
                    if !model.healthText.isEmpty { Text(model.healthText).font(.footnote) }
                } header: {
                    Text("重建服务器")
                } footer: {
                    Text("工作站上的 Recon3D 服务（iphone-lidar 分支）。手机和工作站要在同一 Tailscale 网络或同一局域网。")
                }
                Section {
                    Picker("重建模式", selection: $model.defaultMode) {
                        Text("高精（COLMAP 位姿，推荐）").tag("precise")
                        Text("快速（ARKit 位姿）").tag("fast")
                    }
                    Toggle("查看时用高清颜色（SH，多载入约 70 MB）", isOn: $model.useSH)
                } header: {
                    Text("重建与查看")
                } footer: {
                    Text("高精模式约 40–50 分钟，物体识别（两步）再约 35 分钟。")
                }
            }
            .navigationTitle("设置")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("完成") { dismiss() } } }
        }
    }
}
