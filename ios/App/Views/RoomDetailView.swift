import Recon3DCore
import SwiftUI

struct RoomDetailView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.dismiss) var dismiss
    let roomId: String
    @State private var confirmDelete = false

    var body: some View {
        if let r = model.room(roomId) {
            List {
                Section("状态") {
                    HStack {
                        if r.isActive || r.uploadProgress != nil { ProgressView().controlSize(.small) }
                        Text(r.statusText).foregroundStyle(r.error == nil ? Color.primary : Color.red)
                    }
                    if let p = r.uploadProgress { ProgressView(value: p) }
                    if r.jobState != nil && r.jobState != "done" && r.jobState != "failed" { ProgressView(value: r.jobProgress) }
                    if r.objectsState == "queued" || r.objectsState == "running" { ProgressView(value: r.objectsProgress) }
                }
                Section {
                    if r.hasScene {
                        NavigationLink("查看三维场景和物体") { ViewerScreen(roomId: r.id) }
                    }
                    if r.jobId == nil && r.uploadProgress == nil {
                        Button("上传到服务器") { model.retry(r.id) }
                    }
                    if r.error != nil && r.jobId != nil {
                        Button("重试") {
                            model.update(r.id) { $0.error = nil }
                            Task { await model.refresh(r.id) }
                        }
                    }
                    if r.jobState == "done" && (r.objectsState == "failed" || r.objectsState == "none") {
                        Button("识别物体") { Task { await model.requestObjects(r.id) } }
                    }
                    if r.jobState == "done" || r.jobState == "failed" {
                        Button(r.mode == "precise" ? "改用快速模式重算" : "改用高精模式重算") {
                            Task { await model.rerun(r.id, mode: r.mode == "precise" ? "fast" : "precise") }
                        }
                    }
                }
                Section("拍摄") {
                    LabeledContent("关键帧", value: "\(r.frames)")
                    LabeledContent("时长", value: String(format: "%.0f 秒", r.durationS))
                    LabeledContent("路径", value: String(format: "%.1f 米", r.pathM))
                    LabeledContent("拍摄包", value: ByteCountFormatter.string(fromByteCount: r.zipBytes, countStyle: .file))
                    LabeledContent("模式", value: r.mode == "precise" ? "高精" : "快速")
                    if let j = r.jobId { LabeledContent("任务", value: j) }
                    ShareLink(item: r.zipURL) { Label("导出拍摄包", systemImage: "square.and.arrow.up") }
                }
                Section {
                    Button("删除（本机和服务器）", role: .destructive) { confirmDelete = true }
                }
            }
            .navigationTitle(r.name)
            .refreshable { await model.refresh(r.id) }
            .confirmationDialog("删除这个房间？", isPresented: $confirmDelete, titleVisibility: .visible) {
                Button("删除本机和服务器上的数据", role: .destructive) {
                    Task {
                        await model.delete(r.id, onServer: true)
                        dismiss()
                    }
                }
                Button("只删本机", role: .destructive) {
                    Task {
                        await model.delete(r.id, onServer: false)
                        dismiss()
                    }
                }
            }
        } else {
            Text("房间已删除")
        }
    }
}
