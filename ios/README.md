# Recon3D iOS（iPhone LiDAR 拍摄 → 服务器重建 → 手机查看）

这是 Android 版 Remy 的 iOS 原生版本，按 I0 的方法实现：

- **拍摄**：ARKit 世界跟踪 + LiDAR 深度。每帧按 5 cm / 5° / 1 s 选关键帧，与服务端 Stray 转换脚本相同。每个关键帧写入：
  - 1536×1152 的 JPEG（深度图的 6 倍，服务端的深度损失才能启用）；
  - 256×192 的 16 位深度（单位 mm）和置信度图；
  - ARKit 位姿 `camera.transform`，与拍摄包约定相同；
  - 缩放到 JPEG 分辨率的内参，整段取中位数。

  ARKit 一帧里的图像、深度和位姿是同一时刻的，所以不会出现 Stray 那种错开一帧的问题。
- **上传**：拍摄包 v2，`depth_kind "lidar"`，断点续传，默认高精模式。
- **服务端**（iphone-lidar 分支）对 LiDAR 包的处理：
  - 自动套用 LiDAR 训练设置；
  - 重建完成后，物体识别跑两步（v4.4 规则）；
  - 另外导出 SH 三阶的 `scene.spz`。
- **查看**：App 内置与 Android 相同的 three.js + Spark 查看器（`App/Resources/viewer`），运行在 WKWebView 中。
  - 有 `scene.spz` 时用它渲染，颜色更清晰；
  - 可打开物体列表，点一项飞过去并高亮。

代码结构：

| 目录 | 内容 |
|---|---|
| `Recon3DCore/` | 与平台无关的部分（Swift Package）：拍摄包写入、PNG、ZIP 读写、SHA-256、关键帧、内参、上传和接口客户端、物体表。可在 Linux 上 `swift test`（14 个测试） |
| `Recon3DCore/Sources/r3d-pack` | Linux 测试工具：用同一套代码把逐帧数据打包、上传，不需要 iPhone 就能做端到端验证 |
| `App/` | iOS 界面：`Capture/`（ARKit 拍摄）、`Model/`（房间列表、上传、轮询、下载）、`Views/`（列表、详情、设置、查看器） |
| `project.yml` | XcodeGen 工程描述，`setup.sh` 由它生成 `Recon3D.xcodeproj` |

## 周一在借来的 Mac 上装到 iPhone（约 20–30 分钟）

需要准备：

- 一台 Mac，装好与 iPhone 系统版本匹配的 Xcode（App Store，约 10 GB）：
  - **Xcode 不能给比它新的 iOS 装 App**。先在手机"设置 → 通用 → 关于本机"里看 iOS 版本；
  - iOS 26 需要 Xcode 26，Xcode 26 需要 macOS 15.6 或更新。我们的手机是 **iOS 26.5.2**，请装 App Store 上最新的 Xcode 26.x；如果连上手机后 Xcode 提示"不支持此 iOS 版本"或要下载设备支持文件，就是 Xcode 太旧，升级即可；
  - iOS 18 用 Xcode 16 即可；
- 你的 Apple ID（免费账号即可）；
- iPhone 16 Pro 和 USB-C 线。

Xcode 的下载和安装最费时间，最好请同事提前装好，并确认版本对得上手机。

### 1. 拿到代码

任选一种：

```
git clone -b ios-app https://github.com/VisualManWhu/MobileSpatialAI.git
cd MobileSpatialAI/ios
```

或者从工作站拷贝打包好的 `ios` 目录：`/home/admine/AutoNavRobot/iphone_captures/ios_app.zip`，解压后进入 `ios`。

### 2. 生成 Xcode 工程

```
./setup.sh
```

脚本会做三件事：

1. 检查 Xcode；
2. 准备 XcodeGen：有 Homebrew 就用它安装，没有就下载官方二进制到 `ios/.tools`，不需要管理员权限；
3. 生成 `Recon3D.xcodeproj` 并打开 Xcode。

Bundle ID 默认是 `dev.recon3d.ios.<Mac 用户名>`。要改的话：`BUNDLE_ID=com.yourname.recon3d ./setup.sh`。

### 3. 签名并装到手机

1. Xcode → Settings → Accounts：点 +，登录你的 Apple ID。
2. 左侧选 Recon3D 工程 → TARGETS 里的 Recon3D → Signing & Capabilities：
   - 勾选 Automatically manage signing；
   - Team 选"你的名字（Personal Team）"。
3. 用线连上 iPhone，手机上点"信任此电脑"。
4. 第一次连接需要打开开发者模式：手机"设置 → 隐私与安全性 → 开发者模式"，打开后重启手机，再确认一次。
5. Xcode 顶部的运行目标选你的 iPhone，按 ⌘R。第一次会编译约 1–2 分钟（含 Swift Package）。
6. 手机提示"不受信任的开发者"时：在"设置 → 通用 → VPN 与设备管理"里点你的 Apple ID → 信任。然后再按一次 ⌘R。

免费 Apple ID 签出的 App 7 天后失效。到时连上 Mac 重新按 ⌘R 即可，数据不会丢。

### 4. 第一次使用

1. App 右上角齿轮 → 重建服务器：填工作站地址，点"测试连接"，看到 GPU 名称即可。
   - 手机要在 Tailscale 里；
   - 地址填运行 iphone-lidar 分支的那个服务（见下面"服务器"一节）。
2. 回到列表点"拍摄"，填房间名后按红色按钮开始。慢慢走一圈：
   - 镜头对着墙面和家具；
   - 顶部提示"移动太快"时放慢。
3. 再按一次停止。App 自动打包并上传，列表里能看到上传进度、训练进度和物体识别进度。
4. 重建完成后点进房间 →"查看三维场景和物体"。右上角"物体 N"打开物体列表。

拍摄包保存在 App 的 Documents 里，在"文件 → 我的 iPhone → Recon3D → captures"中可以看到。详情页的"导出拍摄包"也能用 AirDrop 发到电脑。

## 服务器

App 需要运行 **iphone-lidar 分支** 的 Recon3D 服务，main 上的服务不认 `depth_kind "lidar"`。用到的接口：

- `POST /uploads`、`PUT /uploads/{id}`、`POST /uploads/{id}/finish`（断点续传）；
- `GET /jobs/{id}`；
- `POST /jobs/{id}/objects`；
- `GET /jobs/{id}/scene.splat`、`scene.spz`（新增）、`objects.zip`；
- `POST /jobs/{id}/rerun`、`DELETE /jobs/{id}`。

用时（RTX 6000 Ada，约 3.5 分钟的录制）：

- 高精重建约 40–50 分钟；
- 两步物体识别约 35 分钟（第一步约 10 分钟，第二步约 25 分钟）。

## 编译出错时

UI 部分只能在 Mac 上编译，周一是第一次编译。核心库已在 Linux 上编译并通过测试。常见情况：

- **找不到 Recon3DCore**：File → Packages → Reset Package Caches，再 ⌘B。
- **Swift 并发相关的报错**：工程是 Swift 5 模式，并发检查一般只报警告。如果报错，把出错行和完整信息发给我。
- **签名报错 "Failed to register bundle identifier"**：Bundle ID 被别人占用了。换一个：`BUNDLE_ID=dev.recon3d.<随便几个字母> ./setup.sh`。
- **查看器一直"加载场景中"**：在 Mac 的 Safari → 开发 → 你的 iPhone 里可以看到网页控制台（App 已打开 inspectable）。
