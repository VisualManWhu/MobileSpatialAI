# 拍摄包格式 v1 / v2

拍摄包是一个 zip 文件，下列文件位于 zip 根目录。

## manifest.json

```json
{"format_version":1,"capture_id":"cap-001","room_id":"room-001","kind":"model",
 "device":"Pixel 8","created_at":"2026-11-01T08:00:00Z",
 "image_width":640,"image_height":480,"depth_width":80,"depth_height":60,
 "frame_count":120}
```

- `format_version`: int，当前 App 写 2，服务端接受 1 和 2（v2 见文末；上面的示例是 v1 的写法），否则报“不支持的拍摄包版本”。
- `capture_id`, `room_id`, `device`: str；`kind` 固定为 `"model"`。
- `created_at`: ISO8601。
- `image_width/height`: JPEG 分辨率。
- `depth_width/height`: int 或 null（无深度时为 null）。
- `frame_count`: 必须等于 frames.jsonl 行数，否则报“帧数不一致”。

## frames.jsonl

每行一帧：

```json
{"index":1,"t_ns":33000000,"image":"images/000001.jpg","depth":"depth/000001.png",
 "pose":[1,0,0,0, 0,1,0,0, 0,0,1,0, 0.1,0,0,1],
 "fx":500.0,"fy":500.0,"cx":320.0,"cy":240.0,
 "depth_fx":62.5,"depth_fy":62.5,"depth_cx":40.0,"depth_cy":30.0}
```

- `depth`: 路径或 null。
- `pose`: 16 个 float，列主序，为 ARCore `Camera.getPose()` 的 world_from_camera，OpenGL 约定（相机朝 -Z，Y 向上）。读取方式：`np.array(pose).reshape(4,4).T`。
- `fx, fy, cx, cy`: 内参，对应 JPEG 分辨率。
- `depth_fx, depth_fy, depth_cx, depth_cy`: **可选** float，深度图自己的内参，单位为深度图像素（depth_width x depth_height）。
  只在该帧有深度时出现（新增于 v1 内，`format_version` 仍为 1，旧包没有这几项也合法）。
  原因：ARCore 深度图与 GPU 纹理对齐，而不一定与 CPU 图像对齐；App 取 `camera.getTextureIntrinsics()` 的焦距和主点，
  按 `textureIntrinsics.imageDimensions → depth_width/height` 的比例缩放后写入。
  缺失时，按图像内参缩放（见下面 depth 一节）。

## images/*.jpg

ARCore CPU 图像，传感器原始方向（横屏），不旋转。文件缺失报“缺少图片”。

## depth/*.png

16 位单通道，单位毫米，0 表示无效。分辨率为 depth_width x depth_height。

深度内参：帧里有 `depth_fx/fy/cx/cy` 时直接使用；没有时，假定与图像同视场，按比例缩放（fx * depth_width / image_width 等）。
如果没有深度内参，且深度图宽高比与图像宽高比相差超过 1%（|(dw/dh)/(W/H) − 1| > 0.01），服务端认为无法对齐，
跳过该帧的深度（记一行日志，不报错），该帧只用于颜色训练。

## v2 扩展

`format_version: 2` 在 v1 基础上为每帧增加两个字段和一类文件，其余完全不变；服务端同时支持 v1 和 v2。

- `depth_kind`: `"raw"`、`"smooth"` 或 `"lidar"`，缺省为 `"smooth"`，其他值报“frames.jsonl 格式错误”。
  `"raw"` 为 ARCore Raw Depth（未平滑、未填洞）；`"smooth"` 为 `acquireDepthImage16Bits` 的平滑深度；
  `"lidar"` 为 iPhone LiDAR 深度（Stray Scanner 转换而来，见 [iphone-lidar.md](iphone-lidar.md)），置信度为 ARKit 的 0/1/2
  映射到 0/127/255。所有有深度的帧都是 `"lidar"` 时，服务端自动套用 LiDAR 训练设置（`config.LIDAR_OVERRIDES`）。
- `confidence`: 路径（如 `"conf/000001.png"`）或 null。8 位灰度 PNG，与深度图同尺寸，0..255，255 最可信；
  没有 raw depth 的帧为 null。有 `confidence` 时文件必须存在，缺失报“缺少置信度图”。
- 对 v1 包和 `confidence` 为 null 的帧，服务端使用启发式置信度：按像素与 4 邻域的最大深度跳变 g 计算
  1 − g / 10 cm，裁剪到 0..1（跳变 ≥ 10 cm 时为 0，其间线性）。
- 无论置信度来自哪里，深度超过 4 m 的像素置信度为 0，既不参与初始点云，也不参与深度损失。
- 没有深度的帧省略 `depth_kind` 字段。
- `depth_pose`: **可选**，16 个 float，与 `pose` 同约定（列主序、world_from_camera、OpenGL），是**深度图自己那一帧**的相机位姿。
  ARCore Raw Depth 的时间戳总是落后当前相机帧（Pixel 10 Pro 实测 33 ms ～ 1.8 s，中位 108 ms），直接配给关键帧的位姿会错位
  几个深度像素；App 为最近 2 s 的每一帧记录位姿，取 raw depth 时按其时间戳查到对应位姿写入本字段。
  只在 `depth_kind` 为 `"raw"` 的帧出现；缺失时服务端视为 `depth_pose == pose`（平滑深度与当前帧同步）。
  服务端用它反投影初始点云（颜色按投影回当前帧图像取样），训练时若 `depth_pose` 与 `pose` 不同，则从 `depth_pose`
  以深度内参、深度图尺寸单独渲染一次期望深度来做深度损失（不再要求深度图尺寸整除图像尺寸）。
  同一张 raw depth 可能跨越多个关键帧，App 只在它第一次出现的关键帧写入，之后的关键帧回退平滑深度，避免重复数据。

```json
{"index":1,"t_ns":33000000,"image":"images/000001.jpg","depth":"depth/000001.png",
 "depth_kind":"raw","confidence":"conf/000001.png",
 "pose":[1,0,0,0, 0,1,0,0, 0,0,1,0, 0.1,0,0,1],
 "depth_pose":[1,0,0,0, 0,1,0,0, 0,0,1,0, 0.097,0,0.002,1],
 "fx":500.0,"fy":500.0,"cx":320.0,"cy":240.0}
```

## 参考实现

`server/recon3d/capture/format.py` 中的 `load_capture(zip_path, workdir) -> Capture`；格式错误抛 `CaptureFormatError(message_zh)`。测试用生成器：`server/tests/fixtures/make_capture.py`。
