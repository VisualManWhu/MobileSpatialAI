# iPhone LiDAR（Stray Scanner）录制：重建与物体识别

用 iPhone Pro 的 Stray Scanner App 录一段房间视频（带 LiDAR 深度和 ARKit 位姿），在服务器上一条命令完成：
转换成拍摄包 → precise 重建（LiDAR 设置）→ 物体识别第一步 → 第二步 → 导出 SPZ。

## 一键流程

```
cd server
RECON3D_SAM3_CKPT=<sam3.pt 路径> bash scripts/iphone_pipeline.sh <Stray 录制文件夹或 .zip> <工作目录> [房间 id]
```

- 需要：服务端 venv（默认 `~/.venvs/recon3d`，可用 `PY=` 改）、视觉 sidecar 环境（`server/vision/.venv`）、PATH 上的 `ffmpeg`。
  机器上没有 ffmpeg 时，可以用 OpenCV 写一个只做"视频逐帧解成 JPEG"的替代脚本（转换脚本只用到这一个功能）。
- 在 git worktree 里运行时，SAM 3 权重不在 worktree 的 `checkpoints/` 下，要用 `RECON3D_SAM3_CKPT`
  （`run_objects_job.py` 也认 `R3D_SAM3_CKPT`）指到主仓库的权重。
- 实测用时（RTX 6000 Ada 48 GB，约 3000 帧、3.5 分钟的录制）：约 70–85 分钟，其中训练约 40 分钟、第一步约 10 分钟、第二步约 25 分钟。

工作目录里的结果：

| 路径 | 内容 |
|---|---|
| `capture.zip`、`convert.json` | 拍摄包和转换摘要（帧数、视频偏移、关键帧数、内参、置信度分布） |
| `retrain-final/` | 重建结果：`scene.ply`、`scene.splat`、`scene_sh3.spz`、`poses_cv.npy`（precise 位姿）、`eval.json`、第一步的 `objects/` |
| `objects_v44/objects/` | 两步合并后的物体表（`objects.json` + `objects.bin`，与 `scene.splat` 同序） |
| `objects_v44/pass2.json` | 第二步明细：新物体、被拒候选及原因、与第一步的冲突票、包围盒修正 |
| `pass2_cache.pkl` | 第二步的掩码 / 观测缓存：改后面的规则时加 `--cache` 重跑，不用再跑 SAM 3（约 2 分钟） |
| `*.log` | 各步日志 |

## 各步要点

1. **转换**（`scripts/stray_to_capture.py`）：
   - Stray 的视频经常比 `odometry.csv` 少开头一帧。脚本按帧数自动对齐（视频第 k 帧对应 odometry 第 k+1 行）。
     错开一帧会让 PSNR 从 24 dB 掉到 19 dB。
   - 位姿从 OpenCV 约定转回 ARCore 的 OpenGL 约定。
   - 图像缩放到深度图的整数倍（1536x1152 = 6 x 256x192），这样深度损失才能启用。
   - 内参取整段录制的中位数，避免 COLMAP 为每帧建一个相机。
   - 置信度 0/1/2 映射到 0/127/255，只有高置信度像素参与初始化。
2. **重建**（`eval_scene.py --mode precise --train`）：拍摄包的 `depth_kind` 为 `"lidar"` 时，自动套用
   `config.LIDAR_OVERRIDES`：深度损失权重 5.0、Huber δ 2 cm、初始点云跨帧一致性 3 cm、按法向初始化扁平高斯、
   自由空间剔除 5 cm。
3. **第一步**（`run_objects_job.py`）：沿用 v3.1 方法（SAM 3 概念掩码 + 实例特征 + VLM 确认），LiDAR 场景用
   高斯拟合的结构平面加 8 cm / 法向带。
4. **第二步**（`objects_second_pass.py --rules v44`）：第一步锁定。600 帧上跑 SAM 3（词表概念 + "small object"），
   掩码按渲染深度反投影到 2 cm 体素：
   - 落在第一步物体上的，只记票，不改标签；
   - 落在空体素上的，跨帧合并成候选，再经帧数、尺寸、VLM 确认后加入；
   - 最后修正包围盒，合并植物碎块，复核沙发组合。

   规则集说明见脚本开头的注释。
5. **导出**（`export_spz.py`）：SH 3 阶 SPZ，高斯顺序与 `.splat` 一致，供网页查看器 `?sh=` 使用。

## 三个场景的结果（2026-12）

| 场景 | PSNR | 深度误差中位（对 LiDAR） | 离 LiDAR > 10 cm 的不透明高斯 | 物体数 | 用户核对正确率 |
|---|---|---|---|---|---|
| 办公室（v4.3 规则） | 25.09 dB | 3.0 cm | 4.7% | 107 | 82.2% |
| 场景 1811（v4.4） | 24.73 dB | 2.2 cm | 7.7% | 73 | 84.9% |
| 住宅 b95（v4.4） | 28.41 dB | 3.05 cm | 2.2% | 76 | 96.1% |

## 已知限制

- 重新训练同一录制，重建指标可复现，但物体表约 40% 会变：高斯的随机性会改变第一步的聚类。
  对同一个训练结果重跑物体识别，结果逐项相同。
- 第一步把一件家具拆成几块时（如 L 型沙发被拆成"扶手椅"和"茶几"），第二步按设计不推翻第一步，只记冲突票。
- main 上的服务端还不认 `depth_kind "lidar"`。旧服务端可以用 `stray_to_capture.py --depth-kind raw` 转换。

## 核验和评估脚本（`server/scripts/checks/`，用服务端 venv，`PYTHONPATH=server`）

- `verify_inputs.py <capture.zip> arkit=arkit [precise=poses_cv.npy]`：用训练器看到的张量做 V1–V3 核验。
  - V2：图像和深度尺寸，以及深度损失是否可用。
  - V1/V3：把 LiDAR 投到相隔 5 帧和 20 帧的帧上，看跨帧残差（正常时中位数约 1–2 cm）。
- `photo_consistency.py <capture.zip>[::poses_cv.npy]`：V6，彩色图和位姿是否配对正确。正常时平均灰度差约 9–13；错开一帧时 20 以上。
- `lidar_metrics.py <capture.zip> <out.json> final=scene.ply::poses_cv.npy`：以 LiDAR 为参照的几何指标，包括渲染深度误差、floater 比例、完整度和平面厚度。
- `eval_annotations.py <候选 objects.json> <已核对 objects.json> <标注 json>`：按 3D 位置把新物体表和用户核对过的表对齐，统计判对的物体是否还在、错的是否已去掉。

## iOS 原生 App

`ios/`：iPhone 上直接用 ARKit 拍摄，不再需要 Stray Scanner 和转换脚本。拍摄包与转换脚本的输出相同，在 b95 录制上逐帧比对过：

- 1521 个关键帧；
- 位姿、深度和置信度完全一致；
- 内参相差 0.01 px。

App 会自动上传，并下载重建结果和物体表。安装步骤见 `ios/README.md`。
