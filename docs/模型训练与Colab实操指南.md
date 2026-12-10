# PyTorch U-Net 道路分割工程构建记录与 Google Colab 训练实操指南

> 对应课题：面向精准农业的机器视觉与北斗 RTK 融合农机自主导航技术（开题报告第 3.2 节、3.8 节）  
> 工程目录：`agri-road-seg\`  
> 配套数据集：`data/processed/orfd_agroscapes_512x288.zip`（729.69 MB，12,629 组）

---

## 一、工程文件清单与设计说明（工作过程记录）

为了同时满足**毕业论文第 3 章的算法消融工作量**与**后期 Jetson Nano（ROS 1 Melodic + TensorRT FP16，≥ 10 Hz）实机部署约束**，整个工程坚持零冗余依赖原则（仅需标准 PyTorch、OpenCV、NumPy、Matplotlib，在 Google Colab 与本地 `yolo5` 环境中均可零配置直接运行）：

| 文件 | 作用 | 与开题报告及部署约束的对应关系 |
|---|---|---|
| `src/models.py` | 定义 `RoadUNet` 与 `BCEDiceLoss` | ① 同时支持 **轻量化 U-Net（`lite`：通道 `16-32-64-128-256`，1.96M 参数，7.5 MB ONNX）** 与 **标准 U-Net（`std`：通道 `64-128-256-512-1024`，31.38M 参数）**；② 上采样用 `Bilinear Upsample + Conv` 替代反卷积，避免棋盘伪影且 TensorRT FP16 导出干净；③ `BCEDiceLoss(alpha)` 严格实现报告式（2），`alpha=1.0` 时自动退化为纯 BCE 供消融对比 |
| `src/dataset.py` | 基于 `manifest.csv` 的数据集加载与在线增强 | ① 按 `sources` 一键切换全量（ORFD+Agroscapes）或纯 ORFD 训练；② 实现报告 3.2 节要求的亮度/对比度扰动、小角度旋转（±10°）、适度高斯模糊与水平翻转；③ 采用 `np.fromfile + cv2.imdecode` 兼容 Windows 中文路径与 Linux/Colab |
| `src/centerline.py` | 道路掩码后处理与导航中心线提取 | 严格实现报告式（3）–（5）与 3.8 节消融链：提供 **`extract_centerline_raw`**（原始逐行中点基线）与 **`extract_centerline_constrained`**（形态学平滑 → 近场最大连通域筛选 → 透视宽度异常剔除 → 距离衰减加权二次拟合 → 残差重拟合与帧间跳变门限），并预留单应矩阵 `H` 地面投影接口供后期上车直用 |
| `scripts/train.py` | 混合精度（AMP）训练与最优阈值 `τ` 搜索 | ① `AdamW + CosineAnnealingLR + CUDA AMP`；② 每轮结束自动写 `last.pt / best.pt / history.csv`（Colab 直写 Drive 防断连丢进度，支持 `--resume` 断点续训）；③ 每轮分源汇报 ORFD 与 Agroscapes 验证 IoU；④ 训完自动在 **ORFD 验证集**上搜索最优二值化阈值 `τ ∈ [0.30, 0.70]`（报告式 1，刻意不碰 `GH010041` 以防测试集间接泄露）并写入 `best.pt` 与 `summary.json` |
| `scripts/evaluate.py` | 测试集综合评测与可视化拼图 | 分组输出 **总测试集 / ORFD 测试集（2,193 帧）/ Agroscapes 真实农田人工测试集（25 帧）** 的像素指标（IoU / Dice / Precision / Recall）、**原始 vs 约束中心线横向误差（MAE / RMSE）与有效前视覆盖率**、GPU 推理与 CPU 后处理时延，并生成四列对照图 `vis_test_grid.jpg`（原图 / GT / 预测 / 黄线原始中线 vs 绿线加权拟合中线） |
| `scripts/export_onnx.py` | 静态 ONNX（`opset=11`）导出与校验 | 在输出端封装 `Sigmoid` 直接输出道路概率图 `p_ij ∈ [0, 1]`；采用 Jetson Nano JetPack 4.x TensorRT 兼容性最好的 **`opset=11` + 静态输入尺寸** 导出，并自动用 ONNXRuntime 做数值一致性校验及打印 Nano 端 `trtexec --fp16` 转换命令 |
| `notebooks/train_colab.ipynb` | Google Colab 开箱即用训练笔记本 | 一键挂载 Drive、自动找包并解压到 Colab 本地 SSD `/content/data`、运行主模型与 3 组论文消融实验、内联预览曲线与测试拼图，最后自动打印可直接粘贴进论文的 Markdown 汇总表 |

### 本地 RTX 4060 端到端冒烟验证记录
在正式上传 Colab 前，已在本地 `D:\Anconda\envs\yolo5`（PyTorch 2.4.1+cu118，RTX 4060 Laptop）上从真实压缩包抽样 168 组（覆盖全部 7 个划分×来源分组）完成全链路验证：
1. **缺陷拦截与修复**：首次冒烟发现 Windows 中文路径下 `cv2.imread` 读取失败，已立即改为 `np.fromfile + cv2.imdecode`；同时清除了 `UpBlock` 中 2 行会触发 ONNX `TracerWarning` 的冗余分支。
2. **全流程实测通过**：
   - `scripts/train.py` 训练 2 轮 + `--resume` 续训第 3 轮 + 自动阈值搜索与曲线绘制全部通过；
   - `scripts/evaluate.py` 分源输出像素指标、原始/约束中心线消融指标与四列对照图；实测 `lite`（`320×192`）在 RTX 4060 上 GPU 单帧推理均值 **5.37 ms（186.3 FPS）**、CPU 中心线后处理 **1.60 ms**；
   - `scripts/export_onnx.py` 导出 `road_unet_lite_320x192.onnx`（**7.50 MB**，`opset=11`），ONNXRuntime 数值校验通过（`max |PyTorch - ONNX| = 5.96e-08`）；
   - `unet_std`（**31.38M 参数**）前向推理与 `BCE+Dice` / 纯 `BCE` 损失均验证无误。

---

## 二、接下来如何在 Google Colab 中训练（实操步骤）

### 第 1 步：上传 `road_seg` 文件夹到 Google 云端硬盘
你已上传了 `orfd_agroscapes_512x288.zip`。接下来把本地整个 **`agri-road-seg`** 文件夹上传到 Google Drive（推荐与压缩包放在同一个目录下，例如 `MyDrive/27bishe/`）：

```text
Google 云端硬盘/
└── 27bishe/
    ├── orfd_agroscapes_512x288.zip
    └── road_seg/
        ├── models.py
        ├── dataset.py
        ├── centerline.py
        ├── train.py
        ├── evaluate.py
        ├── export_onnx.py
        └── train_colab.ipynb
```
*(说明：即使你把压缩包直接放在 `MyDrive` 根目录，笔记本第 2 个代码格也会自动递归搜索并定位，无需担心路径报错。)*

---

### 第 2 步：在 Colab 打开笔记本并选择 GPU
1. 在 Google 云端硬盘中右键点击 `agri-road-seg/notebooks/train_colab.ipynb` → **打开方式 → Google Colaboratory**；
2. 顶部菜单点击 **代码执行程序 → 更改运行时类型** → 硬件加速器优先选择 **L4 GPU**（最省算力点且速度极快，30 个 epoch 主模型预计仅需 **约 12～18 分钟**；若选 A100 更快但算力点消耗高；若选 T4 约 25～35 分钟）。

---

### 第 3 步：按顺序运行单元格（先跑通主模型，再跑论文消融）
1. **单元格 1 & 2（挂载与本地解压）**：点击运行，弹出授权提示时允许访问 Google Drive；脚本会自动把 `730 MB` 压缩包拷到 Colab 本地 SSD `/content/data` 并解压（全程约 10～15 秒），之后所有读写均走本地 SSD，彻底避免 Drive 限速。
2. **单元格 3（实验 1：主模型训练）**：运行 `exp1_lite_bcedice_all`（轻量 U-Net、`320×192`、`BCE+Dice`、联合训练 30 轮）。
   - 观察每轮打印的 `val IoU (ORFD ..., Agro ...)` 持续上升即为正常；
   - 若中途意外断连或浏览器关闭，**重新连上后再次运行单元格 1、2、3 即可**（已默认开启 `--resume`，会自动从 Drive 里的 `last.pt` 续训）。
3. **单元格 4（主模型评测 + 可视化 + ONNX 导出）**：跑完自动在网页下方显示 `loss_iou_curve.png` 和 `vis_test_grid.jpg`，同时在 Drive 的 `runs/exp1_lite_bcedice_all/` 下保存好 `best.pt`、`eval_test.json` 和 `road_unet_lite_320x192.onnx`。
4. **单元格 5～7（论文第 3 章消融对比实验，强烈建议跑完）**：
   - `exp2_lite_bce_all`：纯 BCE 损失对比（验证开题报告式 2 中 Dice 损失的作用）；
   - `exp3_std_bcedice_all`：标准 U-Net（31M 参数）对比（验证轻量化模型以极小精度代价换取大幅提速，支撑 Nano 部署选型）；
   - `exp4_lite_bcedice_orfd_only`：仅用 ORFD 训练（对比在 Agroscapes 真实农田测试集上 IoU 的提升，证明农田数据补入的价值）。
5. **单元格 8（一键出表）**：自动汇总全部 4 组实验指标为标准 Markdown 表格，直接用于撰写毕业论文第 3 章与第 6 章。

---

### 第 4 步：拉回结果并在本地/小车上衔接下一步
全部跑完后，把 Google Drive 里的 `runs/` 目录下载回本地 `agri-road-seg\runs\`：
- **论文交付素材**：`loss_iou_curve.png`、`vis_test_grid.jpg`、`eval_test.json` 及汇总对比表；
- **Jetson Nano 实机部署**：把 `exp1_lite_bcedice_all/road_unet_lite_320x192.onnx` 拷到 Jetson Nano，执行导出脚本末尾打印的 `trtexec --fp16` 命令即可立刻实测 Nano 端真实帧率（验证是否稳达 ≥ 10 Hz 目标）。
