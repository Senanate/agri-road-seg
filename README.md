# agri-road-seg

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Senanate/agri-road-seg/blob/main/notebooks/train_colab.ipynb)

面向精准农业的机器视觉与北斗 RTK 融合农机自主导航技术 —— 基于 **ORFD + Agroscapes (AgroNav)** 联合数据集的 **U-Net 行间可通行道路分割、导航中心线提取与 Jetson Nano ONNX/TensorRT FP16 部署工程**。

## 目录结构

```text
agri-road-seg/
├── data/
│   └── processed/                  # 清洗统一后的单包数据集（由 .gitignore 忽略提交）
│       └── orfd_agroscapes_512x288.zip  # 12,629 组 512×288 统一二值数据包（729.69 MB）
├── src/                            # 核心算法模块
│   ├── models.py                   # RoadUNet (lite 1.96M / std 31.38M) + BCE+Dice 联合损失
│   ├── dataset.py                  # manifest.csv 数据加载与光照/旋转/模糊增强
│   └── centerline.py               # 原始中线 vs 近场连通域+宽度/残差约束加权二次拟合
├── scripts/                        # 可执行命令行入口（全部仓库相对路径）
│   ├── prepare_dataset.py          # 一键清洗、掩码统一、按序列划分与打包
│   ├── train.py                    # CUDA AMP 混合精度训练、断点续训与最优阈值 τ 寻优
│   ├── evaluate.py                 # 分场景像素评测、中心线消融对比、推理时延与拼图可视化
│   ├── export_onnx.py              # 静态 opset=11 ONNX 导出（面向 Jetson Nano TensorRT FP16）
│   ├── infer_demo.py               # 本地单图/目录/实拍视频/摄像头实时推理检验（支持 .pt 与 .onnx）
│   └── web_demo.py                 # 零依赖本地可视化 Web 检验页面（拖入图片 / 摄像头实时检测）
├── notebooks/
│   └── train_colab.ipynb           # Google Colab 一键训练与消融对比笔记本
├── docs/                           # 数据处理与训练文档
│   ├── 数据集清洗与打包说明.md
│   ├── 模型训练与Colab实操指南.md
│   └── assets/dataset_preview.jpg
├── runs/                           # 训练日志、曲线与评测结果输出目录（git 忽略内容）
└── weights/                        # 最终模型权重与 ONNX/TensorRT 引擎归档目录（git 忽略内容）
```

## 快速开始

### 1. 本地安装依赖（已有 `yolo5` 等 PyTorch+CUDA 环境可跳过）
```bash
pip install -r requirements.txt
```

### 2. 数据清洗与打包（若需从外部原始集 `../datasets/{ORFD,Agroscapes}` 重新生成）
```bash
python scripts/prepare_dataset.py
```

### 3. 本地训练、评测与导出 ONNX
先将 `data/processed/orfd_agroscapes_512x288.zip` 解压到 `data/processed/orfd_agroscapes_512x288`（或在本地指向 `../datasets/orfd_agroscapes_512x288`）：
```bash
# 训练主模型（轻量 U-Net, 320x192, BCE+Dice, ORFD + Agroscapes）
python scripts/train.py \
  --data-dir data/processed/orfd_agroscapes_512x288 \
  --out-dir runs/exp1_lite_bcedice_all \
  --arch lite --img-size 320x192 --alpha 0.5 --sources all --epochs 30 --batch-size 32

# 测试集分场景评测 + 中心线消融 + 可视化拼图
python scripts/evaluate.py \
  --data-dir data/processed/orfd_agroscapes_512x288 \
  --ckpt runs/exp1_lite_bcedice_all/best.pt --split test

# 导出 Jetson Nano 兼容静态 ONNX (opset=11)
python scripts/export_onnx.py \
  --ckpt runs/exp1_lite_bcedice_all/last.pt \
  --out weights/road_unet_lite_bcedice_ep30_320x192.onnx --opset 11

# 本地图片 / 实拍视频 / 摄像头实时推理检验（默认加载 exp1/last.pt，可换 --weights 指向 .onnx）
python scripts/infer_demo.py --source path/to/video_or_images --save-dir runs/demo_out --show --show-raw
python scripts/infer_demo.py --source 0 --weights weights/road_unet_lite_bcedice_ep30_320x192.onnx --show-raw

# 启动本地可视化 Web 检验页面（自动打开 http://127.0.0.1:7860，支持拖图/粘贴/摄像头实时检测）
python scripts/web_demo.py
```

### 4. Google Colab 云端训练（推荐）
直接点击顶部 **Open in Colab** 徽章（或打开 [notebooks/train_colab.ipynb](https://colab.research.google.com/github/Senanate/agri-road-seg/blob/main/notebooks/train_colab.ipynb)），选择 **L4 GPU** 按顺序运行即可：笔记本会自动从本仓库 `git clone` 最新代码，并自动查找你已上传到 Google Drive 的 `orfd_agroscapes_512x288.zip` 解压到本地 SSD 开训，训练产物实时存回 Google Drive。详见 [docs/模型训练与Colab实操指南.md](docs/模型训练与Colab实操指南.md)。

## 详细文档
- [数据集清洗与打包说明](docs/数据集清洗与打包说明.md)
- [模型训练与 Colab 实操指南](docs/模型训练与Colab实操指南.md)
