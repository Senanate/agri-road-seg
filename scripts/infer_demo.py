"""本地图片 / 实拍视频 / 实时摄像头道路分割与中心线推理检验脚本。

支持：
  - 双推理后端：PyTorch (.pt，自动走 GPU 混合精度) 与 ONNX (.onnx，ONNXRuntime 验证部署权重)
  - 四种输入源：单张图片、图片目录、实拍视频文件 (.mp4/.avi/.mov)、实时摄像头 (0/1)
  - 实时叠加可视化：绿色可通行路面掩码 + 绿色约束拟合导航中心线（可选黄色原始中线对照）+ 延迟/FPS 面板
  - 连续视频/摄像头模式自动启用帧间跳变门限（prev_coeffs），可直接检验在线控制稳定性
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.centerline import extract_centerline_constrained, extract_centerline_raw
from src.dataset import IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
DEFAULT_WEIGHT = str(REPO_ROOT / "runs" / "exp1_lite_bcedice_all" / "last.pt")


class RoadSegmenter:
    """统一封装 .pt（PyTorch）与 .onnx（ONNXRuntime）单帧推理接口，输出 [H, W] 道路概率图。"""

    def __init__(self, weight_path: str, device: str = "auto"):
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"权重文件不存在: {weight_path}")
        self.weight_path = weight_path
        ext = os.path.splitext(weight_path)[1].lower()

        if ext == ".onnx":
            import onnxruntime as ort

            avail = ort.get_available_providers()
            if device == "cpu":
                providers = ["CPUExecutionProvider"]
            elif "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(weight_path, providers=providers)
            self.input_name = self.sess.get_inputs()[0].name
            _, _, h, w = self.sess.get_inputs()[0].shape
            self.img_w, self.img_h = int(w), int(h)
            self.backend = f"ONNX({self.sess.get_providers()[0].replace('ExecutionProvider', '')})"
            self.is_onnx = True
        elif ext in (".pt", ".pth"):
            import torch
            from src.models import build_model

            use_cuda = (device != "cpu") and torch.cuda.is_available()
            self.torch = torch
            self.device = torch.device("cuda" if use_cuda else "cpu")
            self.use_amp = use_cuda
            ck = torch.load(weight_path, map_location=self.device, weights_only=False)
            self.img_w, self.img_h = int(ck["img_size"][0]), int(ck["img_size"][1])
            self.model = build_model(ck["arch"]).to(self.device)
            self.model.load_state_dict(ck["model"])
            self.model.eval()
            self.backend = f"PyTorch({'CUDA' if use_cuda else 'CPU'})"
            self.is_onnx = False
        else:
            raise ValueError(f"不支持的权重后缀 '{ext}'，请传入 .pt/.pth 或 .onnx")

        # 预热一次消除首帧初始化耗时干扰
        self.predict_prob(np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8))

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """缩放至模型输入尺寸并按 ImageNet 参数标准化为 [1, 3, H, W] float32。"""
        if (bgr.shape[1], bgr.shape[0]) != (self.img_w, self.img_h):
            bgr = cv2.resize(bgr, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(norm.transpose(2, 0, 1)[None, :, :, :])

    def predict_prob(self, bgr: np.ndarray) -> np.ndarray:
        """执行单帧前向推理，返回模型尺寸 (img_h, img_w) 下的道路概率图 [0, 1]。"""
        inp = self._preprocess(bgr)
        if self.is_onnx:
            out = self.sess.run(None, {self.input_name: inp})[0]
            return out[0, 0]
        with self.torch.no_grad():
            t = self.torch.from_numpy(inp).to(self.device)
            with self.torch.amp.autocast("cuda", enabled=self.use_amp):
                prob = self.torch.sigmoid(self.model(t))
            if self.use_amp:
                self.torch.cuda.synchronize()
            return prob[0, 0].float().cpu().numpy()


def draw_polyline(img: np.ndarray, pts_uv: np.ndarray, sx: float, sy: float, color, thickness: int = 3):
    """将模型尺寸下的中心线坐标映射回原图分辨率并绘制抗锯齿折线。"""
    if len(pts_uv) < 2:
        return
    scaled = np.stack([pts_uv[:, 0] * sx, pts_uv[:, 1] * sy], axis=1)
    arr = np.round(scaled).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def process_frame(
    segmenter: RoadSegmenter,
    frame_bgr: np.ndarray,
    tau: float,
    prev_coeffs=None,
    show_raw: bool = False,
):
    """对单帧执行：推理 -> 二值化 -> 中心线提取 -> 原分辨率可视化叠加，返回 (叠加图, 新系数, 统计信息)。"""
    orig_h, orig_w = frame_bgr.shape[:2]
    t0 = time.perf_counter()
    prob = segmenter.predict_prob(frame_bgr)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    pred_mask = (prob >= tau).astype(np.uint8)

    t1 = time.perf_counter()
    con_res = extract_centerline_constrained(pred_mask, prev_coeffs=prev_coeffs)
    raw_res = extract_centerline_raw(pred_mask) if show_raw else None
    post_ms = (time.perf_counter() - t1) * 1000.0

    # 将过滤后的近场道路掩码映射回原图尺寸做半透明绿色叠加
    clean_mask = con_res.get("clean_mask", pred_mask)
    mask_full = cv2.resize(clean_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    vis = frame_bgr.copy()
    vis[mask_full > 0] = (vis[mask_full > 0] * 0.6 + np.array([0, 210, 0]) * 0.4).astype(np.uint8)

    sx = orig_w / float(segmenter.img_w)
    sy = orig_h / float(segmenter.img_h)
    thick = max(2, int(round(orig_w / 320.0 * 2)))
    if show_raw and raw_res is not None and raw_res["valid"]:
        draw_polyline(vis, raw_res["points_uv"], sx, sy, (0, 255, 255), thickness=max(1, thick - 1))  # 黄线：原始中线
    if con_res["valid"]:
        draw_polyline(vis, con_res["points_uv"], sx, sy, (0, 255, 0), thickness=thick)               # 绿线：约束拟合中线

    total_ms = infer_ms + post_ms
    fps = 1000.0 / max(total_ms, 1e-3)
    road_pct = float((clean_mask > 0).mean() * 100.0)
    gate_tag = " [GATED]" if con_res.get("gated", False) else ""

    # 顶部半透明信息栏，方便在实拍视频与演示中直观核查时延与帧率
    hud = (
        f"{segmenter.backend} | infer:{infer_ms:.1f}ms post:{post_ms:.1f}ms ({fps:.0f}FPS) "
        f"| road:{road_pct:.1f}% tau:{tau}{gate_tag}"
    )
    bar_h = max(28, int(orig_h * 0.055))
    cv2.rectangle(vis, (0, 0), (orig_w, bar_h), (20, 20, 20), -1)
    font_scale = max(0.45, min(0.8, orig_w / 1100.0))
    cv2.putText(vis, hud, (10, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    next_coeffs = con_res["coeffs"] if con_res["valid"] else prev_coeffs
    info = {"infer_ms": infer_ms, "post_ms": post_ms, "road_pct": road_pct, "valid": con_res["valid"]}
    return vis, next_coeffs, info


def save_image_unicode(path: str, bgr: np.ndarray):
    """兼容 Windows 中文路径的图像保存方法。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    ok, buf = cv2.imencode(ext, bgr)
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def read_image_unicode(path: str) -> np.ndarray:
    """兼容 Windows 中文路径的图像读取方法。"""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图像: {path}")
    return img


def run_images(segmenter, img_paths, args):
    """单图或图片目录推理模式（静态图片间不启用帧间滤波）。"""
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    infer_list, post_list = [], []

    for idx, ip in enumerate(img_paths, 1):
        frame = read_image_unicode(ip)
        vis, _, info = process_frame(segmenter, frame, args.tau, prev_coeffs=None, show_raw=args.show_raw)
        infer_list.append(info["infer_ms"])
        post_list.append(info["post_ms"])
        print(
            f"[{idx:3d}/{len(img_paths)}] {os.path.basename(ip)} | "
            f"infer={info['infer_ms']:.1f}ms post={info['post_ms']:.1f}ms | road={info['road_pct']:.1f}%",
            flush=True,
        )
        if args.save_dir:
            out_name = os.path.splitext(os.path.basename(ip))[0] + "_pred.jpg"
            save_image_unicode(os.path.join(args.save_dir, out_name), vis)
        if args.show:
            cv2.imshow("Road Segmentation Demo (Press any key / Q to quit)", vis)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break

    if args.show:
        cv2.destroyAllWindows()
    print(f"完成 {len(infer_list)} 张图像 | 平均推理 {np.mean(infer_list):.2f} ms | 平均后处理 {np.mean(post_list):.2f} ms")


def run_stream(segmenter, source, is_cam: bool, args):
    """实拍视频或实时摄像头流式推理模式（启用 prev_coeffs 帧间跳变抑制）。"""
    cap = cv2.VideoCapture(int(source) if is_cam else source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps_in <= 1.0 or fps_in > 120.0:
        fps_in = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_cam else 0

    writer = None
    out_video_path = ""
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        stem = f"camera_{source}" if is_cam else Path(source).stem
        out_video_path = os.path.join(args.save_dir, f"{stem}_pred.mp4")
        writer = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    prev_coeffs = None
    infer_list, post_list = [], []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            vis, prev_coeffs, info = process_frame(segmenter, frame, args.tau, prev_coeffs=prev_coeffs, show_raw=args.show_raw)
            infer_list.append(info["infer_ms"])
            post_list.append(info["post_ms"])
            if writer is not None:
                writer.write(vis)
            if args.show:
                cv2.imshow("Road Segmentation Live (Press Q/ESC to quit)", vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
            if not is_cam and (frame_idx % 50 == 0 or frame_idx == total_frames):
                print(f"已处理视频帧 [{frame_idx}/{total_frames}] | 平均推理 {np.mean(infer_list):.1f} ms", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if infer_list:
        mean_total = float(np.mean(infer_list) + np.mean(post_list))
        print(
            f"流式推理完成：{len(infer_list)} 帧 | 平均推理 {np.mean(infer_list):.2f} ms + 后处理 {np.mean(post_list):.2f} ms "
            f"(~{1000.0/max(mean_total, 1e-3):.1f} FPS)"
        )
    if out_video_path:
        print(f"结果视频已保存：{out_video_path}")


def main():
    ap = argparse.ArgumentParser(description="本地图片 / 实拍视频 / 摄像头道路分割与中心线实时检验脚本")
    ap.add_argument("--source", required=True, help="输入源：单张图片路径、图片目录、视频文件路径或摄像头编号（如 0）")
    ap.add_argument("--weights", default=DEFAULT_WEIGHT, help=f"权重路径（.pt 或 .onnx，默认 {DEFAULT_WEIGHT}）")
    ap.add_argument("--tau", type=float, default=0.3, help="道路二值化概率阈值（默认 0.3，对应 exp1/last.pt 最佳实测值）")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="运行设备（默认自动优先 CUDA）")
    ap.add_argument("--save-dir", default="", help="输出目录（传入则自动保存叠加结果图或 .mp4 视频）")
    ap.add_argument("--show", action="store_true", help="弹窗实时预览推理画面（按 Q 或 ESC 退出）")
    ap.add_argument("--show-raw", action="store_true", help="同时叠加黄色未约束原始中线，便于直观对比拟合平滑效果")
    args = ap.parse_args()

    segmenter = RoadSegmenter(args.weights, device=args.device)
    print(f"已加载模型：{args.weights} | 后端：{segmenter.backend} | 输入尺寸：{segmenter.img_w}x{segmenter.img_h} | tau={args.tau}")

    src = args.source.strip()
    if src.isdigit():
        # 摄像头默认开启实时弹窗，除非无图形界面
        args.show = True
        run_stream(segmenter, src, is_cam=True, args=args)
    elif os.path.isdir(src):
        imgs = sorted(
            os.path.join(src, f) for f in os.listdir(src)
            if os.path.splitext(f)[1].lower() in IMG_EXTS and not f.startswith("._")
        )
        if not imgs:
            raise RuntimeError(f"目录中未找到图片文件: {src}")
        run_images(segmenter, imgs, args)
    elif os.path.isfile(src):
        ext = os.path.splitext(src)[1].lower()
        if ext in IMG_EXTS:
            run_images(segmenter, [src], args)
        elif ext in VID_EXTS:
            run_stream(segmenter, src, is_cam=False, args=args)
        else:
            raise ValueError(f"不支持的文件类型 '{ext}'：{src}")
    else:
        raise FileNotFoundError(f"输入源不存在: {src}")


if __name__ == "__main__":
    main()
