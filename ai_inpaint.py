import os
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).parent / "models"
MIGAN_MODEL_PATH = MODEL_DIR / "migan_pipeline_v2.onnx"
MIGAN_MODEL_URL = (
    "https://huggingface.co/CardAnvilModels/MI-GAN-ONNX/resolve/main/migan_pipeline_v2.onnx"
)

_MIGAN_LOCK = threading.Lock()
_MIGAN_NET = None
_MIGAN_LOAD_FAILED = False


def apply_harmonic_border_match(tgt_roi, avg, hole_mask, tgt_gray=None, kernel_size=35):
    """Smoothly propagate luminance-aware border color/lighting bias into patch without high-contrast bleed."""
    border = ~hole_mask
    if int(border.sum()) < 40:
        return avg.astype(np.float32)

    if tgt_gray is None:
        tgt_g = cv2.cvtColor(tgt_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        tgt_g = tgt_gray.astype(np.float32)

    gx = cv2.Sobel(tgt_g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(tgt_g, cv2.CV_32F, 0, 1, ksize=3)
    smooth_b = border & (np.hypot(gx, gy) < 25.0)
    if int(smooth_b.sum()) < 40:
        smooth_b = border

    diff_b = tgt_roi.astype(np.float32) - avg.astype(np.float32)
    med_d = np.median(diff_b[smooth_b], axis=0)
    diff_clamped = np.clip(diff_b, med_d - 14.0, med_d + 14.0)
    w_b = smooth_b.astype(np.float32)
    k = int(kernel_size) | 1
    sig = max(4.0, k * 0.29)

    b_lums = tgt_g[smooth_b]
    p15, p50, p85 = np.percentile(b_lums, [15, 50, 85])
    if (p85 - p15) >= 35.0:
        # Multi-band intensity-gated harmonic match prevents bright skin/UI from bleeding into dark cloth/bezels
        avg_g = cv2.cvtColor(np.clip(avg, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        sigma_l = max(18.0, float(p85 - p15) * 0.35)
        inv_2s2 = -0.5 / (sigma_l * sigma_l)
        acc_bias = np.zeros_like(diff_b)
        acc_w = np.zeros(tgt_g.shape, dtype=np.float32)
        for lk in (float(p15), float(p50), float(p85)):
            wb_k = w_b * np.exp(((tgt_g - lk) ** 2) * inv_2s2).astype(np.float32)
            den_k = cv2.GaussianBlur(wb_k, (k, k), sig)
            num_k = cv2.GaussianBlur(diff_clamped * wb_k[:, :, None], (k, k), sig)
            has_k = den_k > 1e-4
            bias_k = np.where(has_k[:, :, None], num_k / np.maximum(den_k[:, :, None], 1e-4), 0.0)
            px_w = np.exp(((avg_g - lk) ** 2) * inv_2s2).astype(np.float32) * np.where(has_k, 1.0, 0.0).astype(np.float32)
            acc_bias += bias_k * px_w[:, :, None]
            acc_w += px_w
        bias_map = np.where(acc_w[:, :, None] > 1e-4, acc_bias / np.maximum(acc_w[:, :, None], 1e-4), 0.0)
    else:
        num = cv2.GaussianBlur(diff_clamped * w_b[:, :, None], (k, k), sig)
        den = cv2.GaussianBlur(w_b, (k, k), sig)[:, :, None]
        bias_map = np.where(den > 1e-4, num / np.maximum(den, 1e-4), med_d)

    bias_map = np.clip(bias_map, -12.0, 12.0)
    return np.clip(avg.astype(np.float32) + bias_map, 0.0, 255.0)


def compute_ai_dilation_k(tw, th):
    """Return watermark-size-scaled morphological kernel to clear H.264/JPEG halos."""
    m = max(int(tw), int(th))
    if m < 36:
        return 5
    if m <= 62:
        return 7
    if m <= 95:
        return 9
    return 11


def _ensure_migan_weights():
    if MIGAN_MODEL_PATH.exists() and MIGAN_MODEL_PATH.stat().st_size > 20_000_000:
        return True
    if os.environ.get("CLEANCUT_AUTO_DOWNLOAD_AI", "1").strip() == "0":
        return False

    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = MIGAN_MODEL_PATH.with_suffix(".onnx.part")
        req = urllib.request.Request(MIGAN_MODEL_URL, headers={"User-Agent": "CleanCutStudio/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp, tmp_path.open("wb") as out_f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out_f.write(chunk)
        if tmp_path.exists() and tmp_path.stat().st_size > 20_000_000:
            tmp_path.replace(MIGAN_MODEL_PATH)
            return True
        if tmp_path.exists():
            tmp_path.unlink()
    except Exception:
        pass
    return False


def get_migan_net():
    """Return cached OpenCV DNN MI-GAN v2 network, or None if unavailable."""
    global _MIGAN_NET, _MIGAN_LOAD_FAILED
    if _MIGAN_NET is not None:
        return _MIGAN_NET
    if _MIGAN_LOAD_FAILED:
        return None

    with _MIGAN_LOCK:
        if _MIGAN_NET is not None:
            return _MIGAN_NET
        if _MIGAN_LOAD_FAILED:
            return None
        if not _ensure_migan_weights():
            _MIGAN_LOAD_FAILED = True
            return None
        try:
            _MIGAN_NET = cv2.dnn.readNetFromONNX(str(MIGAN_MODEL_PATH))
            return _MIGAN_NET
        except Exception:
            _MIGAN_LOAD_FAILED = True
            return None


def inpaint_patch_ai(
    frame_bgr,
    tight_mask_u8,
    box_xywh,
    dilate_k=None,
    outer_pad_k=5,
    grain_seed=0,
):
    """Run MI-GAN v2 on a 512x512 raw-frame crop around box_xywh with harmonic & grain blending.

    Returns (blended_zone_u8, (zx1, zy1, zx2, zy2), m_outer_zone) or None if model unavailable.
    """
    net = get_migan_net()
    if net is None:
        return None

    h, w = frame_bgr.shape[:2]
    ix, iy, iw, ih = [int(v) for v in box_xywh]
    if iw < 4 or ih < 4 or tight_mask_u8 is None or not (tight_mask_u8 > 0).any():
        return None

    dk = compute_ai_dilation_k(iw, ih) if dilate_k is None else (int(dilate_k) | 1)
    hole_box = cv2.dilate((tight_mask_u8 > 0).astype(np.uint8) * 255, np.ones((dk, dk), np.uint8)) > 0
    opk = max(3, int(outer_pad_k) | 1)
    outer_box = cv2.dilate(hole_box.astype(np.uint8) * 255, np.ones((opk, opk), np.uint8)) > 0

    # Reflect-pad small images (<512px) so MI-GAN always gets full 512x512 native context
    sz = 512
    pad_top = max(0, (sz - h + 1) // 2) if h < sz else 0
    pad_bot = max(0, sz - h - pad_top) if h < sz else 0
    pad_left = max(0, (sz - w + 1) // 2) if w < sz else 0
    pad_right = max(0, sz - w - pad_left) if w < sz else 0

    if pad_top or pad_bot or pad_left or pad_right:
        work_img = cv2.copyMakeBorder(
            frame_bgr,
            pad_top,
            pad_bot,
            pad_left,
            pad_right,
            cv2.BORDER_REFLECT_101,
        )
    else:
        work_img = frame_bgr

    wh, ww = work_img.shape[:2]
    wix, wiy = ix + pad_left, iy + pad_top
    cx, cy = wix + iw // 2, wiy + ih // 2
    x1 = max(0, min(ww - sz, cx - sz // 2))
    y1 = max(0, min(wh - sz, cy - sz // 2))

    crop = work_img[y1:y1 + sz, x1:x1 + sz]
    mask_in = np.full((sz, sz), 255.0, dtype=np.float32)

    bx1, by1 = max(0, wix - x1), max(0, wiy - y1)
    bx2, by2 = min(sz, wix + iw - x1), min(sz, wiy + ih - y1)
    if bx2 <= bx1 or by2 <= by1:
        return None
    sx1, sy1 = bx1 - (wix - x1), by1 - (wiy - y1)
    sx2, sy2 = sx1 + (bx2 - bx1), sy1 + (by2 - by1)
    mask_in[by1:by2, bx1:bx2] = np.where(outer_box[sy1:sy2, sx1:sx2], 0.0, 255.0)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    img_blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None])
    mask_blob = np.ascontiguousarray(mask_in[None, None])

    with _MIGAN_LOCK:
        net.setInput(img_blob, "image")
        net.setInput(mask_blob, "mask")
        out_raw = net.forward()

    out_hwc = np.transpose(out_raw[0], (1, 2, 0))
    ai_bgr = cv2.cvtColor(np.clip(out_hwc, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

    # Extract tight local patch inside work_img & original frame bounds for clean border matching
    zpad = 40
    fx1 = max(0, max(x1 - pad_left, ix - zpad))
    fy1 = max(0, max(y1 - pad_top, iy - zpad))
    fx2 = min(w, min(x1 - pad_left + sz, ix + iw + zpad))
    fy2 = min(h, min(y1 - pad_top + sz, iy + ih + zpad))
    zx1, zy1 = (fx1 + pad_left) - x1, (fy1 + pad_top) - y1
    zx2, zy2 = (fx2 + pad_left) - x1, (fy2 + pad_top) - y1

    tgt_z = crop[zy1:zy2, zx1:zx2]
    ai_z = ai_bgr[zy1:zy2, zx1:zx2]
    m_outer_z = np.zeros(tgt_z.shape[:2], dtype=bool)
    mx1, my1 = max(fx1, ix), max(fy1, iy)
    mx2, my2 = min(fx2, ix + iw), min(fy2, iy + ih)
    if mx2 > mx1 and my2 > my1:
        m_outer_z[my1 - fy1:my2 - fy1, mx1 - fx1:mx2 - fx1] = outer_box[
            my1 - iy:my2 - iy,
            mx1 - ix:mx2 - ix,
        ]

    ai_corr = apply_harmonic_border_match(tgt_z, ai_z, m_outer_z, kernel_size=35)

    # Adaptively sharpen soft GAN texture inside mask if surroundings carry crisp micro-detail
    tgt_g_tmp = cv2.cvtColor(tgt_z, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ring_tex = (cv2.dilate(m_outer_z.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0) & (~m_outer_z)
    if int(ring_tex.sum()) >= 60 and m_outer_z.any():
        ring_lap = float(cv2.Laplacian(tgt_g_tmp, cv2.CV_32F)[ring_tex].var())
        ai_g_tmp = cv2.cvtColor(np.clip(ai_corr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        ai_lap = float(cv2.Laplacian(ai_g_tmp, cv2.CV_32F)[m_outer_z].var())
        if ring_lap > 25.0 and ai_lap < ring_lap * 0.85:
            blur_ai = cv2.GaussianBlur(ai_corr, (5, 5), 1.0)
            gain = min(0.45, max(0.15, 0.25 * (ring_lap / max(1.0, ai_lap) - 1.0)))
            ai_corr = np.clip(ai_corr + gain * (ai_corr - blur_ai), 0.0, 255.0)

    # Match subtle natural sensor grain on smooth neighborhoods to eliminate flat plastic look
    ring_g = (cv2.dilate(m_outer_z.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (~m_outer_z)
    tgt_g = cv2.cvtColor(tgt_z, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(tgt_g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(tgt_g, cv2.CV_32F, 0, 1, ksize=3)
    flat_ring = ring_g & (np.hypot(gx, gy) < 12.0)
    if int(flat_ring.sum()) >= 60 and m_outer_z.any():
        hp_tgt = tgt_g - cv2.GaussianBlur(tgt_g, (5, 5), 1.0)
        ai_g = cv2.cvtColor(ai_corr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp_ai = ai_g - cv2.GaussianBlur(ai_g, (5, 5), 1.0)
        std_tgt = float(np.std(hp_tgt[flat_ring]))
        std_ai = float(np.std(hp_ai[m_outer_z]))
        add_std = max(0.0, min(2.0, std_tgt - std_ai))
        if add_std > 0.25:
            rng = np.random.default_rng(int(grain_seed))
            noise = rng.normal(0.0, add_std, size=ai_corr.shape[:2]).astype(np.float32)
            noise = cv2.GaussianBlur(noise, (3, 3), 0.6)[:, :, None]
            ai_corr = np.clip(ai_corr + noise, 0.0, 255.0)

    # Pure inward ramp: strictly 0.0 outside m_outer_z (zero watermark leak), 1.0 cleanly inside
    dist_in = cv2.distanceTransform(m_outer_z.astype(np.uint8), cv2.DIST_L2, 3)
    ramp = np.clip(dist_in / 3.0, 0.0, 1.0)[:, :, None]
    blended = np.clip(ai_corr * ramp + tgt_z.astype(np.float32) * (1.0 - ramp), 0.0, 255.0).astype(np.uint8)
    return blended, (fx1, fy1, fx2, fy2), m_outer_z
