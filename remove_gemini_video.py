import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from ai_inpaint import (
    apply_harmonic_border_match,
    compute_ai_dilation_k,
    get_migan_net,
    inpaint_patch_ai,
)
from remove_gemini_batch import (
    CONFIDENCE_THRESHOLD,
    SCALED_TEMPLATES,
    SCALES,
    TEMPLATE_GRAY,
    _extract_clipped_box,
    build_star_masks,
    detect_sparkles,
    estimate_color_and_alpha,
    estimate_smooth_background,
    prepare_bg_cache,
)

VIDEO_FOLDER = Path(__file__).parent / "video"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
STAGE2_OFFSETS = [3, 4, 6, 9, 12, 16, 21, 28, 36]


def _detect_by_temporal_gradient(cap, total_frames):
    """Fallback detector for framed/overlay or static low-opacity watermarks (full-res corner first, then global)."""
    n_samp = min(16, max(4, total_frames))
    idxs = sorted({int(i * max(0, total_frames - 1) / max(1, n_samp - 1)) for i in range(n_samp)})
    grays = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    if len(grays) < 4:
        return []

    h, w = grays[0].shape
    tgx = cv2.Sobel(TEMPLATE_GRAY.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    tgy = cv2.Sobel(TEMPLATE_GRAY.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

    # 1) Fast full-resolution bottom-right corner check (preserves fine bevel strokes on framed cards)
    y0, x0 = int(h * 0.60), int(w * 0.65)
    c_gx = np.median([cv2.Sobel(g[y0:, x0:].astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) for g in grays], axis=0).astype(np.float32)
    c_gy = np.median([cv2.Sobel(g[y0:, x0:].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) for g in grays], axis=0).astype(np.float32)
    best_corner = None
    for s in SCALES:
        tw = max(8, int(round(TEMPLATE_GRAY.shape[1] * s)))
        th = max(8, int(round(TEMPLATE_GRAY.shape[0] * s)))
        if tw >= c_gx.shape[1] or th >= c_gx.shape[0]:
            continue
        cc = 0.5 * (
            cv2.matchTemplate(c_gx, cv2.resize(tgx, (tw, th)), cv2.TM_CCOEFF_NORMED)
            + cv2.matchTemplate(c_gy, cv2.resize(tgy, (tw, th)), cv2.TM_CCOEFF_NORMED)
        )
        mn, mx, mnl, mxl = cv2.minMaxLoc(cc)
        sc, loc = (float(mx), mxl) if mx >= -mn else (float(-mn), mnl)
        if sc >= 0.72 and (best_corner is None or sc > best_corner[0]):
            best_corner = (sc, x0 + loc[0], y0 + loc[1], tw, th)
    if best_corner is not None:
        return [best_corner]

    # 2) Global full-frame search (downsampled coarse scan + full-res refine for static symbols anywhere)
    max_dim = max(h, w)
    ds = (760.0 / max_dim) if max_dim > 800 else 1.0
    if ds < 0.99:
        sw, sh = max(32, int(round(w * ds))), max(32, int(round(h * ds)))
        scan_grays = [cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA) for g in grays]
    else:
        ds = 1.0
        scan_grays = grays

    med_gx = np.median([cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) for g in scan_grays], axis=0).astype(np.float32)
    med_gy = np.median([cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) for g in scan_grays], axis=0).astype(np.float32)

    best = None
    coarse_thr = 0.48 if ds < 0.99 else 0.72
    for s in SCALES:
        stw = max(8, int(round(TEMPLATE_GRAY.shape[1] * s * ds)))
        sth = max(8, int(round(TEMPLATE_GRAY.shape[0] * s * ds)))
        if stw >= med_gx.shape[1] or sth >= med_gx.shape[0] or stw < 8 or sth < 8:
            continue
        cc = 0.5 * (
            cv2.matchTemplate(med_gx, cv2.resize(tgx, (stw, sth)), cv2.TM_CCOEFF_NORMED)
            + cv2.matchTemplate(med_gy, cv2.resize(tgy, (stw, sth)), cv2.TM_CCOEFF_NORMED)
        )
        mn, mx, mnl, mxl = cv2.minMaxLoc(cc)
        sc, loc = (float(mx), mxl) if mx >= -mn else (float(-mn), mnl)
        if sc >= coarse_thr and (best is None or sc > best[0]):
            fx = int(round(loc[0] / ds))
            fy = int(round(loc[1] / ds))
            ftw = max(8, int(round(TEMPLATE_GRAY.shape[1] * s)))
            fth = max(8, int(round(TEMPLATE_GRAY.shape[0] * s)))
            best = (sc, fx, fy, ftw, fth, s)

    if best is None:
        return []

    if ds < 0.99:
        _, cx, cy, ctw, cth, base_s = best
        pad = max(16, int(round(max(ctw, cth) * 0.4)))
        rx1, ry1 = max(0, cx - pad), max(0, cy - pad)
        rx2, ry2 = min(w, cx + ctw + pad), min(h, cy + cth + pad)
        fgx = np.median([cv2.Sobel(g[ry1:ry2, rx1:rx2].astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) for g in grays], axis=0).astype(np.float32)
        fgy = np.median([cv2.Sobel(g[ry1:ry2, rx1:rx2].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) for g in grays], axis=0).astype(np.float32)
        best_ref = None
        for mul in (0.94, 0.98, 1.0, 1.02, 1.06):
            ftw = max(8, int(round(TEMPLATE_GRAY.shape[1] * base_s * mul)))
            fth = max(8, int(round(TEMPLATE_GRAY.shape[0] * base_s * mul)))
            if ftw >= fgx.shape[1] or fth >= fgx.shape[0]:
                continue
            cc = 0.5 * (
                cv2.matchTemplate(fgx, cv2.resize(tgx, (ftw, fth)), cv2.TM_CCOEFF_NORMED)
                + cv2.matchTemplate(fgy, cv2.resize(tgy, (ftw, fth)), cv2.TM_CCOEFF_NORMED)
            )
            mn, mx, mnl, mxl = cv2.minMaxLoc(cc)
            sc, loc = (float(mx), mxl) if mx >= -mn else (float(-mn), mnl)
            if sc >= 0.72 and (best_ref is None or sc > best_ref[0]):
                best_ref = (sc, rx1 + loc[0], ry1 + loc[1], ftw, fth)
        if best_ref is not None:
            return [best_ref]
        return []

    return [(best[0], best[1], best[2], best[3], best[4])]


def _nms_boxes(candidates):
    candidates.sort(key=lambda item: item[0], reverse=True)
    kept = []
    for cand in candidates:
        _, x, y, tw, th = cand
        cx, cy = x + tw / 2.0, y + th / 2.0
        overlaps = any(
            abs(cx - (kx + ktw / 2.0)) < max(tw, ktw) * 0.65
            and abs(cy - (ky + kth / 2.0)) < max(th, kth) * 0.65
            for _, kx, ky, ktw, kth in kept
        )
        if not overlaps:
            kept.append(cand)
    return kept


def detect_video_watermarks(cap, total_frames):
    """Sample frames across the whole frame to find watermark seeds (static or moving) + gradient fallback."""
    n_samp = min(8, max(1, total_frames)) if total_frames > 0 else 1
    if n_samp == 1:
        sample_indices = [0]
    else:
        sample_indices = sorted({int(i * max(0, total_frames - 1) / (n_samp - 1)) for i in range(n_samp)})

    # Reorder keyframes so well-spaced frames (start, mid, end, quarters) are checked first for early scale lock
    mid_order = []
    seen = set()
    for frac in (0.0, 0.5, 0.25, 0.75, 1.0):
        idx = sample_indices[min(len(sample_indices) - 1, int(round(frac * (len(sample_indices) - 1))))]
        if idx not in seen:
            seen.add(idx)
            mid_order.append(idx)
    for idx in sample_indices:
        if idx not in seen:
            seen.add(idx)
            mid_order.append(idx)

    detections = []
    locked_scales = None

    for i, idx in enumerate(mid_order):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue

        if locked_scales is None:
            hits = detect_sparkles(frame, full_frame=True, allow_partial=True)
            if hits:
                detections.extend(hits)
                # Lock onto dominant scale(s) so remaining keyframe checks are fast (~15ms)
                base_scales = sorted({h[3] / float(TEMPLATE_GRAY.shape[1]) for h in hits})
                locked_scales = []
                for bs in base_scales:
                    for mul in (0.92, 1.0, 1.08):
                        locked_scales.append(bs * mul)
        else:
            hits = detect_sparkles(frame, full_frame=True, target_scales=locked_scales, min_confidence=0.72, allow_partial=True)
            detections.extend(hits)

        # Once we have strong seed detections across >= 3 early keyframes, full seed set is ready
        if locked_scales is not None and i >= 4 and len(detections) >= 3:
            break

    if not detections:
        grad_hits = _detect_by_temporal_gradient(cap, total_frames)
        if grad_hits:
            return grad_hits, True
        return [], False

    return _nms_boxes(detections), False


def track_per_frame_watermarks(frames, seed_dets, from_gradient=False):
    """Build per-frame trajectory [(sc, x, y, tw, th) | None] handling both static and arbitrary frame movement."""
    n = len(frames)
    h, w = frames[0].shape[:2]

    if from_gradient:
        return [seed_dets[0]] * n, True

    # Build locked candidate scale multipliers around detected seed scales
    seed_scales = sorted({max(0.28, d[3] / float(TEMPLATE_GRAY.shape[1])) for d in seed_dets})
    primary_seed = seed_dets[0]
    track_scales = []
    for bs in seed_scales[:2]:
        for mul in (0.92, 1.0, 1.08):
            track_scales.append(bs * mul)

    # Fast check: test if watermark stays static within <= 3px at primary_seed across all frames
    _, sx, sy, stw, sth = primary_seed
    local_pad = max(14, int(round(max(stw, sth) * 0.35)))
    lx1, ly1 = max(0, sx - local_pad), max(0, sy - local_pad)
    lx2, ly2 = min(w, sx + stw + local_pad), min(h, sy + sth + local_pad)
    base_s = stw / float(TEMPLATE_GRAY.shape[1])

    # Check if all seed keyframes agree within <= 4px (strong static prior)
    seeds_all_static = all(
        abs(d[1] - sx) <= 4 and abs(d[2] - sy) <= 4
        for d in seed_dets
    )

    static_ok = True
    static_scores = []
    if stw < (lx2 - lx1) and sth < (ly2 - ly1) and sx >= 0 and sy >= 0 and sx + stw <= w and sy + sth <= h:
        interp = cv2.INTER_AREA if base_s < 1.0 else cv2.INTER_CUBIC
        tmpl_s = cv2.resize(TEMPLATE_GRAY, (stw, sth), interpolation=interp)
        # Pick strongest color/luma channel (Y, Cr, or Cb) on first matchable seed frame
        p0_ycrcb = cv2.cvtColor(frames[0][ly1:ly2, lx1:lx2], cv2.COLOR_BGR2YCrCb)
        best_ch_idx = 0
        best_ch_sc = -1.0
        for ch_i in range(3):
            res0 = cv2.matchTemplate(p0_ycrcb[:, :, ch_i], tmpl_s, cv2.TM_CCOEFF_NORMED)
            mn0, mx0, _, _ = cv2.minMaxLoc(res0)
            sc0 = max(float(mx0), float(-mn0))
            if sc0 > best_ch_sc:
                best_ch_sc = sc0
                best_ch_idx = ch_i

        if best_ch_sc >= 0.65:
            static_xs, static_ys = [], []
            miss_indices = []
            for t in range(n):
                ycrcb_roi = cv2.cvtColor(frames[t][ly1:ly2, lx1:lx2], cv2.COLOR_BGR2YCrCb)
                res_t = cv2.matchTemplate(ycrcb_roi[:, :, best_ch_idx], tmpl_s, cv2.TM_CCOEFF_NORMED)
                mn, mx, mnl, mxl = cv2.minMaxLoc(res_t)
                sc, loc = (float(mx), mxl) if mx >= -mn else (float(-mn), mnl)
                if sc < 0.65 and best_ch_idx != 0:
                    res_y = cv2.matchTemplate(ycrcb_roi[:, :, 0], tmpl_s, cv2.TM_CCOEFF_NORMED)
                    mny, mxy, mnly, mxly = cv2.minMaxLoc(res_y)
                    scy, locy = (float(mxy), mxly) if mxy >= -mny else (float(-mny), mnly)
                    if scy > sc:
                        sc, loc = scy, locy
                fx, fy = lx1 + loc[0], ly1 + loc[1]
                if sc >= 0.62 and abs(fx - sx) <= 3 and abs(fy - sy) <= 3:
                    static_xs.append(fx)
                    static_ys.append(fy)
                    static_scores.append(sc)
                else:
                    miss_indices.append(t)

            min_static_frac = 0.50 if seeds_all_static else 0.78
            if len(static_scores) < max(1, int(round(min_static_frac * n))):
                static_ok = False
            elif miss_indices:
                probe_set = sorted({
                    miss_indices[0],
                    miss_indices[len(miss_indices) // 2],
                    miss_indices[-1],
                })
                for probe_idx in probe_set:
                    g_probe = detect_sparkles(
                        frames[probe_idx],
                        full_frame=True,
                        target_scales=track_scales,
                        min_confidence=0.72,
                        allow_partial=True,
                    )
                    if any(abs(gx - sx) > 8 or abs(gy - sy) > 8 for _, gx, gy, _, _ in g_probe):
                        static_ok = False
                        break
        else:
            static_ok = False
    else:
        static_ok = False

    if static_ok and static_xs:
        med_x = int(round(np.median(static_xs)))
        med_y = int(round(np.median(static_ys)))
        mean_sc = float(np.mean(static_scores))
        return [(mean_sc, med_x, med_y, stw, sth)] * n, True

    # Dynamic tracking: follow moving, bouncing, shrinking, or frame-by-frame jumping symbols
    tracks = [None] * n
    prev_box = None
    miss_streak = 0
    known_scales = list(seed_scales[:3])
    full_rescue_budget = 8

    for t in range(n):
        hit = None
        if prev_box is not None:
            _, px, py, ptw, pth = prev_box
            lpad = max(28, int(round(max(ptw, pth) * 1.8)))
            lbox = (max(0, px - lpad), max(0, py - lpad), min(w, px + ptw + lpad), min(h, py + pth + lpad))
            cur_s = ptw / float(TEMPLATE_GRAY.shape[1])
            lscales = [cur_s * 0.93, cur_s, cur_s * 1.07]
            local_hits = detect_sparkles(
                frames[t],
                roi_box=lbox,
                target_scales=lscales,
                min_confidence=0.68,
                allow_partial=True,
            )
            if local_hits:
                hit = local_hits[0]

        if hit is None:
            # Global re-acquisition at accumulated known scales (catches teleports/jumps anywhere on frame)
            global_hits = detect_sparkles(
                frames[t],
                full_frame=True,
                target_scales=track_scales,
                min_confidence=0.70,
                allow_partial=True,
            )
            if global_hits:
                hit = global_hits[0]

        if hit is None and full_rescue_budget > 0 and (miss_streak == 0 or miss_streak % 8 == 0):
            # Full-pyramid fallback if watermark resized substantially mid-video
            full_rescue_budget -= 1
            full_hits = detect_sparkles(
                frames[t],
                full_frame=True,
                min_confidence=0.74,
                allow_partial=True,
            )
            if full_hits:
                hit = full_hits[0]
                new_s = hit[3] / float(TEMPLATE_GRAY.shape[1])
                if all(abs(new_s - ks) / max(0.1, ks) > 0.08 for ks in known_scales):
                    known_scales.append(new_s)
                    known_scales = known_scales[-6:]
                    track_scales = []
                    for ks in known_scales:
                        for mul in (0.92, 1.0, 1.08):
                            track_scales.append(ks * mul)

        if hit is not None:
            tracks[t] = hit
            prev_box = hit
            miss_streak = 0
        else:
            miss_streak += 1

    # Bridge brief 1-3 frame occlusions along continuous trajectories
    last_good = None
    for t in range(n):
        if tracks[t] is not None:
            if last_good is not None and 1 <= (t - last_good - 1) <= 3:
                g0 = tracks[last_good]
                g1 = tracks[t]
                dist = np.hypot(g1[1] - g0[1], g1[2] - g0[2])
                if dist <= max(g0[3], g1[3]) * 1.6:
                    span = t - last_good
                    for k in range(last_good + 1, t):
                        frac = (k - last_good) / float(span)
                        tracks[k] = (
                            0.72,
                            int(round(g0[1] + frac * (g1[1] - g0[1]))),
                            int(round(g0[2] + frac * (g1[2] - g0[2]))),
                            int(round(g0[3] + frac * (g1[3] - g0[3]))),
                            int(round(g0[4] + frac * (g1[4] - g0[4]))),
                        )
            last_good = t

    return tracks, False


def _calibrate_box_patch_geometry(frame_shape, x, y, tw, th, pad=16):
    """Build clipped coordinates, context patch bounds, and aligned star masks."""
    h, w = frame_shape[:2]
    clipped = _extract_clipped_box(h, w, x, y, tw, th)
    if clipped is None:
        return None
    ix1, iy1, ix2, iy2, tx1, ty1, tx2, ty2 = clipped

    sr_full, core_full, tight_full = build_star_masks(tw, th)
    sr = sr_full[ty1:ty2, tx1:tx2]
    core = core_full[ty1:ty2, tx1:tx2]
    tight = tight_full[ty1:ty2, tx1:tx2]

    px1, py1 = max(0, ix1 - pad), max(0, iy1 - pad)
    px2, py2 = min(w, ix2 + pad), min(h, iy2 + pad)
    pw, ph = px2 - px1, py2 - py1

    sr_p = np.zeros((ph, pw), dtype=np.float32)
    core_p = np.zeros((ph, pw), dtype=np.uint8)
    tight_p = np.zeros((ph, pw), dtype=np.uint8)
    oy, ox = iy1 - py1, ix1 - px1
    cw, ch = ix2 - ix1, iy2 - iy1
    sr_p[oy:oy + ch, ox:ox + cw] = sr
    core_p[oy:oy + ch, ox:ox + cw] = core
    tight_p[oy:oy + ch, ox:ox + cw] = tight

    rim_erode_k = 3 if min(tw, th) < 70 else 5
    inpaint_r = 2 if min(tw, th) < 120 else 3
    inner_core_p = cv2.erode(
        core_p,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_erode_k, rim_erode_k)),
    ) > 0
    if not inner_core_p.any():
        inner_core_p = core_p > 0

    support_p = tight_p > 0
    out_m_p = ~support_p
    rim_p = (support_p & (~inner_core_p)).astype(np.uint8) * 255
    bg_cache = prepare_bg_cache(sr_p.shape, out_m_p)

    return {
        "ix1": ix1,
        "iy1": iy1,
        "ix2": ix2,
        "iy2": iy2,
        "px1": px1,
        "py1": py1,
        "px2": px2,
        "py2": py2,
        "sr_p": sr_p,
        "core_p": core_p,
        "tight_p": tight_p,
        "inner_core_p": inner_core_p,
        "support_p": support_p,
        "out_m_p": out_m_p,
        "rim_p": rim_p,
        "inpaint_r": inpaint_r,
        "bg_cache": bg_cache,
    }


def _unblend_frame_with_geom(frame, geom, alpha_est, w_color, use_inpaint_only):
    """Apply Stage 1 3-channel BGR unblending, gradient DC stabilization, and NS rim inpainting."""
    px1, py1, px2, py2 = geom["px1"], geom["py1"], geom["px2"], geom["py2"]
    patch = frame[py1:py2, px1:px2]
    patch_f = patch.astype(np.float32)

    out_m_p = geom["out_m_p"]
    bg_pred, bg_res = estimate_smooth_background(patch_f, out_m_p, bg_cache=geom.get("bg_cache"))

    core_mask = geom["core_p"] > 0
    inner_core = geom["inner_core_p"]
    support_p = geom["support_p"]
    inpaint_r = geom["inpaint_r"]

    if use_inpaint_only:
        ub = np.where(support_p[:, :, None], bg_pred, patch_f).astype(np.uint8)
        inpaint_mask = geom["rim_p"] if bg_res < 6.5 else geom["tight_p"]
        return cv2.inpaint(ub, inpaint_mask, inpaint_r, cv2.INPAINT_NS)

    # Mask out foreground occlusions so they are not over-unblended
    expected_delta = alpha_est * (w_color[None, None, :] - bg_pred)
    exp_norm = np.linalg.norm(expected_delta, axis=2)
    obs_diff = patch_f - bg_pred
    obs_norm = np.linalg.norm(obs_diff, axis=2)
    dot_align = np.sum(obs_diff * expected_delta, axis=2)
    occluded = (exp_norm > 8.0) & (
        (dot_align < -0.25 * exp_norm * np.maximum(obs_norm, 1.0))
        | (obs_norm > np.maximum(65.0, 3.0 * exp_norm))
    )

    a_map = np.where(core_mask & (~occluded), alpha_est, 0.0).astype(np.float32)
    ub_f = np.clip(
        (patch_f - a_map[:, :, None] * w_color[None, None, :]) / np.maximum(0.25, 1.0 - a_map[:, :, None]),
        0.0,
        255.0,
    )

    valid_inner = inner_core & (~occluded)
    if bg_res < 6.5 and valid_inner.any():
        for c in range(3):
            dc = float(np.median(bg_pred[valid_inner, c] - ub_f[valid_inner, c]))
            ub_f[valid_inner, c] = np.clip(ub_f[valid_inner, c] + dc, 0.0, 255.0)

    rim = geom["rim_p"]
    if occluded.any():
        rim = np.where(occluded, 0, rim).astype(np.uint8)
    ycrcb = cv2.cvtColor(ub_f.astype(np.uint8), cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.inpaint(ycrcb[:, :, 0], rim, inpaint_r, cv2.INPAINT_NS)
    rim_c = cv2.dilate(rim, np.ones((3, 3), np.uint8))
    if occluded.any():
        rim_c = np.where(occluded, 0, rim_c).astype(np.uint8)
    ycrcb[:, :, 1] = cv2.inpaint(ycrcb[:, :, 1], rim_c, inpaint_r + 1, cv2.INPAINT_TELEA)
    ycrcb[:, :, 2] = cv2.inpaint(ycrcb[:, :, 2], rim_c, inpaint_r + 1, cv2.INPAINT_TELEA)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def apply_alpha_unblending(frames, tracks, progress_cb=None):
    """Stage 1: Universal multi-color BGR unblending + gradient stabilization + NS rim repair."""
    n = len(frames)
    h, w = frames[0].shape[:2]

    # Sample detected frames to check if watermark color/alpha is static across video or dynamic per-frame
    det_indices = [i for i, b in enumerate(tracks) if b is not None]
    sample_step = max(1, len(det_indices) // 36)
    sampled_alphas = []
    sampled_colors = []
    sampled_inpaint_flags = []

    geom_cache = {}
    for idx in det_indices[::sample_step]:
        _, x, y, tw, th = tracks[idx]
        geom = _calibrate_box_patch_geometry((h, w), x, y, tw, th, pad=16)
        if geom is None:
            continue
        geom_cache[idx] = geom
        patch_f = frames[idx][geom["py1"]:geom["py2"], geom["px1"]:geom["px2"]].astype(np.float32)
        bg_pred, _ = estimate_smooth_background(patch_f, geom["out_m_p"], bg_cache=geom.get("bg_cache"))
        al, wc, inpaint_only = estimate_color_and_alpha(patch_f, geom["sr_p"], geom["out_m_p"], bg_pred)
        sampled_alphas.append(al)
        sampled_colors.append(wc)
        sampled_inpaint_flags.append(inpaint_only)

    use_global_color = False
    global_alpha = 0.30
    global_color = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    global_inpaint_only = False

    if sampled_colors:
        color_arr = np.array(sampled_colors, dtype=np.float32)
        if len(sampled_colors) >= 3 and float(np.max(np.std(color_arr, axis=0))) < 22.0:
            use_global_color = True
            global_alpha = float(np.median(sampled_alphas))
            global_color = np.median(color_arr, axis=0).astype(np.float32)
            global_inpaint_only = bool(sum(sampled_inpaint_flags) > len(sampled_inpaint_flags) // 2)

    cleaned = []
    per_frame_geoms = [None] * n
    static_geom = None
    static_key = None

    for idx, frame in enumerate(frames):
        fc = frame.copy()
        box = tracks[idx]
        if box is not None:
            _, x, y, tw, th = box
            key = (x, y, tw, th)
            if key == static_key and static_geom is not None:
                geom = static_geom
            else:
                geom = geom_cache.get(idx) or _calibrate_box_patch_geometry((h, w), x, y, tw, th, pad=16)
                static_key = key
                static_geom = geom

            if geom is not None:
                per_frame_geoms[idx] = geom
                if use_global_color:
                    al, wc, inp_only = global_alpha, global_color, global_inpaint_only
                else:
                    pf = fc[geom["py1"]:geom["py2"], geom["px1"]:geom["px2"]].astype(np.float32)
                    bg_p, _ = estimate_smooth_background(pf, geom["out_m_p"], bg_cache=geom.get("bg_cache"))
                    al, wc, inp_only = estimate_color_and_alpha(pf, geom["sr_p"], geom["out_m_p"], bg_p)

                fc[geom["py1"]:geom["py2"], geom["px1"]:geom["px2"]] = _unblend_frame_with_geom(
                    fc,
                    geom,
                    al,
                    wc,
                    inp_only,
                )

        cleaned.append(fc)
        if progress_cb:
            progress_cb("Unblending watermark", idx + 1, n)

    # Empirical multi-scale de-ringing for static watermarks over moving backgrounds (cancels H.264 Gibbs rim traces)
    if static_geom is not None and n >= 24 and all(g is static_geom for g in per_frame_geoms):
        px1, py1, px2, py2 = static_geom["px1"], static_geom["py1"], static_geom["px2"], static_geom["py2"]
        s1_arr = np.array([f[py1:py2, px1:px2] for f in cleaned], dtype=np.float32)
        step_m = max(1, n // 48)
        sub = s1_arr[::step_m]
        t_std_map = np.mean(sub.std(axis=0), axis=2)
        moving_ratio = float((t_std_map[static_geom["support_p"]] >= 4.5).mean()) if static_geom["support_p"].any() else 0.0
        if moving_ratio >= 0.45:
            halo_band = cv2.dilate(static_geom["tight_p"], np.ones((7, 7), np.uint8)) > 0
            # Gate per-pixel by local motion so static card/overlay borders (e.g. 006f) are never faded
            soft_band = cv2.GaussianBlur((halo_band & (t_std_map >= 4.0)).astype(np.float32), (5, 5), 1.0)[:, :, None]
            hp0 = np.median([u - cv2.GaussianBlur(u, (5, 5), 1.0) for u in sub], axis=0)
            sub_a = np.clip(sub - np.clip(hp0, -22.0, 22.0)[None] * soft_band, 0.0, 255.0)
            hp1 = np.median([u - cv2.GaussianBlur(u, (17, 17), 5.0) for u in sub_a], axis=0)
            total_corr = (
                np.clip(hp0, -22.0, 22.0) + np.clip(hp1, -14.0, 14.0)
            ) * soft_band
            if float(np.max(np.abs(total_corr))) >= 0.5:
                for idx in range(n):
                    cleaned[idx][py1:py2, px1:px2] = np.clip(
                        cleaned[idx][py1:py2, px1:px2].astype(np.float32) - total_corr,
                        0.0,
                        255.0,
                    ).astype(np.uint8)

    return cleaned, per_frame_geoms


def warp_and_color_match(tgt_roi, tgt_gray, patch_src, patch_src_g, valid_roi):
    """Sub-pixel translation-only ECC align donor patch to target ROI and match uniform borders."""
    rh, rw = tgt_roi.shape[:2]
    warp_m = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp_m = cv2.findTransformECC(
            tgt_gray,
            patch_src_g,
            warp_m,
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-3),
            valid_roi,
        )
        if abs(warp_m[0, 2]) > 6.0 or abs(warp_m[1, 2]) > 6.0:
            aligned = patch_src.copy()
        else:
            aligned = cv2.warpAffine(
                patch_src,
                warp_m,
                (rw, rh),
                flags=cv2.INTER_LANCZOS4 + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
    except Exception:
        aligned = patch_src.copy()

    border = valid_roi > 0
    if border.any() and tgt_gray[border].std() < 18.0:
        for c in range(3):
            diff = np.mean(tgt_roi[:, :, c][border]) - np.mean(aligned[:, :, c][border])
            aligned[:, :, c] = np.clip(aligned[:, :, c].astype(np.float32) + diff, 0, 255).astype(np.uint8)
    return aligned


def _apply_harmonic_border_match(tgt_roi, tgt_gray, avg, border):
    """Smoothly propagate local perimeter color/lighting bias from valid border into donor patch."""
    if not border.any():
        return avg
    return np.clip(
        apply_harmonic_border_match(tgt_roi, avg, ~border, tgt_gray=tgt_gray, kernel_size=41),
        0.0,
        255.0,
    ).astype(np.uint8)


def _blend_aligned_donors(
    t,
    tgt_roi,
    tgt_gray,
    donor_frames,
    donor_grays,
    offsets,
    valid_roi,
    border,
    inside,
    soft_alpha,
    rx1,
    ry1,
    rx2,
    ry2,
    verify_border=None,
    exclude_bounds=None,
    donor_exclude_boxes=None,
    eligible_mask=None,
    search_pad=200,
    min_score=0.90,
    early_score=0.95,
    max_mae=4.8,
    max_mae_in=9.0,
    min_lap_ratio=0.58,
    allow_static_in_relax=False,
):
    """Find best temporally shifted/neighbor donor patches and blend into target ROI."""
    n = len(donor_frames)
    h, w = donor_frames[0].shape[:2]
    rh, rw = tgt_roi.shape[:2]
    chk_border = verify_border if verify_border is not None else border
    if (valid_roi > 0).sum() < 80 or not inside.any() or not chk_border.any():
        return None
    sx1, sx2 = max(0, rx1 - search_pad), min(w, rx2 + search_pad)
    sy1, sy2 = max(0, ry1 - search_pad), min(h, ry2 + search_pad)
    if sx2 - sx1 < rw or sy2 - sy1 < rh:
        return None

    border_std = float(tgt_gray[border].std())
    low_var = border_std < 10.0
    method = cv2.TM_SQDIFF_NORMED if low_var else cv2.TM_CCOEFF_NORMED

    cands = []
    for d in offsets:
        for r in (t + d, t - d):
            if not (0 <= r < n):
                continue
            if eligible_mask is not None and not eligible_mask[r]:
                continue

            res = cv2.matchTemplate(
                donor_grays[r][sy1:sy2, sx1:sx2],
                tgt_gray,
                method,
                mask=valid_roi,
            )

            ex = donor_exclude_boxes[r] if (donor_exclude_boxes is not None and r < len(donor_exclude_boxes)) else exclude_bounds
            if ex is not None:
                wx1, wy1, wx2, wy2 = ex[0], ex[1], ex[2], ex[3]
                ox1, oy1, ox2, oy2 = (ex[4], ex[5], ex[6], ex[7]) if len(ex) >= 8 else (0, 0, rw, rh)
                bx1 = max(0, (wx1 - 4 - ox2) - sx1)
                bx2 = min(res.shape[1], (wx2 + 4 - ox1) - sx1 + 1)
                by1 = max(0, (wy1 - 4 - oy2) - sy1)
                by2 = min(res.shape[0], (wy2 + 4 - oy1) - sy1 + 1)
                if bx1 < bx2 and by1 < by2:
                    res[by1:by2, bx1:bx2] = 1.0 if low_var else -1.0

            if low_var:
                min_val, _, loc, _ = cv2.minMaxLoc(res)
                sc = 1.0 - min_val
            else:
                _, sc, _, loc = cv2.minMaxLoc(res)
            if np.isfinite(sc) and sc >= min_score:
                cands.append((sc, r, sx1 + loc[0], sy1 + loc[1]))
        if len([c for c in cands if c[0] >= early_score]) >= 2:
            break

    if not cands:
        return None

    cands.sort(key=lambda item: item[0], reverse=True)
    tgt_blap = float(cv2.Laplacian(tgt_gray, cv2.CV_32F)[chk_border].var())
    chk_std = float(tgt_gray[chk_border].std())
    if chk_std < 12.0:
        eff_max_mae = max(2.2, min(max_mae, 1.8 + chk_std * 0.22))
    else:
        eff_max_mae = max_mae + min(1.5, max(0.0, chk_std - 18.0) * 0.08)

    good_aligned = []
    for sc, r, sx, sy in cands[:3]:
        al = warp_and_color_match(
            tgt_roi,
            tgt_gray,
            donor_frames[r][sy:sy + rh, sx:sx + rw],
            donor_grays[r][sy:sy + rh, sx:sx + rw],
            valid_roi,
        )
        # Always verify FULL perimeter border + immediate ring (prevents wrong bezel or dark cloth shadows)
        mae = float(np.mean(np.abs(al.astype(np.float32) - tgt_roi.astype(np.float32))[chk_border]))
        mae_in = float(np.mean(np.abs(al.astype(np.float32) - tgt_roi.astype(np.float32))[inside]))
        al_blap = float(cv2.Laplacian(cv2.cvtColor(al, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[chk_border].var())
        lap_ok = (tgt_blap < 20.0) or (al_blap >= tgt_blap * min_lap_ratio)
        eff_max_in = max(max_mae_in, 12.0) if (allow_static_in_relax and sc >= 0.96 and mae < 3.6) else max_mae_in
        if mae < eff_max_mae and mae_in < eff_max_in and lap_ok:
            good_aligned.append((sc, al))

    if not good_aligned:
        return None

    best_sc, best_al = good_aligned[0]
    if best_sc >= 0.945:
        avg = best_al
    else:
        acc = best_al.astype(np.float32) * max(0.1, best_sc ** 4)
        wsum = max(0.1, best_sc ** 4)
        for sc, al in good_aligned[1:]:
            if float(np.mean(np.abs(al.astype(np.float32) - best_al.astype(np.float32))[inside])) < 4.5:
                wt = max(0.1, sc ** 4)
                acc += al.astype(np.float32) * wt
                wsum += wt
        avg = (acc / wsum).astype(np.uint8)

    avg = _apply_harmonic_border_match(tgt_roi, tgt_gray, avg, chk_border)
    if not _donor_patch_clean(tgt_roi, tgt_gray, avg, inside, chk_border):
        return None

    return (
        avg.astype(np.float32) * soft_alpha
        + tgt_roi.astype(np.float32) * (1.0 - soft_alpha)
    ).astype(np.uint8)


def _donor_patch_clean(tgt_roi, tgt_gray, candidate_u8, hole_mask, border_mask, strict=False):
    """Verify immediate border alignment and reject dark/bright craters on uniform regions."""
    ring_near = (cv2.dilate(hole_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (~hole_mask) & border_mask
    if int(ring_near.sum()) < 30:
        return True
    diff = candidate_u8.astype(np.float32) - tgt_roi.astype(np.float32)
    near_mae = float(np.mean(np.abs(diff)[ring_near]))
    near_bias = float(np.max(np.abs(np.mean(diff[ring_near], axis=0))))
    near_std = float(tgt_gray[ring_near].std())
    mae_cap = max(1.9, min(2.8 if strict else 3.8, 1.5 + near_std * 0.16))
    bias_cap = 1.1 if strict else 1.6
    if near_mae > mae_cap or near_bias > bias_cap:
        return False
    if near_std < 8.0 and hole_mask.any():
        crater_diff = float(np.max(np.abs(
            np.mean(candidate_u8[hole_mask].astype(np.float32), axis=0)
            - np.mean(candidate_u8[ring_near].astype(np.float32), axis=0)
        )))
        if crater_diff > max(1.8, near_std * 0.9):
            return False
    return True


def _bilinear_flow_vec(fl, cx_pts, cy_pts):
    x0 = np.clip(np.floor(cx_pts).astype(np.int32), 0, fl.shape[1] - 2)
    y0 = np.clip(np.floor(cy_pts).astype(np.int32), 0, fl.shape[0] - 2)
    fx = cx_pts - x0
    fy = cy_pts - y0
    v = (
        fl[y0, x0] * (1.0 - fx)[:, None] * (1.0 - fy)[:, None]
        + fl[y0, x0 + 1] * fx[:, None] * (1.0 - fy)[:, None]
        + fl[y0 + 1, x0] * (1.0 - fx)[:, None] * fy[:, None]
        + fl[y0 + 1, x0 + 1] * fx[:, None] * fy[:, None]
    )
    return v[:, 0], v[:, 1]


def _bicubic_gather(src_patch, sx_pts, sy_pts):
    sx_min = max(0, int(np.floor(float(sx_pts.min()))) - 2)
    sy_min = max(0, int(np.floor(float(sy_pts.min()))) - 2)
    sx_max = min(src_patch.shape[1], int(np.ceil(float(sx_pts.max()))) + 3)
    sy_max = min(src_patch.shape[0], int(np.ceil(float(sy_pts.max()))) + 3)
    sub = src_patch[sy_min:sy_max, sx_min:sx_max]
    mx = (sx_pts - sx_min).astype(np.float32)[None, :]
    my = (sy_pts - sy_min).astype(np.float32)[None, :]
    return cv2.remap(sub, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[0].astype(np.float32)


def _flow_propagate_missing_frames(
    raw_frames,
    stage1,
    grays,
    result_frames,
    per_frame_geoms,
    clean_done,
    has_static_frame=False,
    max_steps=26,
    progress_cb=None,
):
    """Fill frames missed by rigid Stage 2 via 1-by-1 bidirectional DIS flow & return cached flow state."""
    n = len(stage1)
    if n < 6:
        return None

    miss_indices = [t for t in range(n) if not clean_done[t] and per_frame_geoms[t] is not None]
    if not miss_indices:
        return None

    h, w = stage1[0].shape[:2]
    bx1 = min(per_frame_geoms[t]["ix1"] for t in miss_indices)
    by1 = min(per_frame_geoms[t]["iy1"] for t in miss_indices)
    bx2 = max(per_frame_geoms[t]["ix2"] for t in miss_indices)
    by2 = max(per_frame_geoms[t]["iy2"] for t in miss_indices)

    # Local ROI optimization works when watermark stays within a bounded zone across missed frames
    if (bx2 - bx1) > 260 or (by2 - by1) > 260:
        return None

    pad_roi = 160
    rx1, ry1 = max(0, bx1 - pad_roi), max(0, by1 - pad_roi)
    rx2, ry2 = min(w, bx2 + pad_roi), min(h, by2 + pad_roi)
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 64 or rh < 64:
        return None

    geom_cache_masks = {}
    safe_excl_frames = [None] * n
    fill_frames = [None] * n
    for t in range(n):
        gt = per_frame_geoms[t]
        if gt is None:
            continue
        key = (gt["ix1"], gt["iy1"], gt["ix2"], gt["iy2"])
        if key not in geom_cache_masks:
            tight_roi = np.zeros((rh, rw), dtype=np.uint8)
            gx1, gy1 = max(rx1, gt["px1"]), max(ry1, gt["py1"])
            gx2, gy2 = min(rx2, gt["px2"]), min(ry2, gt["py2"])
            if gx2 > gx1 and gy2 > gy1:
                tight_roi[gy1 - ry1:gy2 - ry1, gx1 - rx1:gx2 - rx1] = gt["tight_p"][
                    gy1 - gt["py1"]:gy2 - gt["py1"],
                    gx1 - gt["px1"]:gx2 - gt["px1"],
                ]
            fk = 5 if has_static_frame else compute_ai_dilation_k(gt["ix2"] - gt["ix1"], gt["iy2"] - gt["iy1"])
            fill_m = cv2.dilate(tight_roi, np.ones((fk, fk), np.uint8)) > 0
            safe_m = cv2.dilate(tight_roi, np.ones((11, 11), np.uint8)) > 0
            geom_cache_masks[key] = (fill_m, safe_m)
        fill_frames[t], safe_excl_frames[t] = geom_cache_masks[key]

    need_fwd = np.zeros(max(0, n - 1), dtype=bool)
    need_bwd = np.zeros(n, dtype=bool)
    for t in miss_indices:
        for k in range(max_steps):
            if t + k < n - 1:
                need_fwd[t + k] = True
            if t - k >= 1:
                need_bwd[t - k] = True

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    roi_grays = [np.ascontiguousarray(grays[t][ry1:ry2, rx1:rx2]) for t in range(n)]
    initial_clean = clean_done.copy()

    def _compute_clean_flow(idx_a, idx_b, safe_a):
        fl = dis.calc(roi_grays[idx_a], roi_grays[idx_b], None)
        if not has_static_frame and safe_a is not None and safe_a.any():
            # Diffuse untouched border flow into watermark hole so Stage-1 residual never pulls flow toward zero
            w_val = (~safe_a).astype(np.float32)
            num = cv2.GaussianBlur(fl * w_val[:, :, None], (65, 65), 20.0)
            den = np.maximum(1e-4, cv2.GaussianBlur(w_val, (65, 65), 20.0))[:, :, None]
            fl = np.where(safe_a[:, :, None], num / den, fl).astype(np.float32)
        return fl

    fwd_flows = [None] * n
    bwd_flows = [None] * n
    for idx in range(n - 1):
        if need_fwd[idx]:
            fwd_flows[idx] = _compute_clean_flow(idx, idx + 1, safe_excl_frames[idx])
    for idx in range(1, n):
        if need_bwd[idx]:
            bwd_flows[idx] = _compute_clean_flow(idx, idx - 1, safe_excl_frames[idx])

    total_miss = len(miss_indices)
    for m_i, t in enumerate(miss_indices):
        gt = per_frame_geoms[t]
        fill_m_roi = fill_frames[t]
        if fill_m_roi is None or not fill_m_roi.any():
            continue

        wx1, wy1, wx2, wy2 = gt["ix1"], gt["iy1"], gt["ix2"], gt["iy2"]
        hx1, hy1 = max(0, (wx1 - 24) - rx1), max(0, (wy1 - 24) - ry1)
        hx2, hy2 = min(rw, (wx2 + 24) - rx1), min(rh, (wy2 + 24) - ry1)
        hw, hh = hx2 - hx1, hy2 - hy1
        if hw < 10 or hh < 10:
            continue

        hole_patch_m = fill_m_roi[hy1:hy2, hx1:hx2]
        if has_static_frame:
            t_win = roi_grays[max(0, t - 4):min(n, t + 5)]
            if len(t_win) >= 4:
                local_motion = np.array([g[hy1:hy2, hx1:hx2].astype(np.float32) for g in t_win]).std(axis=0)
                moving_ok = local_motion >= 2.0
            else:
                moving_ok = np.ones((hh, hw), dtype=bool)
            hole_patch_m = hole_patch_m & moving_ok

        if int(hole_patch_m.sum()) < 20:
            continue

        border_patch_m = ~fill_m_roi[hy1:hy2, hx1:hx2]
        if int(border_patch_m.sum()) < 40:
            continue

        tgt_roi = result_frames[t][ry1 + hy1:ry1 + hy2, rx1 + hx1:rx1 + hx2]
        tgt_gray = roi_grays[t][hy1:hy2, hx1:hx2]
        yy_h, xx_h = np.mgrid[hy1:hy2, hx1:hx2].astype(np.float32)

        def _trace_dir(step_delta, flows_list):
            cx = xx_h.copy()
            cy = yy_h.copy()
            found = np.zeros((hh, hw), dtype=bool)
            best_r = np.full((hh, hw), -1, dtype=np.int32)
            best_sx = np.zeros((hh, hw), dtype=np.float32)
            best_sy = np.zeros((hh, hw), dtype=np.float32)
            best_dist = np.full((hh, hw), 999.0, dtype=np.float32)

            for k in range(1, max_steps + 1):
                prev_t = t + (k - 1) * step_delta
                cur_t = t + k * step_delta
                if cur_t < 0 or cur_t >= n or prev_t < 0 or prev_t >= n:
                    break
                fl = flows_list[prev_t]
                if fl is None:
                    break
                py_i, px_i = np.where(~found)
                if len(py_i) == 0:
                    break
                ux, uy = _bilinear_flow_vec(fl, cx[py_i, px_i], cy[py_i, px_i])
                nx = cx[py_i, px_i] + ux
                ny = cy[py_i, px_i] + uy
                cx[py_i, px_i] = nx
                cy[py_i, px_i] = ny

                in_b = (nx >= 2.0) & (nx < rw - 3.0) & (ny >= 2.0) & (ny < rh - 3.0)
                ix = np.clip(np.round(nx).astype(np.int32), 0, rw - 1)
                iy = np.clip(np.round(ny).astype(np.int32), 0, rh - 1)
                excl_r = safe_excl_frames[cur_t]
                # Only use Stage-2 verified donors or raw untouched pixels outside watermark safe zone (never chain flow->flow)
                clean_here = in_b & (initial_clean[cur_t] or (excl_r is None or (~excl_r[iy, ix])))
                if clean_here.any():
                    gy_c, gx_c = py_i[clean_here], px_i[clean_here]
                    found[gy_c, gx_c] = True
                    best_r[gy_c, gx_c] = cur_t
                    best_sx[gy_c, gx_c] = nx[clean_here]
                    best_sy[gy_c, gx_c] = ny[clean_here]
                    best_dist[gy_c, gx_c] = float(k)

            cand_rgb = np.zeros((hh, hw, 3), dtype=np.float32)
            for r_val in np.unique(best_r):
                if r_val < 0:
                    continue
                my, mx = np.where(best_r == r_val)
                src_base = result_frames[int(r_val)] if initial_clean[int(r_val)] else raw_frames[int(r_val)]
                cand_rgb[my, mx] = _bicubic_gather(src_base[ry1:ry2, rx1:rx2], best_sx[my, mx], best_sy[my, mx])
            return cand_rgb, best_dist, found

        f_rgb, f_dist, f_ok = _trace_dir(+1, fwd_flows)
        b_rgb, b_dist, b_ok = _trace_dir(-1, bwd_flows)
        both = f_ok | b_ok
        covered_hole = both & hole_patch_m
        fill_frac = float(covered_hole.sum()) / float(max(1, hole_patch_m.sum()))

        # Never accept half-filled flow holes that leave Stage-1 rim shadows behind
        if fill_frac < 0.96:
            if progress_cb:
                progress_cb("Flow propagation", m_i + 1, total_miss)
            continue

        # Allow extended one-way start/end flows ONLY when border agreement is ultra-tight
        both_hole = f_ok & b_ok & hole_patch_m
        one_way = (both & (~(f_ok & b_ok))) & hole_patch_m
        max_unidir = float(np.max(np.where(one_way, np.minimum(f_dist, b_dist), 0.0))) if one_way.any() else 0.0
        strict_unidir = max_unidir > 12.0

        valid_b = border_patch_m & both
        if int(valid_b.sum()) < 30:
            if progress_cb:
                progress_cb("Flow propagation", m_i + 1, total_miss)
            continue

        # Smooth distance weighting heavily favors short 1-5 hop clean side while avoiding abrupt jumps
        wf = np.where(f_ok, 1.0 / np.maximum(1.0, f_dist) ** 2.5, 0.0)[:, :, None]
        wb = np.where(b_ok, 1.0 / np.maximum(1.0, b_dist) ** 2.5, 0.0)[:, :, None]
        wsum = wf + wb
        merged = np.where(
            wsum > 1e-6,
            (f_rgb * wf + b_rgb * wb) / np.maximum(1e-6, wsum),
            tgt_roi.astype(np.float32),
        )
        merged_u8 = np.clip(merged, 0, 255).astype(np.uint8)

        merged_u8 = _apply_harmonic_border_match(tgt_roi, tgt_gray, merged_u8, valid_b)
        b_diff = merged_u8.astype(np.float32) - tgt_roi.astype(np.float32)
        b_mae = float(np.mean(np.abs(b_diff)[valid_b]))
        valid_b_std = float(tgt_gray[valid_b].std())
        near_ok = _donor_patch_clean(tgt_roi, tgt_gray, merged_u8, covered_hole, valid_b, strict=strict_unidir)
        tgt_lap = float(cv2.Laplacian(tgt_gray, cv2.CV_32F)[valid_b].var())
        m_lap = float(cv2.Laplacian(cv2.cvtColor(merged_u8, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[valid_b].var())
        lap_ok = (tgt_lap < 20.0) or (m_lap >= tgt_lap * (0.58 if strict_unidir else 0.52))
        base_allow = 2.5 if strict_unidir else (4.0 if has_static_frame else 4.6)
        max_allow_b = max(2.2, min(base_allow, 1.8 + valid_b_std * 0.22)) if valid_b_std < 12.0 else base_allow
        if b_mae <= max_allow_b and near_ok and lap_ok:
            # Inward smooth ramp strictly inside hole_patch_m (zero Stage-1 edge leakage)
            dist_in = cv2.distanceTransform(covered_hole.astype(np.uint8), cv2.DIST_L2, 3)
            soft_fill = np.clip(dist_in / 3.0, 0.0, 1.0)[:, :, None]
            result_frames[t][ry1 + hy1:ry1 + hy2, rx1 + hx1:rx1 + hx2] = np.clip(
                merged_u8.astype(np.float32) * soft_fill
                + tgt_roi.astype(np.float32) * (1.0 - soft_fill),
                0.0,
                255.0,
            ).astype(np.uint8)
            clean_done[t] = True

        if progress_cb:
            progress_cb("Flow propagation", m_i + 1, total_miss)

    return {
        "rx1": rx1,
        "ry1": ry1,
        "rx2": rx2,
        "ry2": ry2,
        "roi_grays": roi_grays,
        "fwd_flows": fwd_flows,
        "bwd_flows": bwd_flows,
    }


def _ai_fill_missing_frames(
    raw_frames,
    grays,
    result_frames,
    per_frame_geoms,
    clean_done,
    flow_state=None,
    progress_cb=None,
):
    """Stage 3: Temporal-consistent MI-GAN AI + short-range optical flow on remaining static/missed frames."""
    n = len(raw_frames)
    miss_indices = [t for t in range(n) if not clean_done[t] and per_frame_geoms[t] is not None]
    if not miss_indices or get_migan_net() is None:
        return

    h, w = raw_frames[0].shape[:2]
    total_miss = len(miss_indices)
    done_cnt = 0

    def _apply_ai_to_frame(t, gt):
        ix, iy, iw, ih = gt["ix1"], gt["iy1"], gt["ix2"] - gt["ix1"], gt["iy2"] - gt["iy1"]
        tight_box = gt["tight_p"][
            gt["iy1"] - gt["py1"]:gt["iy2"] - gt["py1"],
            gt["ix1"] - gt["px1"]:gt["ix2"] - gt["px1"],
        ]
        ai_res = inpaint_patch_ai(raw_frames[t], tight_box, (ix, iy, iw, ih), grain_seed=t)
        if ai_res is None:
            return None
        patch_u8, (fx1, fy1, fx2, fy2), m_outer = ai_res
        result_frames[t][fy1:fy2, fx1:fx2] = patch_u8
        clean_done[t] = True
        return fx1, fy1, fx2, fy2, m_outer

    # Split missed frames into contiguous same-scene runs so static bezels never mix across cuts
    segments = []
    cur_seg = [miss_indices[0]]
    for t in miss_indices[1:]:
        pt = cur_seg[-1]
        gp, gt = per_frame_geoms[pt], per_frame_geoms[t]
        move_dist = max(abs(gt["ix1"] - gp["ix1"]), abs(gt["iy1"] - gp["iy1"]))
        # Measure full border MAD between adjacent missed frames around box
        px1, py1 = max(0, gt["px1"]), max(0, gt["py1"])
        px2, py2 = min(w, gt["px2"]), min(h, gt["py2"])
        b_diff = float(np.mean(np.abs(
            raw_frames[t][py1:py2, px1:px2].astype(np.float32)
            - raw_frames[pt][py1:py2, px1:px2].astype(np.float32)
        )[gt["out_m_p"][py1 - gt["py1"]:py2 - gt["py1"], px1 - gt["px1"]:px2 - gt["px1"]]])) if gt["out_m_p"].any() else 0.0
        if (t - pt) <= 2 and move_dist <= 16 and b_diff < 14.0:
            cur_seg.append(t)
        else:
            segments.append(cur_seg)
            cur_seg = [t]
    segments.append(cur_seg)

    # Ensure optical flows cover AI missed segments (needed if Stage 2 Flow was skipped e.g. wide/mobile jump)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    bx1 = min(per_frame_geoms[t]["ix1"] for t in miss_indices)
    by1 = min(per_frame_geoms[t]["iy1"] for t in miss_indices)
    bx2 = max(per_frame_geoms[t]["ix2"] for t in miss_indices)
    by2 = max(per_frame_geoms[t]["iy2"] for t in miss_indices)
    can_flow_roi = (bx2 - bx1) <= 260 and (by2 - by1) <= 260

    if can_flow_roi:
        if flow_state is not None:
            rx1, ry1, rx2, ry2 = flow_state["rx1"], flow_state["ry1"], flow_state["rx2"], flow_state["ry2"]
            roi_grays = flow_state["roi_grays"]
            fwd_flows = flow_state["fwd_flows"]
            bwd_flows = flow_state["bwd_flows"]
        else:
            pad_roi = 160
            rx1, ry1 = max(0, bx1 - pad_roi), max(0, by1 - pad_roi)
            rx2, ry2 = min(w, bx2 + pad_roi), min(h, by2 + pad_roi)
            roi_grays = [np.ascontiguousarray(grays[t][ry1:ry2, rx1:rx2]) for t in range(n)]
            fwd_flows = [None] * n
            bwd_flows = [None] * n
        rw, rh = rx2 - rx1, ry2 - ry1
    else:
        rx1 = ry1 = rx2 = ry2 = rw = rh = 0
        roi_grays = fwd_flows = bwd_flows = None

    def _try_flow_from_anchors(t, gt, anchors_set, max_flow_steps, b_mae_cap, verify_clean=False):
        if not can_flow_roi or not anchors_set:
            return False
        ix, iy, iw, ih = gt["ix1"], gt["iy1"], gt["ix2"] - gt["ix1"], gt["iy2"] - gt["iy1"]
        dk = compute_ai_dilation_k(iw, ih)
        tight_box = gt["tight_p"][
            gt["iy1"] - gt["py1"]:gt["iy2"] - gt["py1"],
            gt["ix1"] - gt["px1"]:gt["ix2"] - gt["px1"],
        ]
        outer_box = cv2.dilate(
            cv2.dilate((tight_box > 0).astype(np.uint8) * 255, np.ones((dk, dk), np.uint8)),
            np.ones((5, 5), np.uint8),
        ) > 0
        hx1, hy1 = max(0, (ix - 36) - rx1), max(0, (iy - 36) - ry1)
        hx2, hy2 = min(rw, (ix + iw + 36) - rx1), min(rh, (iy + ih + 36) - ry1)
        hw, hh = hx2 - hx1, hy2 - hy1
        if hw < 10 or hh < 10:
            return False

        m_outer_z = np.zeros((hh, hw), dtype=bool)
        ox, oy = ix - (rx1 + hx1), iy - (ry1 + hy1)
        m_outer_z[oy:oy + ih, ox:ox + iw] = outer_box
        border_z = ~m_outer_z
        if int(border_z.sum()) < 30:
            return False

        for k in range(max_flow_steps):
            if t + k < n - 1 and fwd_flows[t + k] is None:
                fwd_flows[t + k] = dis.calc(roi_grays[t + k], roi_grays[t + k + 1], None)
            if t - k >= 1 and bwd_flows[t - k] is None:
                bwd_flows[t - k] = dis.calc(roi_grays[t - k], roi_grays[t - k - 1], None)

        yy_h, xx_h = np.mgrid[hy1:hy2, hx1:hx2].astype(np.float32)

        def _trace_to_anchor(step_delta, flows_list):
            cx, cy = xx_h.copy(), yy_h.copy()
            for step in range(1, max_flow_steps + 1):
                pt = t + (step - 1) * step_delta
                ct = t + step * step_delta
                if ct < 0 or ct >= n or pt < 0 or pt >= n or flows_list[pt] is None:
                    break
                fl = flows_list[pt]
                ux, uy = _bilinear_flow_vec(fl, cx.ravel(), cy.ravel())
                cx = cx + ux.reshape(hh, hw)
                cy = cy + uy.reshape(hh, hw)
                if ct in anchors_set:
                    if cx.min() >= 1.0 and cx.max() < rw - 2.0 and cy.min() >= 1.0 and cy.max() < rh - 2.0:
                        gathered = _bicubic_gather(
                            result_frames[ct][ry1:ry2, rx1:rx2],
                            cx.ravel(),
                            cy.ravel(),
                        ).reshape(hh, hw, 3)
                        return gathered, float(step)
                    break
            return None, 999.0

        l_rgb, l_d = _trace_to_anchor(-1, bwd_flows)
        r_rgb, r_d = _trace_to_anchor(+1, fwd_flows)
        if l_rgb is None and r_rgb is None:
            return False

        tgt_z = raw_frames[t][ry1 + hy1:ry1 + hy2, rx1 + hx1:rx1 + hx2]
        if l_rgb is not None and r_rgb is not None:
            wl, wr = 1.0 / (max(1.0, l_d) ** 2.0), 1.0 / (max(1.0, r_d) ** 2.0)
            comb = (l_rgb * wl + r_rgb * wr) / (wl + wr)
        else:
            comb = l_rgb if l_rgb is not None else r_rgb

        adj = apply_harmonic_border_match(tgt_z, comb, m_outer_z, kernel_size=35)
        adj_u8 = np.clip(adj, 0.0, 255.0).astype(np.uint8)
        b_mae = float(np.mean(np.abs(adj - tgt_z.astype(np.float32))[border_z]))
        if b_mae > b_mae_cap:
            return False
        if verify_clean:
            tgt_g_z = roi_grays[t][hy1:hy2, hx1:hx2]
            if not _donor_patch_clean(tgt_z, tgt_g_z, adj_u8, m_outer_z, border_z):
                return False
            tgt_lap = float(cv2.Laplacian(tgt_g_z, cv2.CV_32F)[border_z].var())
            m_lap = float(cv2.Laplacian(cv2.cvtColor(adj_u8, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[border_z].var())
            if tgt_lap >= 20.0 and m_lap < tgt_lap * 0.55:
                return False

        dist_in = cv2.distanceTransform(m_outer_z.astype(np.uint8), cv2.DIST_L2, 3)
        ramp = np.clip(dist_in / 3.0, 0.0, 1.0)[:, :, None]
        result_frames[t][ry1 + hy1:ry1 + hy2, rx1 + hx1:rx1 + hx2] = np.clip(
            adj * ramp + tgt_z.astype(np.float32) * (1.0 - ramp),
            0.0,
            255.0,
        ).astype(np.uint8)
        clean_done[t] = True
        return True

    for seg in segments:
        # First bridge short 1-4 frame gaps from adjacent verified real Stage-2 frames before running AI
        real_neighbors = set()
        if can_flow_roi:
            for nb, edge_t in ((seg[0] - 1, seg[0]), (seg[-1] + 1, seg[-1])):
                if 0 <= nb < n and clean_done[nb] and per_frame_geoms[nb] is not None:
                    ge = per_frame_geoms[edge_t]
                    if ge["out_m_p"].any():
                        nb_mad = float(np.mean(np.abs(
                            raw_frames[nb][ge["py1"]:ge["py2"], ge["px1"]:ge["px2"]].astype(np.float32)
                            - raw_frames[edge_t][ge["py1"]:ge["py2"], ge["px1"]:ge["px2"]].astype(np.float32)
                        )[ge["out_m_p"]]))
                        if nb_mad < 11.0:
                            real_neighbors.add(nb)

        if real_neighbors:
            for t in seg:
                near_nbr = min((abs(t - nb) for nb in real_neighbors), default=99)
                if near_nbr <= 4:
                    if _try_flow_from_anchors(t, per_frame_geoms[t], real_neighbors, 4, 4.8, verify_clean=True):
                        done_cnt += 1
                        if progress_cb:
                            progress_cb("AI texture repair", done_cnt, total_miss)

        seg = [t for t in seg if not clean_done[t]]
        if not seg:
            continue

        g_ref = per_frame_geoms[seg[len(seg) // 2]]
        # Check if background around box is static across the segment
        sx1, sy1, sx2, sy2 = g_ref["px1"], g_ref["py1"], g_ref["px2"], g_ref["py2"]
        out_m_ref = g_ref["out_m_p"]
        same_box = all(
            per_frame_geoms[t]["ix1"] == g_ref["ix1"]
            and per_frame_geoms[t]["iy1"] == g_ref["iy1"]
            and per_frame_geoms[t]["ix2"] == g_ref["ix2"]
            and per_frame_geoms[t]["iy2"] == g_ref["iy2"]
            for t in seg
        )
        max_bdiff = 0.0
        if same_box and len(seg) >= 2 and out_m_ref.any():
            ref_b = raw_frames[seg[0]][sy1:sy2, sx1:sx2].astype(np.float32)
            step_chk = max(1, len(seg) // 10)
            for t in seg[::step_chk] + [seg[-1]]:
                cur_b = raw_frames[t][sy1:sy2, sx1:sx2].astype(np.float32)
                max_bdiff = max(max_bdiff, float(np.mean(np.abs(cur_b - ref_b)[out_m_ref])))

        if same_box and len(seg) >= 2 and max_bdiff < 2.6:
            # True static zone: compute clean median frame on raw inputs & run AI ONCE (0 flicker!)
            pick_idx = seg[::max(1, len(seg) // 9)][:9]
            med_frame = raw_frames[seg[len(seg) // 2]].copy()
            crop_x1, crop_y1 = max(0, sx1 - 240), max(0, sy1 - 240)
            crop_x2, crop_y2 = min(w, sx2 + 240), min(h, sy2 + 240)
            med_roi = np.median(
                np.array([raw_frames[idx][crop_y1:crop_y2, crop_x1:crop_x2] for idx in pick_idx], dtype=np.float32),
                axis=0,
            ).astype(np.uint8)
            med_frame[crop_y1:crop_y2, crop_x1:crop_x2] = med_roi

            ix, iy = g_ref["ix1"], g_ref["iy1"]
            iw, ih = g_ref["ix2"] - ix, g_ref["iy2"] - iy
            tight_box = g_ref["tight_p"][
                g_ref["iy1"] - g_ref["py1"]:g_ref["iy2"] - g_ref["py1"],
                g_ref["ix1"] - g_ref["px1"]:g_ref["ix2"] - g_ref["px1"],
            ]
            ai_res = inpaint_patch_ai(med_frame, tight_box, (ix, iy, iw, ih), grain_seed=seg[0])
            if ai_res is not None:
                ai_static_patch, (fx1, fy1, fx2, fy2), m_outer = ai_res
                dist_in = cv2.distanceTransform(m_outer.astype(np.uint8), cv2.DIST_L2, 3)
                ramp = np.clip(dist_in / 3.0, 0.0, 1.0)[:, :, None]
                for t in seg:
                    tgt_z = raw_frames[t][fy1:fy2, fx1:fx2]
                    adj_ai = apply_harmonic_border_match(tgt_z, ai_static_patch, m_outer, kernel_size=35)
                    result_frames[t][fy1:fy2, fx1:fx2] = np.clip(
                        adj_ai * ramp + tgt_z.astype(np.float32) * (1.0 - ramp),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                    clean_done[t] = True
                    done_cnt += 1
                    if progress_cb:
                        progress_cb("AI texture repair", done_cnt, total_miss)
                continue

        # Changing / Moving / Transition segment: AI anchors every 6 frames + short flow sync
        stride = 6
        anchor_indices = list(seg[::stride])
        if seg[-1] not in anchor_indices:
            anchor_indices.append(seg[-1])

        last_anchor_info = None
        for a in anchor_indices:
            ga = per_frame_geoms[a]
            if last_anchor_info is not None:
                la_t, la_patch, (lfx1, lfy1, lfx2, lfy2), lm_out, lramp = last_anchor_info
                gla = per_frame_geoms[la_t]
                if (
                    ga["ix1"] == gla["ix1"] and ga["iy1"] == gla["iy1"]
                    and ga["ix2"] == gla["ix2"] and ga["iy2"] == gla["iy2"]
                    and not lm_out.all()
                ):
                    tgt_z = raw_frames[a][lfy1:lfy2, lfx1:lfx2]
                    prev_z = raw_frames[la_t][lfy1:lfy2, lfx1:lfx2]
                    b_diff = float(np.mean(np.abs(tgt_z.astype(np.float32) - prev_z.astype(np.float32))[~lm_out]))
                    if b_diff < 2.2:
                        adj = apply_harmonic_border_match(tgt_z, la_patch, lm_out, kernel_size=35)
                        result_frames[a][lfy1:lfy2, lfx1:lfx2] = np.clip(
                            adj * lramp + tgt_z.astype(np.float32) * (1.0 - lramp),
                            0.0,
                            255.0,
                        ).astype(np.uint8)
                        clean_done[a] = True
                        continue
            applied = _apply_ai_to_frame(a, ga)
            if applied is not None:
                fx1, fy1, fx2, fy2, m_out = applied
                dist_in = cv2.distanceTransform(m_out.astype(np.uint8), cv2.DIST_L2, 3)
                lramp = np.clip(dist_in / 3.0, 0.0, 1.0)[:, :, None]
                last_anchor_info = (a, result_frames[a][fy1:fy2, fx1:fx2].copy(), (fx1, fy1, fx2, fy2), m_out, lramp)

        valid_anchors = set(a for a in anchor_indices if clean_done[a]) | real_neighbors
        for t in seg:
            if not clean_done[t]:
                if not _try_flow_from_anchors(t, per_frame_geoms[t], valid_anchors, stride + 1, 7.2):
                    _apply_ai_to_frame(t, per_frame_geoms[t])
            done_cnt += 1
            if progress_cb:
                progress_cb("AI texture repair", done_cnt, total_miss)


def restore_video_frames(frames, tracks, is_static=True, mode="auto", progress_cb=None):
    """Stage 1 unblending + Stage 2 verified donor/flow + Stage 3 temporal MI-GAN AI."""
    stage1, per_frame_geoms = apply_alpha_unblending(frames, tracks, progress_cb=progress_cb)
    if mode == "inpaint" or not any(g is not None for g in per_frame_geoms):
        return stage1

    n = len(stage1)
    h, w = stage1[0].shape[:2]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in stage1]
    result_frames = [f.copy() for f in stage1]
    clean_done = np.zeros(n, dtype=bool)
    flow_state = None

    if is_static:
        g0 = next(g for g in per_frame_geoms if g is not None)
        wx1, wy1, wx2, wy2 = g0["ix1"], g0["iy1"], g0["ix2"], g0["iy2"]
        rx1, ry1 = max(0, wx1 - 32), max(0, wy1 - 32)
        rx2, ry2 = min(w, wx2 + 24), min(h, wy2 + 32)
        rw, rh = rx2 - rx1, ry2 - ry1

        tight_sub = np.zeros((rh, rw), dtype=np.uint8)
        gx1, gy1 = max(rx1, g0["px1"]), max(ry1, g0["py1"])
        gx2, gy2 = min(rx2, g0["px2"]), min(ry2, g0["py2"])
        if gx2 > gx1 and gy2 > gy1:
            tight_sub[gy1 - ry1:gy2 - ry1, gx1 - rx1:gx2 - rx1] = g0["tight_p"][
                gy1 - g0["py1"]:gy2 - g0["py1"],
                gx1 - g0["px1"]:gx2 - g0["px1"],
            ]

        valid_roi = (tight_sub == 0).astype(np.uint8) * 255
        border = valid_roi > 0
        match_roi = valid_roi
        has_static_frame = False
        if n >= 8 and border.any():
            step_s = max(1, n // 20)
            t_std = np.array([g[ry1:ry2, rx1:rx2].astype(np.float32) for g in grays[::step_s]]).std(axis=0)
            if (t_std[border] >= 4.0).mean() >= 0.20 and (t_std[border] < 1.5).mean() >= 0.08:
                cand_m = np.where(border & (t_std >= 1.5), 255, 0).astype(np.uint8)
                if (cand_m > 0).sum() >= 300:
                    match_roi = cand_m
                    has_static_frame = True

        # Slightly widen replacement zone (only on fully moving scenes) to wipe compressed H.264 halos
        if has_static_frame:
            mask_roi = tight_sub
        else:
            dk = compute_ai_dilation_k(wx2 - wx1, wy2 - wy1)
            mask_roi = cv2.dilate(tight_sub, np.ones((dk, dk), np.uint8))

        full_border = mask_roi == 0
        inside = mask_roi > 0
        dist_in = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 3)
        soft_alpha = np.clip(dist_in / 3.0, 0.0, 1.0)[:, :, None]
        ox1, oy1 = wx1 - rx1, wy1 - ry1
        ox2, oy2 = wx2 - rx1, wy2 - ry1
        exclude_bounds = (wx1 - 2, wy1 - 2, wx2 + 2, wy2 + 2, ox1, oy1, ox2, oy2)

        for t in range(n):
            tgt_roi = stage1[t][ry1:ry2, rx1:rx2]
            tgt_gray = grays[t][ry1:ry2, rx1:rx2]
            blended = _blend_aligned_donors(
                t,
                tgt_roi,
                tgt_gray,
                frames,
                grays,
                STAGE2_OFFSETS,
                match_roi,
                match_roi > 0,
                inside,
                soft_alpha,
                rx1,
                ry1,
                rx2,
                ry2,
                verify_border=full_border,
                exclude_bounds=exclude_bounds,
                search_pad=150,
                min_score=0.90,
                early_score=0.95,
                max_mae=4.8,
                max_mae_in=9.0,
                min_lap_ratio=0.58,
                allow_static_in_relax=has_static_frame,
            )
            if blended is not None:
                result_frames[t][ry1:ry2, rx1:rx2] = blended
                clean_done[t] = True

            if progress_cb:
                progress_cb("Refining texture", t + 1, n)

        if not clean_done.all():
            flow_state = _flow_propagate_missing_frames(
                frames,
                stage1,
                grays,
                result_frames,
                per_frame_geoms,
                clean_done,
                has_static_frame=has_static_frame,
                progress_cb=progress_cb,
            )

        if not clean_done.all():
            _ai_fill_missing_frames(
                frames,
                grays,
                result_frames,
                per_frame_geoms,
                clean_done,
                flow_state=flow_state,
                progress_cb=progress_cb,
            )
        return result_frames

    # Dynamic per-frame trajectory: each frame may have moved watermark or cleared neighbor donors
    donor_excl = [
        (g["ix1"], g["iy1"], g["ix2"], g["iy2"]) if g is not None else None
        for g in per_frame_geoms
    ]
    dyn_offsets = [1, 2, 3, 4, 6, 9, 12, 16, 21]

    for t in range(n):
        g = per_frame_geoms[t]
        if g is None:
            if progress_cb:
                progress_cb("Refining texture", t + 1, n)
            continue

        wx1, wy1, wx2, wy2 = g["ix1"], g["iy1"], g["ix2"], g["iy2"]
        rx1, ry1 = max(0, wx1 - 24), max(0, wy1 - 24)
        rx2, ry2 = min(w, wx2 + 24), min(h, wy2 + 24)
        rw, rh = rx2 - rx1, ry2 - ry1

        mask_roi = np.zeros((rh, rw), dtype=np.uint8)
        gx1, gy1 = max(rx1, g["px1"]), max(ry1, g["py1"])
        gx2, gy2 = min(rx2, g["px2"]), min(ry2, g["py2"])
        if gx2 > gx1 and gy2 > gy1:
            mask_roi[gy1 - ry1:gy2 - ry1, gx1 - rx1:gx2 - rx1] = g["tight_p"][
                gy1 - g["py1"]:gy2 - g["py1"],
                gx1 - g["px1"]:gx2 - g["px1"],
            ]

        valid_roi = (mask_roi == 0).astype(np.uint8) * 255
        border = valid_roi > 0
        inside = mask_roi > 0
        soft_alpha = cv2.GaussianBlur(mask_roi.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]

        ox1, oy1, ox2, oy2 = wx1 - rx1, wy1 - ry1, wx2 - rx1, wy2 - ry1
        frame_ex = [
            (eb[0], eb[1], eb[2], eb[3], ox1, oy1, ox2, oy2) if eb is not None else None
            for eb in donor_excl
        ]

        tgt_roi = stage1[t][ry1:ry2, rx1:rx2]
        tgt_gray = grays[t][ry1:ry2, rx1:rx2]
        blended = _blend_aligned_donors(
            t,
            tgt_roi,
            tgt_gray,
            stage1,
            grays,
            dyn_offsets,
            valid_roi,
            border,
            inside,
            soft_alpha,
            rx1,
            ry1,
            rx2,
            ry2,
            donor_exclude_boxes=frame_ex,
            search_pad=120,
            min_score=0.90,
            early_score=0.95,
            max_mae=4.8,
            max_mae_in=16.0,
            min_lap_ratio=0.52,
        )
        if blended is not None:
            result_frames[t][ry1:ry2, rx1:rx2] = blended
            clean_done[t] = True

        if progress_cb:
            progress_cb("Refining texture", t + 1, n)

    if not clean_done.all():
        flow_state = _flow_propagate_missing_frames(
            frames,
            stage1,
            grays,
            result_frames,
            per_frame_geoms,
            clean_done,
            has_static_frame=False,
            progress_cb=progress_cb,
        )

    if not clean_done.all():
        _ai_fill_missing_frames(
            frames,
            grays,
            result_frames,
            per_frame_geoms,
            clean_done,
            flow_state=flow_state,
            progress_cb=progress_cb,
        )

    return result_frames


def clean_video_file(input_path, output_path, mode="auto", progress_cb=None, max_seconds=None):
    """Detect and remove watermark (static or moving, any color/size/gradient) from input_path."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path.name}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_seconds is not None and max_seconds > 0:
        if min(width, height) > 1080 or max(width, height) > 1920:
            cap.release()
            raise RuntimeError(f"Video resolution {width}x{height} exceeds 1080p server limit.")
        est_duration = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0
        if est_duration > max_seconds + 0.5:
            cap.release()
            raise RuntimeError(f"Video duration ({est_duration:.1f}s) exceeds {max_seconds}s limit.")

    if progress_cb:
        progress_cb("Detecting watermark", 0, max(1, total_frames))

    seed_dets, from_gradient = ([], False) if total_frames <= 0 else detect_video_watermarks(cap, total_frames)
    if total_frames > 0 and not seed_dets:
        cap.release()
        return {
            "detected": False,
            "frames": total_frames,
            "count": 0,
            "confidence": [],
        }

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    max_frames_cap = int(round((max_seconds + 0.5) * fps)) if (max_seconds and max_seconds > 0) else None
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        if max_frames_cap is not None and len(frames) > max_frames_cap:
            cap.release()
            raise RuntimeError(f"Video duration exceeds {max_seconds}s limit.")
    cap.release()

    if not frames:
        raise RuntimeError("No video frames could be decoded.")

    # Containers like .webm/.mkv may omit frame count so initial scan had <=0 frames; scan decoded frames
    if not seed_dets and len(frames) >= 1:
        idxs = sorted({int(i * (len(frames) - 1) / max(1, min(8, len(frames)) - 1)) for i in range(min(8, len(frames)))})
        for idx in idxs:
            hits = detect_sparkles(frames[idx], full_frame=True, allow_partial=True)
            if hits:
                seed_dets.extend(hits)
        if seed_dets:
            seed_dets = _nms_boxes(seed_dets)

    if not seed_dets:
        return {
            "detected": False,
            "frames": len(frames),
            "count": 0,
            "confidence": [],
        }

    fh_in, fw_in = frames[0].shape[:2]
    if max_seconds is not None and max_seconds > 0:
        if min(fw_in, fh_in) > 1080 or max(fw_in, fh_in) > 1920:
            raise RuntimeError(f"Video resolution {fw_in}x{fh_in} exceeds 1080p server limit.")
        if (len(frames) / max(1.0, fps)) > max_seconds + 0.5:
            raise RuntimeError(f"Video duration ({len(frames) / fps:.1f}s) exceeds {max_seconds}s limit.")

    if progress_cb:
        progress_cb("Tracking watermark", 0, len(frames))

    tracks, is_static = track_per_frame_watermarks(frames, seed_dets, from_gradient=from_gradient)
    det_boxes = [b for b in tracks if b is not None]
    if not det_boxes:
        return {
            "detected": False,
            "frames": len(frames),
            "count": 0,
            "confidence": [],
        }

    out_frames = restore_video_frames(frames, tracks, is_static=is_static, mode=mode, progress_cb=progress_cb)

    if progress_cb:
        progress_cb("Encoding MP4", 0, len(out_frames))

    tmp_output = output_path.with_name(output_path.stem + "_tmp_enc.mp4")
    if tmp_output.exists():
        tmp_output.unlink()

    fh, fw = out_frames[0].shape[:2]
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    audio_codec = ["-c:a", "copy"] if input_path.suffix.lower() in {".mp4", ".m4v", ".mov"} else ["-c:a", "aac", "-b:a", "192k"]
    vf_args = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if (fw % 2 or fh % 2) else []
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{fw}x{fh}",
        "-r", f"{fps}",
        "-i", "pipe:0",
        "-i", str(input_path),
        "-map", "0:v:0",
        "-map", "1:a?",
        *vf_args,
        "-c:v", "libx264",
        "-crf", "16",
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        *audio_codec,
        "-movflags", "+faststart",
        str(tmp_output),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        for out in out_frames:
            proc.stdin.write(out.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()

    stderr_bytes = proc.stderr.read()
    proc.wait()

    if proc.returncode != 0 or not tmp_output.exists() or tmp_output.stat().st_size == 0:
        if tmp_output.exists():
            tmp_output.unlink()
        err_text = stderr_bytes.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"ffmpeg failed: {err_text}")

    tmp_output.replace(output_path)
    mean_conf = round(float(np.mean([b[0] for b in det_boxes])), 2)
    return {
        "detected": True,
        "frames": len(out_frames),
        "tracked_frames": len(det_boxes),
        "width": fw,
        "height": fh,
        "fps": round(float(fps), 2),
        "count": 1 if not is_static else len(seed_dets),
        "moving": not is_static,
        "confidence": [mean_conf],
    }


def process_video(path):
    rel_path = path.relative_to(VIDEO_FOLDER)
    result = clean_video_file(path, path)
    if not result["detected"]:
        print("Not detected:", rel_path)
        return

    scores_str = ", ".join(f"{s:.2f}" for s in result["confidence"])
    print(
        f"Cleaned: {rel_path} | Frames: {result['frames']} | "
        f"Count: {result['count']} | Confidence: {scores_str}"
    )


def main():
    if not VIDEO_FOLDER.exists():
        raise FileNotFoundError(f"Video folder not found: {VIDEO_FOLDER}")

    files = sorted(
        p for p in VIDEO_FOLDER.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    print("Total videos:", len(files))

    for i, file in enumerate(files, 1):
        try:
            process_video(file)
        except Exception as e:
            print("Error:", file.relative_to(VIDEO_FOLDER), e)
        print(f"Progress: {i}/{len(files)}")

    print("\nVideo processing completed!")


if __name__ == "__main__":
    main()
