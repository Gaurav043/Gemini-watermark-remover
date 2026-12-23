import base64
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(__file__).parent
REFERENCE = FOLDER / "reference.webp"

# Built-in 56x56 grayscale sparkle template (used when reference.webp is absent)
SPARKLE_TEMPLATE_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAADgAAAA4CAAAAACN7WTCAAAFIElEQVRIDU3B/8vvBXmA8eu6"
    "38/SE6vtnHaez1HDDduI6WBbpfuh2X7YPx7KGMMUggxhSUnpIKbHoPklz/u+9nmU2F4vb0U8"
    "J5tTJpossOSOS0epFEwBXiTX4dQQFyESXIGYRaHjDFBzfTguYyFX7WAJ6yy6pmc3s02b5jyB"
    "8dIkhIS5IF/SSNKz0W1YlCTwEgYNsIquhMGrvl6ip1IajE90Ki/rcRIqJyoQV91/hZ98yJUJ"
    "DS4KK7ZezjkWZnHOYIIQ+tvnee8dSIU4WP5P3jYTGQydpoTSq1/vDz/GQoujHVaESG8RQ2qk"
    "wjlR7v8AevMjiYSsA0pZwFtpTuaINZZhiunFZ4WP3gppgicyQUMu46OQUlmroyDmqR815uuf"
    "n4ayMStzwpzsjY/O8ZzEyGw23ePF51L64G3uzJJZCnkyPkSRnQUhYGe698MBgzc/BGOCrEk8"
    "AS+bIwuCFKjnq/cmCD96M5AQQss5h7xsRxjYZCvN/OXfNBTCO+/JVCKbBy2H6wWMxBKig/NP"
    "f2iTK/jFG7+HEimU2HG9FRAyCwTuff/pabIa+eQ/vqBmzjkdNo9zyltApkVzxdl/+uZOcx7E"
    "ncdvxCF7Dggxm14gRhamE0defEZgRcDgg597JpAwdJreammAGfh3zyR3DOPK998OWS0nFvVW"
    "INMSmX98wB8lBMjvfvrp0SrtEVg+FAyEHfjGP9yDQK5CAlw/fevTZaBzBMxbQP7o+e98LSCu"
    "5E5oXL37LmaskviIlS8191+4L1cZIBjJndn95K0/rBAWegkmrp7+znM0i1wFSAYTSTQfvPs/"
    "IvZkxsuqa9964UFKmcAKJklCBrIf/NdjwA1vcY8Hf/HcDYkEMS5fkthxaQCr+fS3//3hit6K"
    "/3wPQlcwV74SEhIpYNz55HVZL+SrT6fgYhjylUVZ5f+Lz1+D9VHUg8vtPXBxBQQSEgmEuDI4"
    "f/3bj1fwgsXBnz/7bOOWEg3oiXxJ4srz8S8/Dlb0kXCOxL2/+jYkcgoi8ZWGEn7zy084XBbG"
    "i9Cw6N57+elQggSSO55j8fEvHgdOLOaFq/FsLP76BQsEoeSOOfvFL36dWWikF+iwzmaCr//g"
    "KYyOwI2Rmvj8rd+JIVdu4+0ErCAhT//9N5HqSEIX7PFPnywThpGND+04uRr2oOClb8PKEbSS"
    "+JufQ9IUWoi3NktjMSxXLz3nTge1A8kHP+OOTavuzuTDySQBC2m+9611bzaRq9//e5CgnByz"
    "q+vtsYItGk0pr35tdljR+Ownn5URzoY2hLeDC9a4SEz7jVf+hKsSe+3zuDIgMKf04awmE5AU"
    "2vMvLgnJf/5qzhhw3cloUp+hvXnSwenAOYQML/8Zd06fvM4uCgt5sOnJjc/QKhayaNy5/zJX"
    "Lv/2+bKCsLMMgXX4zIZyjiyStiO99Fxo778t80SJutmYcN3xcsqNe3K4WOJO8tSPEnnt0zSk"
    "4ihAmcVHTziklSFrgDC/90B4/203EShu2oHoIC+rxbCMVAftgPe/L7zxkSUoK9BA7QFekm1g"
    "OaaVq8T618PPfnx4MouhRAlxoLfW5DZOpaea23z3+XnvHd2OWuVOpDt140VYIaXAsCF68Apv"
    "PCbSkoRA8AR9OBLGVWZis1L/wuuQAbIw1dHpLOStNBDnwVVOBE1ITEBASHC0SI4PhwZ2Fpx2"
    "rIyjjKtkznWmtYFSy8uwXAXuTQvSrIYsgtAyU5QCRj4CVgjLOWVKV/ZYgRjP2RhZcDat/wUa"
    "ct5ySeh81QAAAABJRU5ErkJggg=="
)

CONFIDENCE_THRESHOLD = 0.78


def load_template():
    if REFERENCE.exists():
        ref = cv2.imread(str(REFERENCE))
        if ref is None:
            raise RuntimeError(f"Could not read {REFERENCE}")
        rh, rw = ref.shape[:2]
        crop = ref[
            int(rh * 0.898):int(rh * 0.938),
            int(rw * 0.945):int(rw * 0.971),
        ]
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    buf = np.frombuffer(base64.b64decode(SPARKLE_TEMPLATE_B64), dtype=np.uint8)
    tmpl = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if tmpl is None:
        raise RuntimeError("Failed to decode built-in sparkle template!")
    return tmpl


TEMPLATE_GRAY = load_template()
_t_float = TEMPLATE_GRAY.astype(np.float32)
_t_bg, _t_fg = np.percentile(_t_float, 15), np.percentile(_t_float, 95)
SPARKLE_SHAPE = np.clip(
    (np.clip((_t_float - _t_bg) / max(1.0, _t_fg - _t_bg), 0.0, 1.0) - 0.05) / 0.85,
    0.0,
    1.0,
)
_TMPL_NORM = (SPARKLE_SHAPE - SPARKLE_SHAPE.mean()).astype(np.float32)
_TMPL_NORM /= max(1e-5, float(np.sqrt(np.mean(_TMPL_NORM ** 2))))
_TMPL_GX = cv2.Sobel(SPARKLE_SHAPE, cv2.CV_32F, 1, 0, ksize=3)
_TMPL_GY = cv2.Sobel(SPARKLE_SHAPE, cv2.CV_32F, 0, 1, ksize=3)

SCALES = [
    0.32, 0.36, 0.41, 0.46, 0.52, 0.58, 0.65, 0.72, 0.80, 0.88,
    0.96, 1.04, 1.14, 1.25, 1.38, 1.52, 1.68, 1.86, 2.06, 2.28,
    2.55, 2.85, 3.20, 3.60, 4.00,
]
SCALED_TEMPLATES = [
    (
        cv2.resize(
            TEMPLATE_GRAY,
            (max(8, int(round(TEMPLATE_GRAY.shape[1] * s))), max(8, int(round(TEMPLATE_GRAY.shape[0] * s)))),
            interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC,
        ),
        max(8, int(round(TEMPLATE_GRAY.shape[1] * s))),
        max(8, int(round(TEMPLATE_GRAY.shape[0] * s))),
    )
    for s in SCALES
]


def build_star_masks(tw, th):
    """Return normalized sparkle shape map, clean core mask, and dilated support mask for (tw, th)."""
    interp = cv2.INTER_AREA if min(tw, th) < SPARKLE_SHAPE.shape[0] else cv2.INTER_CUBIC
    sr = cv2.resize(SPARKLE_SHAPE, (tw, th), interpolation=interp)
    sr = np.clip(sr, 0.0, 1.0)
    open_k = 2 if min(tw, th) < 28 else 3
    dil_k = max(3, min(5, int(round(min(tw, th) * 0.08))))
    if dil_k % 2 == 0:
        dil_k += 1
    core = cv2.morphologyEx(((sr > 0.10).astype(np.uint8) * 255), cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    if not (core > 0).any():
        core = ((sr > 0.10).astype(np.uint8) * 255)
    tight = cv2.dilate(core, np.ones((dil_k, dil_k), np.uint8))
    return sr, core, tight


def _extract_clipped_box(h, w, x, y, tw, th):
    """Map nominal box (x, y, tw, th) to image bounds and template slice bounds."""
    ix1, iy1 = max(0, x), max(0, y)
    ix2, iy2 = min(w, x + tw), min(h, y + th)
    if ix2 - ix1 < 5 or iy2 - iy1 < 5:
        return None
    tx1, ty1 = ix1 - x, iy1 - y
    tx2, ty2 = tx1 + (ix2 - ix1), ty1 + (iy2 - iy1)
    return ix1, iy1, ix2, iy2, tx1, ty1, tx2, ty2


def _verify_sparkle_candidate(bgr_or_gray, x, y, tw, th, alpha_channel=None):
    """Verify multi-channel contrast and signed gradient alignment for a candidate box (supports clipping/compression/color/partial occlusion)."""
    h, w = bgr_or_gray.shape[:2]
    clipped = _extract_clipped_box(h, w, x, y, tw, th)
    if clipped is None:
        return 0.0
    ix1, iy1, ix2, iy2, tx1, ty1, tx2, ty2 = clipped
    vis_frac = ((ix2 - ix1) * (iy2 - iy1)) / float(max(1, tw * th))
    if vis_frac < 0.40:
        return 0.0

    sr_full = cv2.resize(
        SPARKLE_SHAPE,
        (tw, th),
        interpolation=cv2.INTER_AREA if min(tw, th) < SPARKLE_SHAPE.shape[0] else cv2.INTER_CUBIC,
    )
    sr = np.clip(sr_full[ty1:ty2, tx1:tx2], 0.0, 1.0)
    tgx_full = cv2.resize(_TMPL_GX, (tw, th), interpolation=cv2.INTER_LINEAR)
    tgy_full = cv2.resize(_TMPL_GY, (tw, th), interpolation=cv2.INTER_LINEAR)
    tgx = tgx_full[ty1:ty2, tx1:tx2]
    tgy = tgy_full[ty1:ty2, tx1:tx2]

    in_core = sr > 0.55
    out_m = sr < 0.08
    if in_core.sum() < 10 or out_m.sum() < 14:
        return 0.0

    patch = bgr_or_gray[iy1:iy2, ix1:ix2]
    if patch.ndim == 2:
        proj = patch.astype(np.float32)
        delta_norm = abs(float(np.median(proj[in_core]) - np.median(proj[out_m])))
        edge_boost = 0.0
    else:
        patch_f = patch.astype(np.float32)
        mean_in = np.median(patch_f[in_core], axis=0)
        mean_out = np.median(patch_f[out_m], axis=0)
        delta = mean_in - mean_out
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm >= 1.5:
            u = delta / delta_norm
            proj = (patch_f * u[None, None, :]).sum(axis=2)
        else:
            proj = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edge_boost = delta_norm

    if alpha_channel is not None:
        ap = alpha_channel[iy1:iy2, ix1:ix2].astype(np.float32)
        a_delta = abs(float(np.median(ap[in_core]) - np.median(ap[out_m])))
        if a_delta > delta_norm:
            proj = ap
            delta_norm = a_delta

    if delta_norm < 3.0 and edge_boost < 3.0:
        return 0.0

    p0 = proj - float(proj.mean())
    s0 = sr - float(sr.mean())
    denom = float(np.sqrt(np.sum(p0 * p0) * np.sum(s0 * s0)))
    if denom < 1e-5:
        return 0.0
    corr_i = abs(float(np.sum(p0 * s0) / denom))

    # Signed gradient similarity verifies exact 4-cusp concave arcs (rejects blobs/squares/lines)
    gx = cv2.Sobel(proj, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(proj, cv2.CV_32F, 0, 1, ksize=3)
    t_mag = np.hypot(tgx, tgy)
    edge_m = t_mag > (float(t_mag.max()) * 0.22)
    if edge_m.sum() < 12:
        corr_g = corr_i
    else:
        g_dot = float(np.sum(gx[edge_m] * tgx[edge_m] + gy[edge_m] * tgy[edge_m]))
        g_den = float(np.sqrt(
            (np.sum(gx[edge_m] ** 2 + gy[edge_m] ** 2))
            * (np.sum(tgx[edge_m] ** 2 + tgy[edge_m] ** 2))
        ))
        corr_g = abs(g_dot / g_den) if g_den > 1e-5 else 0.0

    combined = 0.0
    if corr_g >= 0.36 and corr_i >= 0.45:
        combined = 0.68 * corr_i + 0.32 * corr_g
        if corr_i >= 0.85 and corr_g >= 0.60:
            combined = max(combined, corr_i)
        elif corr_g >= 0.68 and corr_i >= 0.65:
            combined = max(combined, 0.55 * corr_i + 0.45 * corr_g)

    # Geometric 4-cusp concave sparkle check: reject round bokeh bulbs / circles / squares / tree gaps
    if min(tw, th) >= 16:
        yy_g, xx_g = np.mgrid[ty1:ty2, tx1:tx2]
        nx_g = (xx_g - (tw - 1) / 2.0) / max(1.0, tw / 2.0)
        ny_g = (yy_g - (th - 1) / 2.0) / max(1.0, th / 2.0)
        r_g = np.hypot(nx_g, ny_g)
        c_in_m = sr > 0.55
        c_out_m = (sr < 0.05) & (r_g > 0.80)
        if c_in_m.any() and c_out_m.any():
            c_in_v = float(np.median(proj[c_in_m]))
            c_out_v = float(np.median(proj[c_out_m]))
            pol_sign = 1.0 if c_in_v >= c_out_v else -1.0
            core_amp = max(3.0, abs(c_in_v - c_out_v))
            tips_masks = [
                (sr > 0.12) & (ny_g < -0.50) & (np.abs(nx_g) < 0.26),
                (sr > 0.12) & (ny_g > 0.50) & (np.abs(nx_g) < 0.26),
                (sr > 0.12) & (nx_g < -0.50) & (np.abs(ny_g) < 0.26),
                (sr > 0.12) & (nx_g > 0.50) & (np.abs(ny_g) < 0.26),
            ]
            diag_bay = (sr < 0.05) & (np.abs(nx_g) > 0.20) & (np.abs(ny_g) > 0.20) & (r_g >= 0.30) & (r_g <= 0.72)
            tip_vals = sorted(
                [(float(np.median(proj[tm])) - c_out_v) * pol_sign / core_amp for tm in tips_masks if tm.sum() >= 3],
                reverse=True,
            )
            bay_vals = sorted(
                [
                    abs(float(np.median(proj[diag_bay & q])) - c_out_v) / core_amp
                    for q in (
                        (ny_g < 0) & (nx_g < 0),
                        (ny_g < 0) & (nx_g >= 0),
                        (ny_g >= 0) & (nx_g < 0),
                        (ny_g >= 0) & (nx_g >= 0),
                    )
                    if (diag_bay & q).sum() >= 3
                ]
            )
            if len(tip_vals) >= 2:
                if tip_vals[1] < 0.42:
                    return 0.0
                if vis_frac >= 0.85 and (len(tip_vals) < 3 or tip_vals[2] < 0.55):
                    return 0.0
                if vis_frac >= 0.90 and len(tip_vals) == 4 and tip_vals[3] < 0.25:
                    return 0.0
                if len(bay_vals) >= 2 and (float(np.mean(tip_vals[:2])) - float(np.mean(bay_vals[:2]))) < 0.45:
                    return 0.0
                if vis_frac >= 0.85 and len(tip_vals) >= 3 and len(bay_vals) >= 3:
                    if (float(np.mean(tip_vals[:3])) - float(np.mean(bay_vals[:3]))) < 0.50:
                        return 0.0

    # Best-3-of-4 quadrant rescue for partially occluded crisp stars (~25-30% covered)
    if combined < 0.80 and vis_frac >= 0.85 and min(tw, th) >= 20:
        cx_rel = (tw // 2) - tx1
        cy_rel = (th // 2) - ty1
        ph_c, pw_c = proj.shape
        if 4 <= cy_rel <= ph_c - 4 and 4 <= cx_rel <= pw_c - 4:
            quads = [
                (slice(0, cy_rel), slice(0, cx_rel)),
                (slice(0, cy_rel), slice(cx_rel, pw_c)),
                (slice(cy_rel, ph_c), slice(0, cx_rel)),
                (slice(cy_rel, ph_c), slice(cx_rel, pw_c)),
            ]
            q_scores = []
            for ys, xs in quads:
                q_sr = sr[ys, xs]
                q_in = q_sr > 0.50
                q_out = q_sr < 0.08
                if q_in.sum() < 4 or q_out.sum() < 6:
                    continue
                q_p = proj[ys, xs]
                q_sign_diff = float(np.median(q_p[q_in]) - np.median(q_p[q_out]))
                qp0 = q_p - float(q_p.mean())
                qs0 = q_sr - float(q_sr.mean())
                qden = float(np.sqrt(np.sum(qp0 * qp0) * np.sum(qs0 * qs0)))
                q_ci = float(np.sum(qp0 * qs0) / qden) if qden > 1e-5 else 0.0
                q_em = edge_m[ys, xs]
                if q_em.sum() >= 6:
                    qg_dot = float(np.sum(gx[ys, xs][q_em] * tgx[ys, xs][q_em] + gy[ys, xs][q_em] * tgy[ys, xs][q_em]))
                    qg_den = float(np.sqrt(
                        np.sum(gx[ys, xs][q_em] ** 2 + gy[ys, xs][q_em] ** 2)
                        * np.sum(tgx[ys, xs][q_em] ** 2 + tgy[ys, xs][q_em] ** 2)
                    ))
                    q_cg = float(qg_dot / qg_den) if qg_den > 1e-5 else 0.0
                else:
                    q_cg = q_ci
                q_scores.append((q_ci, q_cg, q_sign_diff))

            if len(q_scores) == 4:
                for pol in (1.0, -1.0):
                    aligned_q = [
                        (0.65 * (ci * pol) + 0.35 * (cg * pol), ci * pol, cg * pol)
                        for ci, cg, sd in q_scores
                        if sd * pol > 3.5
                    ]
                    if len(aligned_q) >= 3:
                        aligned_q.sort(key=lambda t: t[0], reverse=True)
                        top3 = aligned_q[:3]
                        if min(t[1] for t in top3) >= 0.84 and min(t[2] for t in top3) >= 0.62:
                            q_comb = 0.70 * float(np.mean([t[1] for t in top3])) + 0.30 * float(np.mean([t[2] for t in top3]))
                            if q_comb >= 0.80:
                                combined = max(combined, min(0.95, q_comb))

    # Also check alpha channel separately if RGBA watermark painted onto transparency
    if alpha_channel is not None and proj is not alpha_channel:
        ap = alpha_channel[iy1:iy2, ix1:ix2].astype(np.float32)
        if abs(float(np.median(ap[in_core]) - np.median(ap[out_m]))) >= 6.0:
            ap0 = ap - float(ap.mean())
            aden = float(np.sqrt(np.sum(ap0 * ap0) * np.sum(s0 * s0)))
            if aden > 1e-5:
                combined = max(combined, abs(float(np.sum(ap0 * s0) / aden)))

    return float(min(1.0, combined))


def _build_search_planes(img, alpha_channel=None):
    """Build normalized single-channel search planes covering brightness, any chroma hue, and PNG alpha."""
    if img.ndim == 2:
        planes = [img]
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        planes = [y_ch]
        if float(cr_ch.std()) >= 2.0:
            planes.append(cr_ch)
        if float(cb_ch.std()) >= 2.0:
            planes.append(cb_ch)
    if alpha_channel is not None and float(alpha_channel.std()) >= 2.0:
        planes.append(alpha_channel)
    return planes


def _search_planes_at_scale(planes, tmpl, tw, th, thresh, ox, oy, allow_partial=False):
    """Match template across search planes and return raw candidate detections."""
    pad = min(tw // 2, 24) if allow_partial else 0
    if pad > 0:
        max_pad_x = max(0, min(tw // 2 - 2, tw - 6))
        max_pad_y = max(0, min(th // 2 - 2, th - 6))
        pad = min(pad, max_pad_x, max_pad_y)

    cands = []
    for plane in planes:
        src = cv2.copyMakeBorder(plane, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad > 0 else plane
        sh, sw = src.shape[:2]
        if tw >= sw or th >= sh or tw < 8 or th < 8:
            continue
        res = cv2.matchTemplate(src, tmpl, cv2.TM_CCOEFF_NORMED)
        work = res.copy()
        hits = 0
        while hits < 4:
            mn, mx, mnl, mxl = cv2.minMaxLoc(work)
            if mx >= thresh:
                score, lx, ly = float(mx), mxl[0], mxl[1]
            elif -mn >= thresh:
                score, lx, ly = float(-mn), mnl[0], mnl[1]
            else:
                break
            cands.append((score, ox + lx - pad, oy + ly - pad, tw, th))
            hits += 1
            rx1, ry1 = max(0, lx - tw // 2), max(0, ly - th // 2)
            rx2, ry2 = min(work.shape[1], lx + tw // 2 + 1), min(work.shape[0], ly + th // 2 + 1)
            work[ry1:ry2, rx1:rx2] = 0.0
    return cands


def _refine_candidate(img, cand_x, cand_y, cand_tw, cand_th, alpha_channel=None):
    """Fine-tune (x, y, tw, th) locally to 1px accuracy at full resolution."""
    h, w = img.shape[:2]
    pad_ctx = max(14, int(round(max(cand_tw, cand_th) * 0.45)))
    rx1, ry1 = max(0, cand_x - pad_ctx), max(0, cand_y - pad_ctx)
    rx2, ry2 = min(w, cand_x + cand_tw + pad_ctx), min(h, cand_y + cand_th + pad_ctx)
    roi_img = img[ry1:ry2, rx1:rx2]
    roi_alpha = alpha_channel[ry1:ry2, rx1:rx2] if alpha_channel is not None else None
    planes = _build_search_planes(roi_img, roi_alpha)

    base_s = cand_tw / float(TEMPLATE_GRAY.shape[1])
    best_sc = -1.0
    best_box = (cand_x, cand_y, cand_tw, cand_th)

    for mul in (0.95, 1.0, 1.05):
        s = base_s * mul
        tw = max(8, int(round(TEMPLATE_GRAY.shape[1] * s)))
        th = max(8, int(round(TEMPLATE_GRAY.shape[0] * s)))
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
        tmpl = cv2.resize(TEMPLATE_GRAY, (tw, th), interpolation=interp)
        raw = _search_planes_at_scale(planes, tmpl, tw, th, 0.52, rx1, ry1, allow_partial=True)
        for _, gx, gy, gtw, gth in raw:
            v_sc = _verify_sparkle_candidate(img, gx, gy, gtw, gth, alpha_channel=alpha_channel)
            if v_sc > best_sc:
                best_sc = v_sc
                best_box = (gx, gy, gtw, gth)

    if best_sc < 0.0:
        best_sc = _verify_sparkle_candidate(img, cand_x, cand_y, cand_tw, cand_th, alpha_channel=alpha_channel)

    # 1px fine size+position lock via pure normalized template correlation
    if best_sc >= 0.65 and min(best_box[2], best_box[3]) >= 16:
        bx, by, btw, bth = best_box
        best_corr = -1.0
        snap_box = best_box
        win = max(6, int(round(btw * 0.14)))
        sx1, sy1 = max(0, bx - win), max(0, by - win)
        sx2, sy2 = min(w, bx + btw + win), min(h, by + bth + win)
        s_roi = img[sy1:sy2, sx1:sx2]
        s_alpha = alpha_channel[sy1:sy2, sx1:sx2] if alpha_channel is not None else None
        s_planes = _build_search_planes(s_roi, s_alpha)
        # Prefer full-resolution luma plane when strong contrast exists (avoids 4:2:0 blurry chroma size bias)
        snap_planes = s_planes[:1] if float(s_planes[0].std()) >= 6.0 else s_planes
        for tw_t in range(max(8, btw - 3), btw + 4):
            th_t = tw_t
            if tw_t >= s_roi.shape[1] or th_t >= s_roi.shape[0]:
                continue
            interp = cv2.INTER_AREA if tw_t < TEMPLATE_GRAY.shape[0] else cv2.INTER_CUBIC
            tmpl_t = cv2.resize(TEMPLATE_GRAY, (tw_t, th_t), interpolation=interp)
            for pl in snap_planes:
                res = cv2.matchTemplate(pl, tmpl_t, cv2.TM_CCOEFF_NORMED)
                mn, mx, mnl, mxl = cv2.minMaxLoc(res)
                sc_t, loc = (float(mx), mxl) if mx >= -mn else (float(-mn), mnl)
                if sc_t > best_corr:
                    cand_snap = (sx1 + loc[0], sy1 + loc[1], tw_t, th_t)
                    if _verify_sparkle_candidate(img, *cand_snap, alpha_channel=alpha_channel) >= 0.68:
                        best_corr = sc_t
                        snap_box = cand_snap
        if best_corr < 0.72 and len(s_planes) > 1:
            for tw_t in range(max(8, btw - 3), btw + 4):
                th_t = tw_t
                if tw_t >= s_roi.shape[1] or th_t >= s_roi.shape[0]:
                    continue
                interp = cv2.INTER_AREA if tw_t < TEMPLATE_GRAY.shape[0] else cv2.INTER_CUBIC
                tmpl_t = cv2.resize(TEMPLATE_GRAY, (tw_t, th_t), interpolation=interp)
                for pl in s_planes[1:]:
                    res = cv2.matchTemplate(pl, tmpl_t, cv2.TM_CCOEFF_NORMED)
                    mn, mx, mnl, mxl = cv2.minMaxLoc(res)
                    sc_t, loc = (float(mx), mxl) if mx >= -mn else (float(-mn), mnl)
                    if sc_t > best_corr:
                        cand_snap = (sx1 + loc[0], sy1 + loc[1], tw_t, th_t)
                        if _verify_sparkle_candidate(img, *cand_snap, alpha_channel=alpha_channel) >= 0.68:
                            best_corr = sc_t
                            snap_box = cand_snap
        if best_corr >= 0.72:
            best_sc = max(best_sc, _verify_sparkle_candidate(img, *snap_box, alpha_channel=alpha_channel))
            best_box = snap_box

    return best_sc, best_box[0], best_box[1], best_box[2], best_box[3]


def _nms_detections(candidates):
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


def detect_sparkles(
    img,
    full_frame=True,
    min_confidence=None,
    roi_box=None,
    target_scales=None,
    alpha_channel=None,
    allow_partial=True,
):
    """Detect sparkle watermarks across brightness/color/alpha channels, sizes, and positions."""
    h, w = img.shape[:2]
    thresh = CONFIDENCE_THRESHOLD if min_confidence is None else float(min_confidence)
    coarse_thresh = max(0.55, thresh - 0.21)

    if roi_box is not None:
        rx1, ry1, rx2, ry2 = (
            max(0, roi_box[0]),
            max(0, roi_box[1]),
            min(w, roi_box[2]),
            min(h, roi_box[3]),
        )
    elif full_frame:
        rx1, ry1, rx2, ry2 = 0, 0, w, h
    else:
        rx1, ry1, rx2, ry2 = int(w * 0.75), int(h * 0.70), w, h

    if rx2 - rx1 < 10 or ry2 - ry1 < 10:
        return []

    roi_img = img[ry1:ry2, rx1:rx2]
    roi_alpha = alpha_channel[ry1:ry2, rx1:rx2] if alpha_channel is not None else None
    rh, rw = roi_img.shape[:2]

    # Downsample wide full-frame scans (roi_box is None) for fast coarse search
    max_dim = max(rh, rw)
    ds_factor = (640.0 / max_dim) if (roi_box is None and max_dim > 700) else 1.0
    if ds_factor < 0.99:
        sw, sh = max(16, int(round(rw * ds_factor))), max(16, int(round(rh * ds_factor)))
        scan_img = cv2.resize(roi_img, (sw, sh), interpolation=cv2.INTER_AREA)
        scan_alpha = (
            cv2.resize(roi_alpha, (sw, sh), interpolation=cv2.INTER_AREA)
            if roi_alpha is not None
            else None
        )
    else:
        ds_factor = 1.0
        scan_img = roi_img
        scan_alpha = roi_alpha

    planes = _build_search_planes(scan_img, scan_alpha)
    scale_list = target_scales if target_scales is not None else SCALES

    raw_cands = []
    for s in scale_list:
        stw = max(8, int(round(TEMPLATE_GRAY.shape[1] * s * ds_factor)))
        sth = max(8, int(round(TEMPLATE_GRAY.shape[0] * s * ds_factor)))
        if stw < 8 or sth < 8 or stw > scan_img.shape[1] * 0.85 or sth > scan_img.shape[0] * 0.85:
            continue
        interp = cv2.INTER_AREA if (s * ds_factor) < 1.0 else cv2.INTER_CUBIC
        tmpl = cv2.resize(TEMPLATE_GRAY, (stw, sth), interpolation=interp)
        hits = _search_planes_at_scale(
            planes,
            tmpl,
            stw,
            sth,
            coarse_thresh,
            0,
            0,
            allow_partial=allow_partial,
        )
        for sc, lx, ly, _, _ in hits:
            fx = rx1 + int(round(lx / ds_factor))
            fy = ry1 + int(round(ly / ds_factor))
            ftw = max(8, int(round(TEMPLATE_GRAY.shape[1] * s)))
            fth = max(8, int(round(TEMPLATE_GRAY.shape[0] * s)))
            raw_cands.append((sc, fx, fy, ftw, fth))

    if not raw_cands:
        return []

    raw_cands = _nms_detections(raw_cands)[:8]
    verified = []
    for _, cx, cy, ctw, cth in raw_cands:
        v_sc, rx, ry, rtw, rth = _refine_candidate(img, cx, cy, ctw, cth, alpha_channel=alpha_channel)
        eff_thr = max(thresh, 0.84) if (target_scales is None and max(rtw, rth) <= 34) else thresh
        if v_sc >= eff_thr:
            verified.append((v_sc, rx, ry, rtw, rth))

    return _nms_detections(verified)


def prepare_bg_cache(patch_shape, out_m):
    """Precompute planar pseudoinverse and Gaussian normalizer for fast per-frame background fitting."""
    ch, cw = patch_shape[:2]
    ys_o, xs_o = np.where(out_m)
    if len(ys_o) < 8:
        return None
    yy, xx = np.mgrid[0:ch, 0:cw]
    a_mat = np.column_stack([
        xs_o.astype(np.float32),
        ys_o.astype(np.float32),
        np.ones(len(xs_o), dtype=np.float32),
    ])
    pinv_a = np.linalg.pinv(a_mat)
    w_o = out_m.astype(np.float32)
    k = max(15, int(round(max(ch, cw) * 0.45)) | 1)
    sig = max(4.0, k * 0.30)
    den = np.maximum(1e-4, cv2.GaussianBlur(w_o, (k, k), sig))[:, :, None]
    return {
        "ys_o": ys_o,
        "xs_o": xs_o,
        "xx": xx.astype(np.float32),
        "yy": yy.astype(np.float32),
        "pinv_a": pinv_a,
        "w_o": w_o[:, :, None],
        "k": k,
        "sig": sig,
        "den": den,
    }


def estimate_smooth_background(patch_f, out_m, bg_cache=None):
    """Estimate underlying solid, linear, or curved gradient background inside support from out_m."""
    if bg_cache is None:
        bg_cache = prepare_bg_cache(patch_f.shape, out_m)
    if bg_cache is None:
        med = np.median(patch_f.reshape(-1, 3), axis=0)
        return np.broadcast_to(med[None, None, :], patch_f.shape).copy(), 99.0

    ys_o = bg_cache["ys_o"]
    xs_o = bg_cache["xs_o"]
    pinv_a = bg_cache["pinv_a"]
    xx = bg_cache["xx"]
    yy = bg_cache["yy"]

    plane = np.empty_like(patch_f)
    for c in range(3):
        coef = pinv_a @ patch_f[ys_o, xs_o, c]
        plane[:, :, c] = np.clip(coef[0] * xx + coef[1] * yy + coef[2], 0.0, 255.0)

    plane_res = float(np.median(np.abs(patch_f - plane)[out_m]))

    # Smooth harmonic push-pull for curved/radial gradients without leaking interior pixels
    resid = patch_f - plane
    num = cv2.GaussianBlur(resid * bg_cache["w_o"], (bg_cache["k"], bg_cache["k"]), bg_cache["sig"])
    harm = np.clip(plane + num / bg_cache["den"], 0.0, 255.0)
    harm_res = float(np.median(np.abs(patch_f - harm)[out_m]))

    if harm_res <= plane_res + 0.5:
        return harm, harm_res
    return plane, plane_res


def estimate_color_and_alpha(patch_f, sr, out_m, bg_pred):
    """Estimate arbitrary 3-channel BGR watermark color W and opacity alpha from background delta."""
    in_core = sr > 0.65
    if not in_core.any() or not out_m.any():
        return 0.30, np.array([255.0, 255.0, 255.0], dtype=np.float32), False

    in_med = np.median(patch_f[in_core], axis=0)
    bg_in_med = np.median(bg_pred[in_core], axis=0)
    delta = in_med - bg_in_med

    alpha_bounds = []
    for c in range(3):
        if delta[c] > 2.0:
            alpha_bounds.append(delta[c] / max(12.0, 255.0 - bg_in_med[c]))
        elif delta[c] < -2.0:
            alpha_bounds.append(-delta[c] / max(12.0, bg_in_med[c]))

    if not alpha_bounds:
        return 0.18, np.clip(bg_in_med + delta / 0.18, 0.0, 255.0), False

    alpha_min = float(max(alpha_bounds))
    use_inpaint_only = alpha_min > 0.72
    alpha_est = float(np.clip(alpha_min * 1.04, 0.08, 0.68))
    w_color = np.clip(bg_in_med + delta / alpha_est, 0.0, 255.0).astype(np.float32)
    return alpha_est, w_color, use_inpaint_only


def unblend_patch_bgr(patch, sr, core, tight, alpha_est, w_color, bg_pred, bg_res, use_inpaint_only=False):
    """Color-safe unblending + gradient/solid residual stabilization + rim healing on a patch."""
    patch_f = patch.astype(np.float32)
    support = tight > 0
    core_mask = core > 0
    ch, cw = patch.shape[:2]

    inpaint_r = 2 if min(cw, ch) < 70 else 3
    rim_erode_k = max(3, min(7, int(round(min(cw, ch) * 0.10)) | 1))
    inner_core = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_erode_k, rim_erode_k))) > 0
    if not inner_core.any():
        inner_core = core_mask

    if use_inpaint_only:
        ub = np.where(support[:, :, None], bg_pred, patch_f).astype(np.uint8)
        inpaint_mask = (support & (~inner_core)).astype(np.uint8) * 255 if bg_res < 6.0 else tight
        return cv2.inpaint(ub, inpaint_mask, inpaint_r, cv2.INPAINT_TELEA)

    expected_delta = alpha_est * (w_color[None, None, :] - bg_pred)
    exp_norm = np.linalg.norm(expected_delta, axis=2)
    obs_diff = patch_f - bg_pred
    obs_norm = np.linalg.norm(obs_diff, axis=2)
    dot_align = np.sum(obs_diff * expected_delta, axis=2)
    occluded = (exp_norm > 8.0) & (
        (dot_align < -0.25 * exp_norm * np.maximum(obs_norm, 1.0))
        | (obs_norm > np.maximum(65.0, 3.0 * exp_norm))
    )

    a_map = np.where(core_mask & (~occluded), np.clip(alpha_est * np.maximum(0.65, sr), 0.0, 0.72), 0.0).astype(np.float32)
    ub_f = np.clip((patch_f - a_map[:, :, None] * w_color[None, None, :]) / np.maximum(0.25, 1.0 - a_map[:, :, None]), 0.0, 255.0)

    valid_inner = inner_core & (~occluded)
    if bg_res < 6.5 and valid_inner.any():
        for c in range(3):
            dc = float(np.median(bg_pred[valid_inner, c] - ub_f[valid_inner, c]))
            ub_f[valid_inner, c] = np.clip(ub_f[valid_inner, c] + dc, 0.0, 255.0)

    rim = (support & (~inner_core) & (~occluded)).astype(np.uint8) * 255
    return cv2.inpaint(ub_f.astype(np.uint8), rim, inpaint_r, cv2.INPAINT_TELEA)


def _clean_alpha_patch(alpha_patch, sr, core, tight):
    """Restore transparent / cutout PNG alpha channel cleanly inside watermark region."""
    support = tight > 0
    out_m = ~support
    if not out_m.any():
        return alpha_patch

    a_f = alpha_patch.astype(np.float32)
    a_out_med = float(np.median(a_f[out_m]))
    a_in_med = float(np.median(a_f[sr > 0.55])) if (sr > 0.55).any() else a_out_med

    if abs(a_in_med - a_out_med) < 6.0:
        return alpha_patch

    if a_out_med <= 10.0 and float(np.percentile(a_f[out_m], 85)) <= 20.0:
        cleaned_a = alpha_patch.copy()
        clear_m = cv2.dilate((tight > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
        clear_m |= (sr > 0.002)
        cleaned_a[clear_m] = 0
        return cleaned_a

    a_mask = cv2.dilate(tight, np.ones((5, 5), np.uint8))
    return cv2.inpaint(alpha_patch, a_mask, 3, cv2.INPAINT_TELEA)


def clean_image_array(color_bgr, alpha_channel=None, return_alpha=False):
    """Remove all detected sparkles across any color, size, gradient, transparency, or edge clipping."""
    h, w = color_bgr.shape[:2]
    detections = detect_sparkles(
        color_bgr,
        full_frame=True,
        alpha_channel=alpha_channel,
        allow_partial=True,
    )
    if not detections:
        if return_alpha:
            return color_bgr, alpha_channel, []
        return color_bgr, []

    out = color_bgr.copy()
    out_alpha = alpha_channel.copy() if alpha_channel is not None else None

    for _, x, y, tw, th in detections:
        clipped = _extract_clipped_box(h, w, x, y, tw, th)
        if clipped is None:
            continue
        ix1, iy1, ix2, iy2, tx1, ty1, tx2, ty2 = clipped

        sr_full, core_full, tight_full = build_star_masks(tw, th)
        sr = sr_full[ty1:ty2, tx1:tx2]
        core = core_full[ty1:ty2, tx1:tx2]
        tight = tight_full[ty1:ty2, tx1:tx2]
        out_m = tight == 0

        if not out_m.any():
            out_m = sr < 0.08
            if not out_m.any():
                continue

        pad = 14
        px1, py1 = max(0, ix1 - pad), max(0, iy1 - pad)
        px2, py2 = min(w, ix2 + pad), min(h, iy2 + pad)

        patch = out[py1:py2, px1:px2]
        sr_p = np.zeros((py2 - py1, px2 - px1), dtype=np.float32)
        core_p = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        tight_p = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        oy, ox = iy1 - py1, ix1 - px1
        sr_p[oy:oy + (iy2 - iy1), ox:ox + (ix2 - ix1)] = sr
        core_p[oy:oy + (iy2 - iy1), ox:ox + (ix2 - ix1)] = core
        tight_p[oy:oy + (iy2 - iy1), ox:ox + (ix2 - ix1)] = tight
        out_m_p = tight_p == 0

        patch_f = patch.astype(np.float32)
        bg_pred, bg_res = estimate_smooth_background(patch_f, out_m_p)
        alpha_est, w_color, use_inpaint_only = estimate_color_and_alpha(patch_f, sr_p, out_m_p, bg_pred)

        if out_alpha is not None:
            a_patch = out_alpha[py1:py2, px1:px2]
            new_a = _clean_alpha_patch(a_patch, sr_p, core_p, tight_p)
            out_alpha[py1:py2, px1:px2] = new_a
            if float(np.percentile(new_a, 95)) <= 10.0:
                out[py1:py2, px1:px2] = np.where((tight_p > 0)[:, :, None], bg_pred, patch_f).astype(np.uint8)
                continue

        if use_inpaint_only or bg_res >= 0.65:
            from ai_inpaint import inpaint_patch_ai

            ai_res = inpaint_patch_ai(
                out,
                tight,
                (ix1, iy1, ix2 - ix1, iy2 - iy1),
                grain_seed=ix1 * 131 + iy1,
            )
            if ai_res is not None:
                ai_patch, (fx1, fy1, fx2, fy2), _ = ai_res
                out[fy1:fy2, fx1:fx2] = ai_patch
                continue

        out[py1:py2, px1:px2] = unblend_patch_bgr(
            patch,
            sr_p,
            core_p,
            tight_p,
            alpha_est,
            w_color,
            bg_pred,
            bg_res,
            use_inpaint_only=use_inpaint_only,
        )

    if return_alpha:
        return out, out_alpha, detections
    return out, detections


def process_image(path):
    rel_path = path.relative_to(FOLDER)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if img is None:
        print("Skipped:", rel_path)
        return

    if len(img.shape) == 3 and img.shape[2] == 4:
        color = img[:, :, :3]
        alpha = img[:, :, 3]
    elif len(img.shape) == 2:
        color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = None
    else:
        color = img
        alpha = None

    cleaned, cleaned_alpha, detections = clean_image_array(color, alpha_channel=alpha, return_alpha=True)

    if not detections:
        print(f"Not detected: {rel_path}")
        return

    if cleaned_alpha is not None:
        cleaned = np.dstack((cleaned, cleaned_alpha))

    if not cv2.imwrite(str(path), cleaned):
        raise RuntimeError(f"Failed to save: {rel_path}")

    scores_str = ", ".join(f"{s:.2f}" for s, *_ in detections)
    print(f"Cleaned: {rel_path} | Count: {len(detections)} | Confidence: {scores_str}")


def main():
    files = sorted(
        p for p in FOLDER.rglob("*")
        if p.is_file() and p.suffix.lower() == ".png"
    )

    print("Total PNG images:", len(files))

    for i, file in enumerate(files, 1):
        try:
            process_image(file)
        except Exception as e:
            print("Error:", file.relative_to(FOLDER), e)

        print(f"Progress: {i}/{len(files)}")

    print("\nProcessing completed!")


if __name__ == "__main__":
    main()
