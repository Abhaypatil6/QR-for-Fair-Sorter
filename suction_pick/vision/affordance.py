"""Single-cup suction affordance map from depth (stands in for the paper's SG-U-Net++).

The paper feeds the depth image to a trained network (SG-U-Net++) that outputs, per pixel,
whether ONE cup centred there can grasp; "pixels with non-zero grasp quality" form the
affordance map. That network and its weights are not published, so this module computes
the same kind of map from geometry. A pixel is graspable when a cup centred on it would
sit on a surface that is
  * complete: almost all depth pixels under the cup are valid (no holes, no edge),
  * flat: the RMS distance of those points from their best-fit plane is small
    (a depth step or strong curvature under the cup inflates it -> no seal),
  * not too steep, and
  * not the table/bin floor (height above the dominant support plane).
The patch is a square window of half-width = cup radius in pixels at the scene's median
distance, so it covers the whole cup disc (slightly conservative).
"""

from __future__ import annotations

from dataclasses import dataclass

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from suction_pick.settings.config import AffordanceParams


@dataclass
class SurfaceMap:
    points: np.ndarray        # (H, W, 3) planning frame, mm, NaN = invalid
    normals: np.ndarray       # (H, W, 3) unit, pointing "up" (+Z of the planning frame)
    rms: np.ndarray           # (H, W) plane-fit RMS under the cup, mm
    score: np.ndarray         # (H, W) 0 = not graspable, (0, 1] = graspable
    labels: np.ndarray        # (H, W) int32 graspable region id, 0 = none
    window_px: int
    table: tuple | None       # (unit normal, offset): n.p + offset = height above table
    stats: dict


def _box(img, k):
    return cv2.boxFilter(img, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)


def _eigh(cov: np.ndarray, threads: int = 4, min_chunk: int = 20000):
    """np.linalg.eigh of many 3x3 matrices (..., 3, 3), the batch split over a few threads.

    numpy releases the GIL inside its LAPACK loop and every matrix gets its own LAPACK call
    whatever the batch, so the result is bit-identical to one call - only ~3x faster on 4 cores.
    This was 80 % of the affordance time (one eigh per pixel, 300 000 pixels).
    """
    flat = cov.reshape(-1, 3, 3)
    n = min(threads, os.cpu_count() or 1, len(flat) // min_chunk)
    if n < 2:
        return np.linalg.eigh(cov)
    vals, vecs = np.empty(flat.shape[:1] + (3,)), np.empty(flat.shape)
    bounds = np.linspace(0, len(flat), n + 1).astype(int)

    def work(a, b):
        vals[a:b], vecs[a:b] = np.linalg.eigh(flat[a:b])

    with ThreadPoolExecutor(n) as pool:
        for f in [pool.submit(work, a, b) for a, b in zip(bounds[:-1], bounds[1:])]:
            f.result()                                   # re-raises a failure of any chunk
    return vals.reshape(cov.shape[:-1]), vecs.reshape(cov.shape)


def local_planes(points: np.ndarray, radius_px: int):
    """Per-pixel plane fit over a (2r+1)^2 window: normals, RMS residual, valid fraction."""
    valid = np.isfinite(points).all(axis=2)
    origin = np.nanmean(points[valid], axis=0)
    P = np.where(valid[..., None], points - origin, 0.0)
    k = 2 * radius_px + 1
    n = _box(valid.astype(np.float64), k)
    safe = np.maximum(n, 1.0)
    mean = np.dstack([_box(P[..., i], k) / safe for i in range(3)])
    cov = np.empty(points.shape[:2] + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            c = _box(P[..., i] * P[..., j], k) / safe - mean[..., i] * mean[..., j]
            cov[..., i, j] = cov[..., j, i] = c
    cov[n < 3] = np.eye(3)
    vals, vecs = _eigh(cov)
    normals = vecs[..., :, 0]
    normals *= np.where(normals[..., 2:3] < 0, -1.0, 1.0)  # point "up"
    rms = np.sqrt(np.maximum(vals[..., 0], 0.0))
    return normals, rms, n / (k * k), valid


def fit_table(points: np.ndarray, normals: np.ndarray, rng=None, iters=300, tol=4.0):
    """Largest near-horizontal plane = the table / bin floor the objects stand on.

    (A visible floor lower down, beside the table, is smaller in view and is ignored;
    an object top larger than the visible table would be mistaken for it.)

    Returns (unit normal, offset) so that height = normal.p + offset, or None.
    """
    rng = rng or np.random.default_rng(0)
    valid = np.isfinite(points).all(axis=2) & (normals[..., 2] > np.cos(np.radians(20)))
    pts = points[valid]
    if len(pts) < 500:
        return None
    pts = pts[rng.choice(len(pts), min(len(pts), 20000), replace=False)]
    best, best_count = None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < np.cos(np.radians(20)):
            continue
        d = -n @ a
        count = int(np.sum(np.abs(pts @ n + d) < tol))
        if count > best_count:
            best, best_count = (n, d), count
    if best is None or best_count < 0.15 * len(pts):
        return None
    n, d = best
    inl = pts[np.abs(pts @ n + d) < tol]
    centre = inl.mean(axis=0)
    # full_matrices=False: same V^T (the QR path is identical) but without the N x N matrix U,
    # which cost seconds for ~20 000 inlier points.
    n = np.linalg.svd(inl - centre, full_matrices=False)[2][2]
    n = n if n[2] > 0 else -n
    return n, float(-n @ centre)


def coplanar(points: np.ndarray, labels: np.ndarray, a: int, b: int, max_deg: float = 2.2,
             max_step_mm: float = 3.5) -> bool:
    """Two patches on the SAME flat surface (one box)? Measured on your bin: halves of one box differ < 1.8 deg and
    < 2.5 mm; two boxes side by side >= 2.7 deg or >= 6 mm."""
    fits = []
    for lab in (a, b):
        P = points[labels == lab]
        P = P[np.isfinite(P).all(axis=1)]
        if len(P) < 50:
            return False
        c = P.mean(axis=0)
        n = np.linalg.svd(P - c, full_matrices=False)[2][2]
        fits.append((c, n if n[2] > 0 else -n, P))
    (ca, na, Pa), (cb, nb, Pb) = fits
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(na @ nb))))))
    step = max(abs(float(np.median((Pb - ca) @ na))), abs(float(np.median((Pa - cb) @ nb))))
    return ang < max_deg and step < max_step_mm


def split_at_necks(labels: np.ndarray, neck_px: int, min_px: int = 30) -> np.ndarray:
    """Two boxes side by side at the same height, touching along a taped / flat seam, make ONE graspable patch
    joined by a narrow neck. Shrink each patch by `neck_px`: if it falls apart into several big cores, every
    pixel of the patch goes to its nearest core (= one region per box). Patches that do not fall apart (or would
    vanish completely) are left as they are."""
    from scipy import ndimage
    out = labels.copy()
    pairs: list = []
    nxt = int(labels.max()) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * neck_px + 1, 2 * neck_px + 1))
    min_core = max(min_px, int(0.15 * np.pi * neck_px ** 2))
    for lab in np.unique(labels[labels > 0]):
        mask = labels == lab
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = neck_px + 2
        sub = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), np.uint8)
        sub[pad:-pad, pad:-pad] = mask[y0:y1, x0:x1]
        core = cv2.erode(sub, kernel)
        k, core_lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        big = [i for i in range(1, k) if st[i, cv2.CC_STAT_AREA] >= min_core]
        if len(big) < 2:
            continue
        markers = np.zeros_like(core_lab)
        for j, i in enumerate(big, 1):
            markers[core_lab == i] = j
        _, (iy, ix) = ndimage.distance_transform_edt(markers == 0, return_indices=True)
        nearest = markers[iy, ix]                               # every pixel -> the core it is closest to
        region = sub.astype(bool)
        part = np.where(region, nearest, 0)[pad:-pad, pad:-pad]
        window = out[y0:y1, x0:x1]
        for j in range(1, len(big) + 1):
            sel = (part == j) & mask[y0:y1, x0:x1]
            window[sel] = lab if j == 1 else nxt
            if j > 1:
                pairs.append((int(lab), nxt))
                nxt += 1
    return out, pairs


def _rectness(mask: np.ndarray) -> float:
    """Area / area of its minimum rectangle: about 1 for one box top, clearly less for two boxes in an L / step."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    c = max(cs, key=cv2.contourArea)          # outline only: holes (a QR label, tape) do not make it "two boxes"
    if len(c) < 3:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return float(cv2.contourArea(c)) / max(w * h, 1.0)


def split_by_seams(labels: np.ndarray, gray: np.ndarray, min_px: int = 30, rect_ok: float = 0.85,
                   max_parts: int = 4, cup_px: float = 13.0) -> np.ndarray:
    """Two boxes at the SAME height touching each other: the depth camera sees no gap, the patch is one region.
    Such a patch is not a rectangle (L shape / step). Look for straight seams in the colour image (box edges) and
    split along the one that leaves the most rectangular parts.
    Two boxes lined up edge to edge make ONE clean rectangle: that patch is split only along a straight colour edge
    that runs right across it, parallel to its sides, leaving two rectangles, and that is not one edge of a tape
    strip. The flap seam of a single box can look the same, so those parts are returned as `pairs` ("maybe one
    box"): the loop scans again after picking one of them.
    Returns (labels, pairs)."""
    out = labels.copy()
    nxt = int(labels.max()) + 1
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    todo = [int(v) for v in np.unique(labels[labels > 0])]
    splits = 0
    from_seam: set = set()                     # parts cut by a colour seam: not cut by a colour seam again
    min_part = 6 * np.pi * cup_px ** 2         # each part must hold the cups comfortably
    pairs: list = []
    while todo and splits < 3 * max_parts:
        lab = todo.pop(0)
        mask = out == lab
        area = int(mask.sum())
        r0 = _rectness(mask)
        if area < max(4 * min_px, 2 * min_part):
            continue
        rect_patch = r0 >= rect_ok                 # already one clean rectangle: only a full straight seam splits it
        cs0, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        box_ang = cv2.minAreaRect(max(cs0, key=cv2.contourArea))[2] if cs0 else 0.0
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = 6
        y0p, y1p, x0p, x1p = max(0, y0 - pad), min(mask.shape[0], y1 + pad), max(0, x0 - pad), min(mask.shape[1], x1 + pad)
        m = mask[y0p:y1p, x0p:x1p]
        near = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        edges = cv2.Canny(blur[y0p:y1p, x0p:x1p], 15, 40)     # sensitive: a seam can be a faint shade step
        edges[~near] = 0
        side = min(x1 - x0, y1 - y0)
        hough = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25, minLineLength=max(20, int(0.25 * side)),
                                maxLineGap=20)
        lines = [] if hough is None else np.asarray(hough, np.int64).reshape(-1, 4).tolist()
        # the patch's own straight outline edges: for an L / step shape, the edges at the inner corner,
        # extended, are exactly the seam between the two boxes
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            poly = cv2.approxPolyDP(c, max(3.0, 0.02 * cv2.arcLength(c, True)), True).reshape(-1, 2)
            for i in range(len(poly)):
                (xa, ya), (xb, yb) = poly[i], poly[(i + 1) % len(poly)]
                if np.hypot(xb - xa, yb - ya) >= 0.15 * side:
                    lines.append([int(xa), int(ya), int(xb), int(yb)])
        if not lines:
            continue
        lines = sorted(lines, key=lambda l: -np.hypot(l[2] - l[0], l[3] - l[1]))[:80]
        vv, uu = np.mgrid[0:m.shape[0], 0:m.shape[1]]
        support_img = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
        inner = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0     # not the patch's own outline
        best = None
        seams = []                                 # (angle, offset, support) of full colour seams: tape check
        for xa, ya, xb, yb in lines:
            length = float(np.hypot(xb - xa, yb - ya))
            if length < 1:
                continue
            cross = (xb - xa) * (vv - ya) - (yb - ya) * (uu - xa)
            a, b = m & (cross > 0), m & (cross <= 0)
            sa, sb = int(a.sum()), int(b.sum())
            if min(sa, sb) < max(min_px, 0.15 * area):
                continue
            rect = min(_rectness(a), _rectness(b))
            d = np.array([xb - xa, yb - ya], float) / length
            proj = uu[m] * d[0] + vv[m] * d[1]
            extent = float(proj.max() - proj.min())          # size of the patch along the line
            # colour seam: the line through the patch's INSIDE follows an edge of the colour image
            on = inner & (np.abs(cross) / length < 1.5)
            n_on = int(on.sum())
            # the seam is seen along most of the patch, or (another box lies on top and hides part of it) along a
            # long stretch of clean edge
            across = n_on / 3.0 >= 0.6 * extent or n_on / 3.0 >= 3.5 * cup_px
            support = float(support_img[on].mean()) if n_on else 0.0
            ok_shape = (not rect_patch) and rect >= max(rect_ok, r0 + 0.08)   # an L / step -> two clean rectangles
            ok_seam = (r0 < 0.75 and across and support >= 0.75 and min(sa, sb) >= min_part
                       and lab not in from_seam)                   # a patch that is clearly not ONE box
            ang = float(np.degrees(np.arctan2(d[1], d[0]))) % 90.0
            parallel = min(abs(ang - box_ang % 90.0), 90.0 - abs(ang - box_ang % 90.0)) < 8.0
            full = (rect_patch and parallel and n_on / 3.0 >= 0.85 * extent - 10 and support >= 0.85
                    and rect >= rect_ok and min(sa, sb) >= min_part)
            if full:
                seams.append((ang, float(-d[1] * xa + d[0] * ya), (a, b)))
            if not (ok_shape or ok_seam or full):
                continue
            score = (ok_shape + ok_seam + full, support + rect)
            if best is None or score > best[0]:
                best = (score, a, b, not ok_shape, full and not (ok_shape or ok_seam))
        if best is None:
            continue
        _, a, b, by_seam, maybe_one = best
        if maybe_one:
            # tape: a second full seam parallel to the chosen one, 15..60 px away = the two edges of a tape strip
            pick = next(sm for sm in seams if sm[2][0] is a)
            if any(sm is not pick and abs(sm[0] - pick[0]) < 4.0 and 15.0 <= abs(sm[1] - pick[1]) <= 60.0
                   for sm in seams):
                continue
        if os.environ.get("SEAM_DEBUG"):
            print(f"[SEAM] region {lab} ({area} px, rect {r0:.2f}) split by {'colour seam' if by_seam else 'shape'}: "
                  f"{int(a.sum())} + {int(b.sum())} px, score {best[0]}")
        if by_seam:
            from_seam.update((lab, nxt))
        pairs.append((int(lab), nxt))
        window = out[y0p:y1p, x0p:x1p]
        window[b] = nxt
        todo += [lab, nxt]                     # a part may still hold two boxes (three in a row)
        nxt += 1
        splits += 1
    return out, pairs


def compute_affordance(points: np.ndarray, distance_mm: np.ndarray, fx: float,
                       cup_radius: float, params: AffordanceParams, table=None, region=None,
                       image=None) -> SurfaceMap:
    """points: (H, W, 3) in the planning frame (Z up, mm); distance_mm: camera depth (mm).
    table: (unit normal, offset) of the surface parcels stand on (e.g. the measured bin);
    default: the largest near-horizontal plane in view. region: (H, W) bool, pixels where parcels
    may be (e.g. inside the bin outline); default: everywhere."""
    if params.max_range > 0:  # working range: the floor / room behind the table never counts
        far = ~(np.nan_to_num(distance_mm) <= params.max_range)
        points = np.where(far[..., None], np.nan, points)
    valid_px = np.isfinite(points).all(axis=2)
    if valid_px.sum() < 1000:
        raise RuntimeError("Too few valid depth pixels.")
    median_dist = float(np.nanmedian(distance_mm[valid_px]))
    radius_px = max(2, int(round(cup_radius * fx / median_dist)))
    normals, rms, valid_frac, valid = local_planes(points, radius_px)

    flat_limit = np.maximum(params.flatness, params.noise_fraction * np.nan_to_num(distance_mm))
    tilt = np.degrees(np.arccos(np.clip(normals[..., 2], -1, 1)))
    complete = valid & (valid_frac >= params.min_valid_fraction)
    flat = rms < flat_limit
    upright = tilt < params.max_tilt
    if table is None and params.min_height > 0:
        table = fit_table(points, normals)
    if table is not None:
        height = np.nan_to_num(points @ table[0] + table[1], nan=-1e9)
        raised = height > params.min_height
    else:
        raised = np.ones_like(valid)
    ok = complete & flat & upright & raised
    if region is not None:
        ok &= region

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ok.astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < params.min_region_px     # drop small regions in one pass
    small[0] = False                                             # (label 0 = background)
    labels[small[labels]] = 0
    labels, split_pairs = split_at_necks(labels, neck_px=max(4, int(round(1.5 * radius_px))), min_px=params.min_region_px)
    if image is not None:                  # same-height boxes touching: split along the seam seen in colour
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        labels, seam_pairs = split_by_seams(labels, gray, min_px=params.min_region_px, cup_px=radius_px)
        split_pairs += seam_pairs
    # specks smaller than one cup footprint (left over at box edges / after a split) can never hold a cup
    speck = max(params.min_region_px, int(np.pi * radius_px ** 2))
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    for lab in ids[sizes < speck]:
        labels[labels == lab] = 0
    # A graspable patch stops one cup radius before the parcel's edge. If it comes that
    # close to the image border, the parcel is cut off by the border: its visible part
    # would give a wrong centre, so it is not picked (move the camera / home pose instead).
    cut_off = []
    h_img, w_img = labels.shape
    margin = radius_px + 3
    for lab in np.unique(labels[labels > 0]):
        vs, us = np.nonzero(labels == lab)
        edges = [name for name, hit in (("left", us.min() < margin), ("right", us.max() >= w_img - margin),
                                        ("top", vs.min() < margin), ("bottom", vs.max() >= h_img - margin)) if hit]
        if edges:
            cut_off.append({"region": int(lab), "edges": edges, "pixel_centre": [int(us.mean()), int(vs.mean())]})
            labels[labels == lab] = 0
    ok &= labels > 0
    # Parts split apart above that lie in ONE plane are one box (a QR label pinching it, a flap seam): they get one
    # box number. They stay separate regions, so no grasp straddles the line between them (if they WERE two
    # identical boxes lying perfectly level, the cups still never sit on both).
    same_box = [[int(a), int(b)] for a, b in split_pairs
                if (labels == a).any() and (labels == b).any() and coplanar(points, labels, a, b)]
    score = np.where(ok, np.clip(1.0 - rms / flat_limit, 0.05, 1.0) * np.cos(np.radians(tilt)), 0.0)
    counts = {
        "valid_px": int(valid.sum()), "complete": int(complete.sum()),
        "flat": int((complete & flat).sum()), "upright": int((complete & flat & upright).sum()),
        "graspable": int(ok.sum()), "regions": int(len(np.unique(labels[ok]))),
        "table_found": table is not None, "window_px": radius_px, "cut_off_at_image_edge": cut_off,
        "same_box": same_box,
    }
    return SurfaceMap(points, normals, rms, score, labels.astype(np.int32), radius_px, table, counts)


def object_tilts(surface: SurfaceMap, level_tol_deg: float = 5.0) -> list[dict]:
    """Tilt of every graspable region's top surface relative to the table / bin floor.

    The reference "up" is the table plane's normal when one was found (so a camera or bin
    that is not level does not count as tilt), otherwise +Z of the planning frame.
    pitch = slope along the reference X axis, roll = slope along Y (deg): positive pitch means
    the surface rises towards +X (tan(pitch) mm per mm), positive roll rises towards +Y.
    tilt = total angle between the surface normal and "up".
    """
    up = surface.table[0] if surface.table is not None else np.array([0.0, 0.0, 1.0])
    # frame with Z = up and X = planning X projected into the table plane
    x = np.array([1.0, 0.0, 0.0]) - up[0] * up
    x /= np.linalg.norm(x)
    F = np.column_stack([x, np.cross(up, x), up])           # columns: reference axes
    out = []
    for lab in np.unique(surface.labels[surface.labels > 0]):
        pts = surface.points[surface.labels == lab]
        c = pts.mean(axis=0)
        n = np.linalg.svd(pts - c, full_matrices=False)[2][2]  # plane fit over the whole region
        n = n if n @ up > 0 else -n
        nl = F.T @ n                                          # normal in the reference frame
        tilt = float(np.degrees(np.arccos(np.clip(nl[2], -1, 1))))
        out.append({
            "region": int(lab), "centre_mm": np.round(c, 1).tolist(), "points": int(len(pts)),
            "tilt_deg": round(tilt, 2),
            "pitch_deg": round(float(np.degrees(np.arctan2(-nl[0], nl[2]))), 2),
            "roll_deg": round(float(np.degrees(np.arctan2(-nl[1], nl[2]))), 2),
            "tilted": tilt > level_tol_deg,
            "reference": "table plane" if surface.table is not None else "planning frame +Z",
        })
    return out
