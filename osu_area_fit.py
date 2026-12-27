#!/usr/bin/env python3
"""
osu-area-fit: Inverse-problem tablet area, aspect ratio, rotation, and offset
optimizer from osu! replays (.osr + .osu).

Zero external dependencies (Python 3.9+ stdlib only).
"""

import argparse
import hashlib
import json
import lzma
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Pure-Python 2x2 Linear Algebra & Exact Polar Decomposition
# ---------------------------------------------------------------------------

def solve_2x2_ols(X: List[Tuple[float, float]], Y: List[Tuple[float, float]]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Fit Y ≈ X @ B^T via ordinary least squares, returning 2x2 matrix B = [[b00, b01], [b10, b11]]
    such that y_x ≈ b00*x_x + b01*x_y, y_y ≈ b10*x_x + b11*x_y.
    """
    sxx = sxy = syy = 0.0
    tx0 = ty0 = tx1 = ty1 = 0.0
    for (x0, x1), (y0, y1) in zip(X, Y):
        sxx += x0 * x0
        sxy += x0 * x1
        syy += x1 * x1
        tx0 += x0 * y0
        ty0 += x1 * y0
        tx1 += x0 * y1
        ty1 += x1 * y1
    det = sxx * syy - sxy * sxy
    if abs(det) < 1e-12:
        return ((0.0, 0.0), (0.0, 0.0))
    inv_det = 1.0 / det
    ixx = syy * inv_det
    ixy = -sxy * inv_det
    iyy = sxx * inv_det
    b00 = ixx * tx0 + ixy * ty0
    b01 = ixy * tx0 + iyy * ty0
    b10 = ixx * tx1 + ixy * ty1
    b11 = ixy * tx1 + iyy * ty1
    return ((b00, b01), (b10, b11))


def solve_3x3_affine(O: List[Tuple[float, float]], C: List[Tuple[float, float]]) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], Tuple[float, float]]:
    """Fit C ≈ A @ O + b via 3x3 normal equations (centered at playfield center)."""
    # Normal matrix G (3x3) and RHS R0, R1 (3)
    G = [[0.0] * 3 for _ in range(3)]
    R0 = [0.0, 0.0, 0.0]
    R1 = [0.0, 0.0, 0.0]
    for (ox, oy), (cx, cy) in zip(O, C):
        v = (ox, oy, 1.0)
        for i in range(3):
            R0[i] += v[i] * cx
            R1[i] += v[i] * cy
            for j in range(3):
                G[i][j] += v[i] * v[j]

    def gauss3(mat, rhs):
        a = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(a[r][col]))
            a[col], a[piv] = a[piv], a[col]
            if abs(a[col][col]) < 1e-12:
                return [0.0, 0.0, 0.0]
            div = a[col][col]
            for j in range(col, 4):
                a[col][j] /= div
            for r in range(3):
                if r != col:
                    f = a[r][col]
                    for j in range(col, 4):
                        a[r][j] -= f * a[col][j]
        return [a[i][3] for i in range(3)]

    w0 = gauss3(G, R0)
    w1 = gauss3(G, R1)
    return ((w0[0], w0[1]), (w1[0], w1[1])), (w0[2], w1[2])


def polar_decompose_2x2(M: Tuple[Tuple[float, float], Tuple[float, float]]) -> Dict[str, float]:
    """
    Exact closed-form 2x2 polar decomposition M = R(theta) @ S where R is proper rotation
    and S is symmetric positive-definite.
    In osu! screen coords (+X right, +Y down):
      R(theta) = [[cos(t), -sin(t)], [sin(t), cos(t)]]
      theta > 0 => clockwise rotation on screen.
    """
    a, b = M[0]
    c, d = M[1]
    # For M = R @ S with det(M) > 0:
    # R = [[cos, -sin], [sin, cos]] satisfies R^T M symmetric =>
    # -sin*a + cos*c = cos*b + sin*d  =>  tan(theta) = (c - b) / (a + d)
    theta_rad = math.atan2(c - b, a + d)
    ct = math.cos(theta_rad)
    st = math.sin(theta_rad)
    # S = R^T @ M
    s00 = ct * a + st * c
    s01 = ct * b + st * d
    s10 = -st * a + ct * c
    s11 = -st * b + ct * d
    shear = 0.5 * (s01 + s10)
    return {
        "sx": s00,
        "sy": s11,
        "shear": shear,
        "rot_deg": math.degrees(theta_rad),
    }


def solve_2x2_robust(
    X: List[Tuple[float, float]],
    E: List[Tuple[float, float]],
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], List[float], int]:
    """
    Robust MM-style IRLS (4 Huber steps -> 3 Tukey biweight steps, c=4.685*MAD).
    Keeps genuine near-misses at high weight while rejecting gross misreads/notelock.
    """
    n = len(X)
    if n < 6:
        return ((0.0, 0.0), (0.0, 0.0)), [1.0] * n, 0
    w = [1.0] * n
    B = ((0.0, 0.0), (0.0, 0.0))
    for step in range(7):
        sxx = sxy = syy = tx0 = ty0 = tx1 = ty1 = 0.0
        for i in range(n):
            wi = w[i]
            if wi <= 0.0:
                continue
            x0, x1 = X[i]
            y0, y1 = E[i]
            sxx += wi * x0 * x0
            sxy += wi * x0 * x1
            syy += wi * x1 * x1
            tx0 += wi * x0 * y0
            ty0 += wi * x1 * y0
            tx1 += wi * x0 * y1
            ty1 += wi * x1 * y1
        det = sxx * syy - sxy * sxy
        if abs(det) < 1e-12:
            break
        inv_det = 1.0 / det
        ixx, ixy, iyy = syy * inv_det, -sxy * inv_det, sxx * inv_det
        B = (
            (ixx * tx0 + ixy * ty0, ixy * tx0 + iyy * ty0),
            (ixx * tx1 + ixy * ty1, ixy * tx1 + iyy * ty1),
        )
        res = [
            math.hypot(
                E[i][0] - (B[0][0] * X[i][0] + B[0][1] * X[i][1]),
                E[i][1] - (B[1][0] * X[i][0] + B[1][1] * X[i][1]),
            )
            for i in range(n)
        ]
        sigma = max(1.4826 * statistics.median(res), 1.0)
        if step < 4:
            c = 1.345 * sigma
            w = [1.0 if r <= c else c / r for r in res]
        else:
            c = 4.685 * sigma
            w = [((1.0 - (r / c) ** 2) ** 2) if r < c else 0.0 for r in res]
    outliers = sum(1 for wi in w if wi < 0.1)
    return B, w, outliers


def trimmed_mean(vals: List[float], frac: float = 0.1) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = int(len(s) * frac)
    core = s[k : len(s) - k] if len(s) - 2 * k >= 1 else s
    return sum(core) / len(core)


def bootstrap_polar(
    X: List[Tuple[float, float]],
    E: List[Tuple[float, float]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """Fit E = B @ X via robust Huber+Tukey IRLS, M = I + B, polar-decompose, and bootstrap 95% CIs."""
    n = len(X)
    if n < 10:
        return {
            "n": n, "outliers": 0, "sx": 1.0, "sy": 1.0, "shear": 0.0, "rot_deg": 0.0,
            "sx_ci": (1.0, 1.0), "sy_ci": (1.0, 1.0), "rot_ci": (0.0, 0.0),
        }
    B, w, outliers = solve_2x2_robust(X, E)
    M = ((1.0 + B[0][0], B[0][1]), (B[1][0], 1.0 + B[1][1]))
    pt = polar_decompose_2x2(M)

    rng = random.Random(seed)
    bsx, bsy, bth = [], [], []
    for _ in range(n_boot):
        sxx = sxy = syy = tx0 = ty0 = tx1 = ty1 = 0.0
        for _k in range(n):
            idx = rng.randrange(n)
            wi = w[idx]
            if wi <= 0.0:
                continue
            x0, x1 = X[idx]
            y0, y1 = E[idx]
            sxx += wi * x0 * x0
            sxy += wi * x0 * x1
            syy += wi * x1 * x1
            tx0 += wi * x0 * y0
            ty0 += wi * x1 * y0
            tx1 += wi * x0 * y1
            ty1 += wi * x1 * y1
        det = sxx * syy - sxy * sxy
        if abs(det) < 1e-12:
            continue
        inv_det = 1.0 / det
        ixx, ixy, iyy = syy * inv_det, -sxy * inv_det, sxx * inv_det
        b00 = ixx * tx0 + ixy * ty0
        b01 = ixy * tx0 + iyy * ty0
        b10 = ixx * tx1 + ixy * ty1
        b11 = ixy * tx1 + iyy * ty1
        pd = polar_decompose_2x2(((1.0 + b00, b01), (b10, 1.0 + b11)))
        bsx.append(pd["sx"])
        bsy.append(pd["sy"])
        bth.append(pd["rot_deg"])

    bsx.sort()
    bsy.sort()
    bth.sort()

    def pct(arr, p):
        if not arr:
            return 0.0
        k = max(0, min(len(arr) - 1, int(round(p * (len(arr) - 1)))))
        return arr[k]

    return {
        "n": n,
        "outliers": outliers,
        "sx": pt["sx"],
        "sy": pt["sy"],
        "shear": pt["shear"],
        "rot_deg": pt["rot_deg"],
        "sx_ci": (pct(bsx, 0.025), pct(bsx, 0.975)),
        "sy_ci": (pct(bsy, 0.025), pct(bsy, 0.975)),
        "rot_ci": (pct(bth, 0.025), pct(bth, 0.975)),
    }


# ---------------------------------------------------------------------------
# .osr & .osu Parsers
# ---------------------------------------------------------------------------

def _read_uleb128(data: bytes, pos: int) -> Tuple[int, int]:
    result, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def _read_str(data: bytes, pos: int) -> Tuple[str, int]:
    b = data[pos]
    pos += 1
    if b == 0:
        return "", pos
    n, pos = _read_uleb128(data, pos)
    return data[pos : pos + n].decode("utf-8", errors="replace"), pos + n


def parse_osr(path: Path) -> Optional[Dict]:
    data = path.read_bytes()
    if len(data) < 60:
        return None
    pos = 0
    mode = data[pos]
    pos += 1
    if mode != 0:  # osu!standard only
        return None
    ver = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    bm_md5, pos = _read_str(data, pos)
    player, pos = _read_str(data, pos)
    rep_md5, pos = _read_str(data, pos)
    c300, c100, c50, cgeki, ckatu, cmiss = struct.unpack_from("<HHHHHH", data, pos)
    pos += 12
    score, max_combo = struct.unpack_from("<IH", data, pos)
    pos += 6
    perfect = data[pos]
    pos += 1
    mods = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    _life, pos = _read_str(data, pos)
    ts = struct.unpack_from("<Q", data, pos)[0]
    pos += 8
    lzma_len = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    if lzma_len == 0 or pos + lzma_len > len(data):
        return None
    try:
        raw = lzma.decompress(data[pos : pos + lzma_len]).decode("ascii", errors="ignore")
    except Exception:
        return None
    frames = []
    t = 0
    for tok in raw.split(","):
        if not tok:
            continue
        parts = tok.split("|")
        if len(parts) != 4:
            continue
        w = int(parts[0])
        if w == -12345:
            continue
        t += w
        frames.append((t, float(parts[1]), float(parts[2]), int(parts[3])))
    if len(frames) < 20:
        return None
    return {
        "path": str(path),
        "version": ver,
        "bm_md5": bm_md5.lower(),
        "player": player,
        "mods": mods,
        "c300": c300,
        "c100": c100,
        "c50": c50,
        "cmiss": cmiss,
        "max_combo": max_combo,
        "frames": frames,
    }


def parse_osu(path: Path) -> Dict:
    title = artist = version = ""
    cs = od = ar = 5.0
    objs = []
    sec = ""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("//"):
                continue
            if s.startswith("[") and s.endswith("]"):
                sec = s[1:-1]
                continue
            if sec == "Metadata" and ":" in s:
                k, v = s.split(":", 1)
                if k == "Title":
                    title = v.strip()
                elif k == "Artist":
                    artist = v.strip()
                elif k == "Version":
                    version = v.strip()
            elif sec == "Difficulty" and ":" in s:
                k, v = s.split(":", 1)
                if k == "CircleSize":
                    cs = float(v)
                elif k == "OverallDifficulty":
                    od = float(v)
                elif k == "ApproachRate":
                    ar = float(v)
            elif sec == "HitObjects":
                parts = s.split(",")
                if len(parts) >= 4:
                    x, y, t, typ = float(parts[0]), float(parts[1]), int(parts[2]), int(parts[3])
                    if not (typ & 8):  # skip spinners
                        objs.append((t, x, y, "slider" if (typ & 2) else "circle"))
    return {"title": title, "artist": artist, "version": version, "cs": cs, "od": od, "ar": ar, "objs": objs}


# ---------------------------------------------------------------------------
# Velocity-Minimum Settling Point Extraction & Jump Analysis
# ---------------------------------------------------------------------------

def compute_frame_speeds(frames: List[Tuple[int, float, float, int]]) -> List[float]:
    """Central-difference smoothed cursor speed in osu!px / ms."""
    n = len(frames)
    if n == 0:
        return []
    if n == 1:
        return [0.0]
    raw_v = [0.0] * n
    for i in range(n):
        i0 = max(0, i - 1)
        i1 = min(n - 1, i + 1)
        dt = frames[i1][0] - frames[i0][0]
        if dt > 0:
            raw_v[i] = math.hypot(frames[i1][1] - frames[i0][1], frames[i1][2] - frames[i0][2]) / dt
    # 3-point moving average to suppress single-frame polling jitter
    smooth_v = [0.0] * n
    for i in range(n):
        i0 = max(0, i - 1)
        i1 = min(n - 1, i + 1)
        smooth_v[i] = sum(raw_v[i0 : i1 + 1]) / (i1 - i0 + 1)
    return smooth_v


def extract_settling_point(
    frames: List[Tuple[int, float, float, int]],
    speeds: List[float],
    start_idx: int,
    t_center: int,
    ox: float,
    oy: float,
    radius: float,
    half_win_ms: int = 45,
    max_r_mult: float = 1.5,
) -> Tuple[float, float, float, int]:
    """
    Find the local cursor velocity minimum near (t_center, ox, oy) within +-half_win_ms
    where cursor is within max_r_mult * radius of the circle center.
    Returns (sx, sy, v_min, dt_from_center).
    """
    n = len(frames)
    lo = start_idx
    while lo > 0 and frames[lo][0] > t_center - half_win_ms:
        lo -= 1
    hi = start_idx
    while hi < n - 1 and frames[hi][0] < t_center + half_win_ms:
        hi += 1

    best_score = 1e18
    best = (frames[start_idx][1], frames[start_idx][2], speeds[start_idx], frames[start_idx][0] - t_center)
    max_r = radius * max_r_mult
    for i in range(lo, hi + 1):
        t, x, y, _ = frames[i]
        d = math.hypot(x - ox, y - oy)
        if d > max_r:
            continue
        v = speeds[i]
        score = v + 0.001 * abs(t - t_center)
        if score < best_score:
            best_score = score
            best = (x, y, v, t - t_center)
    return best


def find_frame_index(frames: List[Tuple[int, float, float, int]], target_t: int) -> int:
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid][0] < target_t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def format_mods(mods: int) -> str:
    tags = []
    if mods & 2: tags.append("EZ")
    if mods & 8: tags.append("HD")
    if mods & 16: tags.append("HR")
    if mods & 512: tags.append("NC")
    elif mods & 64: tags.append("DT")
    if mods & 256: tags.append("HT")
    if mods & 1024: tags.append("FL")
    return "".join(tags)


def extract_jump_samples(
    bm: Dict,
    rep: Dict,
    min_jump_px: float = 60.0,
    min_dt_ms: int = 130,
    circles_only: bool = True,
    include_misses: bool = True,
) -> Tuple[List[Dict], Dict]:
    """
    Match replay taps (plus near-miss aim attempts) to beatmap objects and extract
    pure snap-jump samples (excluding sliders and streams by default), scaling time
    windows by DT/HT clock rate so thresholds stay invariant in real time.
    """
    mods = rep["mods"]
    hr = bool(mods & 16)
    ez = bool(mods & 2)
    rate = 1.5 if (mods & 64) else (0.75 if (mods & 256) else 1.0)
    cs = min(10.0, bm["cs"] * 1.3) if hr else (bm["cs"] * 0.5 if ez else bm["cs"])
    od = min(10.0, bm["od"] * 1.4) if hr else (bm["od"] * 0.5 if ez else bm["od"])
    radius = 54.4 - 4.48 * cs
    w50 = 200.0 - 10.0 * od
    hit_win_bm = int(round(45 * rate))
    miss_win_bm = int(round(65 * rate))
    miss_settle_bm = int(round(35 * rate))
    min_dt_bm = min_dt_ms * rate
    max_dt_bm = 650.0 * rate

    frames = rep["frames"]
    speeds = compute_frame_speeds(frames)
    last_frame_t = frames[-1][0]

    presses = []
    prev_k = 0
    for fi, (t, x, y, k) in enumerate(frames):
        cur = k & 3
        np_k = cur & (~prev_k)
        if np_k & 1:
            presses.append((fi, t, x, y))
        if np_k & 2:
            presses.append((fi, t, x, y))
        prev_k = cur

    used = set()
    hits = {}
    errs_ms = []
    miss_included = 0
    for idx, (ot, ox, oy, otype) in enumerate(bm["objs"]):
        if ot > last_frame_t:
            break
        if hr:
            oy = 384.0 - oy
        matched = False
        for pi, (fi, pt, px, py) in enumerate(presses):
            if pi in used:
                continue
            if pt < ot - w50:
                continue
            if pt > ot + w50:
                break
            if math.hypot(px - ox, py - oy) <= radius + 0.5:
                used.add(pi)
                sx, sy, v_min, dt_settle = extract_settling_point(
                    frames, speeds, fi, pt, ox, oy, radius, half_win_ms=hit_win_bm
                )
                err_ms = (pt - ot) / rate
                errs_ms.append(err_ms)
                hits[idx] = {
                    "idx": idx, "ot": ot, "ox": ox, "oy": oy, "otype": otype,
                    "pt": pt, "px": px, "py": py, "v_tap": speeds[fi],
                    "sx": sx, "sy": sy, "v_min": v_min, "dt_settle": dt_settle,
                    "err_ms": err_ms, "missed": False,
                }
                matched = True
                break
        if not matched and include_misses:
            fi = find_frame_index(frames, ot)
            # Find closest approach within +-65ms real time; include only genuine aim attempts (<= 2.5*R)
            lo = fi
            while lo > 0 and frames[lo][0] > ot - miss_win_bm:
                lo -= 1
            hi = fi
            while hi < len(frames) - 1 and frames[hi][0] < ot + miss_win_bm:
                hi += 1
            best_i = fi
            best_d = 1e18
            for i in range(lo, hi + 1):
                d = math.hypot(frames[i][1] - ox, frames[i][2] - oy)
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_d <= 2.5 * radius:
                t_c, cx, cy, _ = frames[best_i]
                sx, sy, v_min, dt_settle = extract_settling_point(
                    frames, speeds, best_i, t_c, ox, oy, radius, half_win_ms=miss_settle_bm, max_r_mult=2.5
                )
                hits[idx] = {
                    "idx": idx, "ot": ot, "ox": ox, "oy": oy, "otype": otype,
                    "pt": t_c, "px": cx, "py": cy, "v_tap": speeds[best_i],
                    "sx": sx, "sy": sy, "v_min": v_min, "dt_settle": dt_settle,
                    "err_ms": 0.0, "missed": True,
                }
                miss_included += 1

    samples = []
    for idx, h in hits.items():
        if (idx - 1) not in hits:
            continue
        if circles_only and h["otype"] != "circle":
            continue
        p = hits[idx - 1]
        dt_obj = h["ot"] - p["ot"]
        dpx = h["ox"] - p["ox"]
        dpy = h["oy"] - p["oy"]
        jump_d = math.hypot(dpx, dpy)
        if jump_d < min_jump_px or dt_obj < min_dt_bm or dt_obj > max_dt_bm:
            continue
        ux, uy = dpx / jump_d, dpy / jump_d
        ex_tap, ey_tap = h["px"] - h["ox"], h["py"] - h["oy"]
        proj_tap = ex_tap * ux + ey_tap * uy
        perp_tap = ux * ey_tap - uy * ex_tap
        ex_set, ey_set = h["sx"] - h["ox"], h["sy"] - h["oy"]
        proj_set = ex_set * ux + ey_set * uy
        perp_set = ux * ey_set - uy * ex_set

        samples.append({
            "ox": h["ox"], "oy": h["oy"],
            "dpx": dpx, "dpy": dpy, "jump_d": jump_d,
            "ex_tap": ex_tap, "ey_tap": ey_tap, "proj_tap": proj_tap, "perp_tap": perp_tap,
            "ex_set": ex_set, "ey_set": ey_set, "proj_set": proj_set, "perp_set": perp_set,
            "v_min": h["v_min"], "v_tap": h["v_tap"],
            "settled": True, "missed": h["missed"],
            "err_ms": h["err_ms"],
        })

    ur = statistics.pstdev(errs_ms) * 10.0 if len(errs_ms) > 1 else 0.0
    mean_off = statistics.mean(errs_ms) if errs_ms else 0.0
    meta = {
        "title": f"{bm['artist']} - {bm['title']} [{bm['version']}]",
        "cs": cs, "od": od, "matched": len(hits), "total": len(bm["objs"]),
        "miss_included": miss_included,
        "ur": ur, "mean_offset_ms": mean_off, "jumps": len(samples),
        "settled_jumps": len(samples),
    }
    return samples, meta


# ---------------------------------------------------------------------------
# Auto-Discovery: osu!lazer, osu!stable, framework.ini, OpenTabletDriver
# ---------------------------------------------------------------------------

def detect_osu_lazer_dir() -> Optional[Path]:
    candidates = [
        Path.home() / ".local/share/osu",
        Path.home() / "Library/Application Support/osu",
        Path(os.environ.get("APPDATA", "")) / "osu",
    ]
    for cfg_dir in candidates:
        storage_ini = cfg_dir / "storage.ini"
        if storage_ini.is_file():
            for line in storage_ini.read_text(errors="ignore").splitlines():
                if line.strip().startswith("FullPath"):
                    val = line.split("=", 1)[1].strip()
                    p = Path(val)
                    if (p / "files").is_dir():
                        return p
        if (cfg_dir / "files").is_dir():
            return cfg_dir
    return None


def detect_monitor_resolution(osu_dir: Optional[Path]) -> Tuple[int, int]:
    if osu_dir:
        fw = osu_dir / "framework.ini"
        if fw.is_file():
            for line in fw.read_text(errors="ignore").splitlines():
                if line.strip().startswith("SizeFullscreen"):
                    val = line.split("=", 1)[1].strip()
                    if "x" in val:
                        try:
                            w, h = val.split("x", 1)
                            return int(w), int(h)
                        except ValueError:
                            pass
    return 1920, 1080


def detect_otd_settings(otd_path: Optional[Path] = None) -> Optional[Dict[str, float]]:
    paths = [otd_path] if otd_path else [
        Path.home() / ".config/OpenTabletDriver/settings.json",
        Path(os.environ.get("LOCALAPPDATA", "")) / "OpenTabletDriver/settings.json",
        Path.home() / "Library/Application Support/OpenTabletDriver/settings.json",
    ]
    for p in paths:
        if p and p.is_file():
            try:
                cfg = json.loads(p.read_text(encoding="utf-8"))
                profiles = cfg.get("Profiles", [])
                if profiles:
                    am = profiles[0].get("AbsoluteModeSettings", {}).get("Tablet", {})
                    if am.get("Width") and am.get("Height"):
                        return {
                            "width": float(am["Width"]),
                            "height": float(am["Height"]),
                            "x_offset": float(am.get("Position", {}).get("X", 0.0)),
                            "y_offset": float(am.get("Position", {}).get("Y", 0.0)),
                            "rotation": float(am.get("Rotation", 0.0)),
                            "source": str(p),
                        }
            except Exception:
                pass
    return None


def scan_lazer_replays(osu_dir: Path, latest: int = 8, max_age_hours: float = 72.0) -> List[Tuple[Path, Path]]:
    files_dir = osu_dir / "files"
    now = time.time()
    cutoff = now - max_age_hours * 3600.0
    osr_candidates = []

    for root, _, files in os.walk(files_dir):
        for fn in files:
            p = Path(root) / fn
            try:
                st = p.stat()
                if st.st_mtime < cutoff or st.st_size < 1500 or st.st_size > 2_000_000:
                    continue
                with p.open("rb") as fp:
                    head = fp.read(44)
                if len(head) >= 40 and head[0] == 0 and head[5] == 0x0B and head[6] == 32:
                    md5 = head[7:39].decode("ascii", errors="ignore").lower()
                    osr_candidates.append((st.st_mtime, p, md5))
            except Exception:
                pass

    osr_candidates.sort(reverse=True)
    selected = osr_candidates[:latest]
    needed_md5 = {m for _, _, m in selected}
    if not needed_md5:
        return []

    md5_to_osu: Dict[str, Path] = {}
    for root, _, files in os.walk(files_dir):
        for fn in files:
            p = Path(root) / fn
            try:
                st = p.stat()
                if st.st_size < 400 or st.st_size > 300_000:
                    continue
                with p.open("rb") as fp:
                    head = fp.read(20)
                if not head.startswith(b"osu file format"):
                    continue
                h = hashlib.md5(p.read_bytes()).hexdigest().lower()
                if h in needed_md5:
                    md5_to_osu[h] = p
                    if len(md5_to_osu) == len(needed_md5):
                        break
            except Exception:
                pass
        if len(md5_to_osu) == len(needed_md5):
            break

    return [(p, md5_to_osu[m]) for _, p, m in selected if m in md5_to_osu]


# ---------------------------------------------------------------------------
# Full Analysis Aggregator
# ---------------------------------------------------------------------------

def run_full_analysis(
    samples: List[Dict],
    replay_metas: List[Dict],
    width_mm: float,
    height_mm: float,
    rotation_deg: float,
    x_offset: float,
    y_offset: float,
    screen_w: int,
    screen_h: int,
    n_boot: int = 1000,
) -> Dict:
    settled = [s for s in samples if s["settled"]]
    primary = settled if len(settled) >= 30 else samples
    mode_label = "Velocity-Min Settling Point" if len(settled) >= 30 else "Tap-Time (Fallback)"

    # 1. Primary (Settling-Point) Polar Fit
    X_pri = [(s["dpx"], s["dpy"]) for s in primary]
    E_pri = [(s["ex_set"], s["ey_set"]) for s in primary]
    fit_settle = bootstrap_polar(X_pri, E_pri, n_boot=n_boot)

    # 2. Tap-Time Polar Fit (for comparison)
    X_all = [(s["dpx"], s["dpy"]) for s in samples]
    E_tap = [(s["ex_tap"], s["ey_tap"]) for s in samples]
    fit_tap = bootstrap_polar(X_all, E_tap, n_boot=min(n_boot, 400))

    # 3. Distance-Stratified Fit (Medium 60-180px vs Long 180px+)
    med = [s for s in primary if s["jump_d"] < 180.0]
    lng = [s for s in primary if s["jump_d"] >= 180.0]
    fit_med = bootstrap_polar([(s["dpx"], s["dpy"]) for s in med], [(s["ex_set"], s["ey_set"]) for s in med], n_boot=500)
    fit_lng = bootstrap_polar([(s["dpx"], s["dpy"]) for s in lng], [(s["ex_set"], s["ey_set"]) for s in lng], n_boot=500)

    # 4. Positional Affine Fit (center offset)
    O_c = [(s["ox"] - 256.0, s["oy"] - 192.0) for s in primary]
    C_c = [(s["ox"] + s["ex_set"] - 256.0, s["oy"] + s["ey_set"] - 192.0) for s in primary]
    A_pos, bias_px = solve_3x3_affine(O_c, C_c)
    pos_polar = polar_decompose_2x2(A_pos)

    # 5. Quadrant & Direction breakdowns
    quads = {}
    for qname, pred in [
        ("Top-Left", lambda s: s["ox"] < 256 and s["oy"] < 192),
        ("Top-Right", lambda s: s["ox"] >= 256 and s["oy"] < 192),
        ("Bottom-Left", lambda s: s["ox"] < 256 and s["oy"] >= 192),
        ("Bottom-Right", lambda s: s["ox"] >= 256 and s["oy"] >= 192),
    ]:
        sub = [s for s in primary if pred(s)]
        if sub:
            quads[qname] = {
                "n": len(sub),
                "mean_ex": trimmed_mean([s["ex_set"] for s in sub]),
                "mean_ey": trimmed_mean([s["ey_set"] for s in sub]),
                "proj": trimmed_mean([s["proj_set"] for s in sub]),
                "rms": math.sqrt(statistics.mean(s["ex_set"] ** 2 + s["ey_set"] ** 2 for s in sub)),
            }

    dirs = {}
    for dname, pred in [
        ("Right (+X)", lambda s: s["dpx"] > abs(s["dpy"])),
        ("Left (-X)", lambda s: -s["dpx"] > abs(s["dpy"])),
        ("Down (+Y)", lambda s: s["dpy"] > abs(s["dpx"])),
        ("Up (-Y)", lambda s: -s["dpy"] > abs(s["dpx"])),
    ]:
        sub = [s for s in primary if pred(s)]
        if sub:
            dirs[dname] = {
                "n": len(sub),
                "proj": statistics.mean(s["proj_set"] for s in sub),
                "perp": statistics.mean(s["perp_set"] for s in sub),
                "rms": math.sqrt(statistics.mean(s["ex_set"] ** 2 + s["ey_set"] ** 2 for s in sub)),
            }

    # 6. Physical mm & Recommended Area
    mon_aspect = screen_w / screen_h
    pf_h_mm = height_mm * 0.80
    pf_w_mm = width_mm * (0.80 * (4.0 / 3.0) / mon_aspect)
    px_to_mm_x = pf_w_mm / 512.0
    px_to_mm_y = pf_h_mm / 384.0
    rms_x_px = math.sqrt(statistics.mean(s["ex_set"] ** 2 for s in primary))
    rms_y_px = math.sqrt(statistics.mean(s["ey_set"] ** 2 for s in primary))

    rec_w = width_mm * fit_settle["sx"]
    rec_h = height_mm * fit_settle["sy"]
    rec_rot = (rotation_deg + fit_settle["rot_deg"]) % 360.0
    rec_aspect = rec_w / rec_h if rec_h > 0 else width_mm / height_mm
    # Rotate screen-space center bias into physical tablet coordinates via R(rotation_deg)
    rot_rad = math.radians(rotation_deg)
    bx_mm = bias_px[0] * px_to_mm_x
    by_mm = bias_px[1] * px_to_mm_y
    rec_x_off = x_offset + (bx_mm * math.cos(rot_rad) - by_mm * math.sin(rot_rad))
    rec_y_off = y_offset + (bx_mm * math.sin(rot_rad) + by_mm * math.cos(rot_rad))

    # Tap-timing vs Spatial separation metric
    mean_proj_tap = statistics.mean(s["proj_tap"] for s in samples)
    mean_proj_set = statistics.mean(s["proj_set"] for s in primary)
    reach_drop_pct = (fit_lng["sy"] - fit_med["sy"]) * 100.0 if (med and lng) else 0.0

    return {
        "mode": mode_label,
        "replays": replay_metas,
        "total_jumps": len(samples),
        "settled_jumps": len(settled),
        "current": {
            "width": width_mm, "height": height_mm,
            "aspect": width_mm / height_mm, "rotation": rotation_deg,
            "x_offset": x_offset, "y_offset": y_offset,
            "screen_w": screen_w, "screen_h": screen_h,
            "monitor_aspect": mon_aspect,
        },
        "recommended": {
            "width": rec_w, "height": rec_h,
            "aspect": rec_aspect, "rotation": rec_rot,
            "rotation_int": int(round(rec_rot)) % 360,
            "x_offset": rec_x_off, "y_offset": rec_y_off,
        },
        "fit_settle": fit_settle,
        "fit_tap": fit_tap,
        "fit_med": fit_med,
        "fit_lng": fit_lng,
        "pos_fit": {"sx": pos_polar["sx"], "sy": pos_polar["sy"], "rot_deg": pos_polar["rot_deg"], "bias_px": bias_px},
        "quads": quads,
        "dirs": dirs,
        "physical": {
            "pf_w_mm": pf_w_mm, "pf_h_mm": pf_h_mm,
            "rms_x_px": rms_x_px, "rms_y_px": rms_y_px,
            "rms_x_mm": rms_x_px * px_to_mm_x, "rms_y_mm": rms_y_px * px_to_mm_y,
            "mean_proj_tap_px": mean_proj_tap,
            "mean_proj_settle_px": mean_proj_set,
            "reach_drop_pct": reach_drop_pct,
        },
    }


# ---------------------------------------------------------------------------
# Shareable 1200x675 Dark-Mode SVG Report Card Generator
# ---------------------------------------------------------------------------

def render_report_svg(res: Dict) -> str:
    cur = res["current"]
    rec = res["recommended"]
    fs = res["fit_settle"]
    quads = res["quads"]

    pf_x, pf_y, pf_w, pf_h = 56, 108, 512, 384
    q_centers = {
        "Top-Left": (pf_x + 128, pf_y + 96),
        "Top-Right": (pf_x + 384, pf_y + 96),
        "Bottom-Left": (pf_x + 128, pf_y + 288),
        "Bottom-Right": (pf_x + 384, pf_y + 288),
    }

    grid_svg = []
    for gx in range(128, 512, 128):
        grid_svg.append(f'<line x1="{pf_x+gx}" y1="{pf_y}" x2="{pf_x+gx}" y2="{pf_y+pf_h}" stroke="#23202a" stroke-width="1"/>')
    for gy in range(96, 384, 96):
        grid_svg.append(f'<line x1="{pf_x}" y1="{pf_y+gy}" x2="{pf_x+pf_w}" y2="{pf_y+gy}" stroke="#23202a" stroke-width="1"/>')

    quad_svg = []
    vec_scale = 18.0
    for qname, (cx, cy) in q_centers.items():
        q = quads.get(qname)
        if not q:
            continue
        proj = q["proj"]
        col = "#ff66aa" if proj < -0.5 else ("#66e6a3" if proj > 0.5 else "#e5e1eb")
        mk = "a-pink" if proj < -0.5 else ("a-mint" if proj > 0.5 else "a-w")
        ex2 = cx + q["mean_ex"] * vec_scale
        ey2 = cy + q["mean_ey"] * vec_scale
        quad_svg.append(f'<circle cx="{cx}" cy="{cy}" r="22" fill="#1c1824" stroke="#f4f2f7" stroke-opacity="0.32" stroke-width="2"/>')
        quad_svg.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="#9890a6"/>')
        quad_svg.append(f'<line x1="{cx}" y1="{cy}" x2="{ex2:.1f}" y2="{ey2:.1f}" stroke="{col}" stroke-width="2.5" stroke-linecap="round" marker-end="url(#{mk})"/>')
        quad_svg.append(f'<text x="{cx}" y="{cy+44}" text-anchor="middle" fill="{col}" font-family="monospace" font-size="12">{proj:+.2f}px</text>')

    dw = rec["width"] - cur["width"]
    dh = rec["height"] - cur["height"]
    drot = fs["rot_deg"]
    rot_int = rec["rotation_int"]

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="560" viewBox="0 0 1080 560">
  <defs>
    <marker id="a-pink" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#ff66aa"/></marker>
    <marker id="a-mint" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#66e6a3"/></marker>
    <marker id="a-w" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#e5e1eb"/></marker>
  </defs>
  <rect width="1080" height="560" fill="#141218"/>

  <!-- Minimal Header -->
  <circle cx="68" cy="54" r="10" fill="none" stroke="#ff66aa" stroke-width="3"/>
  <text x="90" y="61" fill="#f4f2f7" font-family="Inter, system-ui, sans-serif" font-size="20" font-weight="700">osu-area-fit</text>
  <text x="1024" y="60" text-anchor="end" fill="#8a8299" font-family="monospace" font-size="13">{len(res["replays"])} replays · N={fs["n"]}</text>

  <!-- Playfield -->
  <rect x="{pf_x}" y="{pf_y}" width="{pf_w}" height="{pf_h}" fill="none" stroke="#322c3d" stroke-width="1"/>
  {"".join(grid_svg)}
  <line x1="{pf_x+256}" y1="{pf_y}" x2="{pf_x+256}" y2="{pf_y+pf_h}" stroke="#322c3d" stroke-width="1"/>
  <line x1="{pf_x}" y1="{pf_y+192}" x2="{pf_x+pf_w}" y2="{pf_y+192}" stroke="#322c3d" stroke-width="1"/>
  {"".join(quad_svg)}

  <!-- Right: Unconstrained Optimal Values -->
  <text x="630" y="160" fill="#8a8299" font-family="Inter, system-ui, sans-serif" font-size="13">Width</text>
  <text x="630" y="196" fill="#ffffff" font-family="monospace" font-size="28" font-weight="700">{rec["width"]:.2f}</text>
  <text x="722" y="196" fill="#8a8299" font-family="monospace" font-size="14">mm (rec {dw:+.2f})</text>

  <text x="630" y="246" fill="#8a8299" font-family="Inter, system-ui, sans-serif" font-size="13">Height</text>
  <text x="630" y="282" fill="#ffffff" font-family="monospace" font-size="28" font-weight="700">{rec["height"]:.2f}</text>
  <text x="722" y="282" fill="#8a8299" font-family="monospace" font-size="14">mm (rec {dh:+.2f})</text>

  <text x="630" y="332" fill="#8a8299" font-family="Inter, system-ui, sans-serif" font-size="13">Rotation</text>
  <text x="630" y="368" fill="#ffffff" font-family="monospace" font-size="28" font-weight="700">{rot_int}°</text>
  <text x="714" y="368" fill="#8a8299" font-family="monospace" font-size="14">(rec {drot:+.2f}°)</text>

  <text x="630" y="418" fill="#8a8299" font-family="Inter, system-ui, sans-serif" font-size="13">Offset</text>
  <text x="630" y="450" fill="#e5e1eb" font-family="monospace" font-size="20">{rec["x_offset"]:.2f}, {rec["y_offset"]:.2f} mm</text>

  <line x1="630" y1="472" x2="1024" y2="472" stroke="#23202a" stroke-width="1"/>
  <text x="630" y="494" fill="#6c647a" font-family="monospace" font-size="12">sx {fs["sx"]:.4f} [{fs["sx_ci"][0]:.4f}, {fs["sx_ci"][1]:.4f}]</text>
  <text x="630" y="514" fill="#6c647a" font-family="monospace" font-size="12">sy {fs["sy"]:.4f} [{fs["sy_ci"][0]:.4f}, {fs["sy_ci"][1]:.4f}]</text>
</svg>'''
    return svg


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Mathematically estimate optimal osu! tablet area, aspect ratio, rotation, and offset from replays.")
    ap.add_argument("--osu-dir", type=Path, help="Path to osu!lazer data directory (auto-detected if omitted)")
    ap.add_argument("--latest", type=int, default=8, help="Number of latest replays to scan (default: 8)")
    ap.add_argument("--hours", type=float, default=72.0, help="Lookback window in hours for auto-scan (default: 72)")
    ap.add_argument("--otd-config", type=Path, help="Path to OpenTabletDriver settings.json")
    ap.add_argument("--width", type=float, help="Current tablet area width in mm")
    ap.add_argument("--height", type=float, help="Current tablet area height in mm")
    ap.add_argument("--rotation", type=float, help="Current tablet rotation in degrees")
    ap.add_argument("--x-offset", type=float, default=0.0, help="Current X offset in mm")
    ap.add_argument("--y-offset", type=float, default=0.0, help="Current Y offset in mm")
    ap.add_argument("--screen", type=str, help="Monitor resolution WxH (e.g. 1920x1080)")
    ap.add_argument("--max-settle-speed", type=float, default=1.6, help="Max cursor speed (osu!px/ms) for velocity-min settling filter")
    ap.add_argument("--svg-out", type=Path, default=Path("report_card.svg"), help="Output SVG report card path")
    ap.add_argument("--png-out", type=Path, default=Path("report_card.png"), help="Output PNG report card path (requires rsvg-convert)")
    ap.add_argument("--json-out", type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    osu_dir = args.osu_dir or detect_osu_lazer_dir()
    if not osu_dir or not (osu_dir / "files").is_dir():
        print("Error: Could not find osu!lazer directory. Pass --osu-dir /path/to/osu-lazer", file=sys.stderr)
        sys.exit(1)

    otd = detect_otd_settings(args.otd_config)
    width = args.width if args.width is not None else (otd["width"] if otd else 54.02)
    height = args.height if args.height is not None else (otd["height"] if otd else 30.34)
    rotation = args.rotation if args.rotation is not None else (otd["rotation"] if otd else 354.0)
    x_off = args.x_offset if args.x_offset != 0.0 else (otd["x_offset"] if otd else 52.13)
    y_off = args.y_offset if args.y_offset != 0.0 else (otd["y_offset"] if otd else 21.44)

    if args.screen and "x" in args.screen:
        sw, sh = map(int, args.screen.split("x", 1))
    else:
        sw, sh = detect_monitor_resolution(osu_dir)

    pairs = scan_lazer_replays(osu_dir, latest=args.latest, max_age_hours=args.hours)
    if not pairs:
        print(f"No recent replays found in {osu_dir} within last {args.hours}h.", file=sys.stderr)
        sys.exit(1)

    all_samples: List[Dict] = []
    metas: List[Dict] = []
    for osr_p, osu_p in pairs:
        rep = parse_osr(osr_p)
        if not rep:
            continue
        bm = parse_osu(osu_p)
        samps, meta = extract_jump_samples(bm, rep)
        if meta["matched"] < 30:
            continue
        all_samples.extend(samps)
        metas.append(meta)

    if len(all_samples) < 30:
        print("Not enough matched jump samples (<30) to fit.", file=sys.stderr)
        sys.exit(1)

    res = run_full_analysis(all_samples, metas, width, height, rotation, x_off, y_off, sw, sh)
    fs = res["fit_settle"]
    ft = res["fit_tap"]
    fm = res["fit_med"]
    fl = res["fit_lng"]
    rec = res["recommended"]
    ph = res["physical"]

    print(f"\n=== osu-area-fit ({res['mode']}) ===")
    print(f"Replays analyzed : {len(metas)} | Settled jumps: {res['settled_jumps']} / {res['total_jumps']}")
    for m in metas:
        print(f"  - {m['title']} (UR={m['ur']:.1f}, off={m['mean_offset_ms']:+.1f}ms, settled={m['settled_jumps']}/{m['jumps']})")
    print("\n--- Polar Decomposition (M = I + B = R(Δθ)S, 95% Bootstrap CI) ---")
    print(f"  [Velocity-Min] sx={fs['sx']:.4f} [{fs['sx_ci'][0]:.4f}, {fs['sx_ci'][1]:.4f}] | sy={fs['sy']:.4f} [{fs['sy_ci'][0]:.4f}, {fs['sy_ci'][1]:.4f}] | Δθ={fs['rot_deg']:+.2f}° [{fs['rot_ci'][0]:+.2f}°, {fs['rot_ci'][1]:+.2f}°]")
    print(f"  [Tap-Time Ref] sx={ft['sx']:.4f} | sy={ft['sy']:.4f} | Δθ={ft['rot_deg']:+.2f}°")
    print(f"  [Medium 60-180px, n={fm['n']}] sx={fm['sx']:.4f} | sy={fm['sy']:.4f} | Δθ={fm['rot_deg']:+.2f}°")
    print(f"  [Long   180px+  , n={fl['n']}] sx={fl['sx']:.4f} | sy={fl['sy']:.4f} | Δθ={fl['rot_deg']:+.2f}°")
    print(f"  Overshoot shift (Tap -> Settled): {ph['mean_proj_tap_px']:+.2f}px -> {ph['mean_proj_settle_px']:+.2f}px")
    print(f"  Physical Aim RMS: X={ph['rms_x_mm']:.2f}mm ({ph['rms_x_px']:.1f}px), Y={ph['rms_y_mm']:.2f}mm ({ph['rms_y_px']:.1f}px)")

    print("\n--- Recommended Tablet Settings ---")
    print(f"  Width    : {width:.2f} mm -> {rec['width']:.2f} mm ({rec['width']-width:+.2f} mm)")
    print(f"  Height   : {height:.2f} mm -> {rec['height']:.2f} mm ({rec['height']-height:+.2f} mm)")
    print(f"  Aspect   : {width/height:.3f} -> {rec['aspect']:.3f}")
    print(f"  Rotation : {rotation:.1f}° -> {rec['rotation']:.2f}° (int: {rec['rotation_int']}°)")
    print(f"  Offset   : ({x_off:.2f}, {y_off:.2f}) -> ({rec['x_offset']:.2f}, {rec['y_offset']:.2f}) mm")

    otd_patch = {
        "Tablet": {
            "Width": round(rec["width"], 2),
            "Height": round(rec["height"], 2),
            "Position": {"X": round(rec["x_offset"], 2), "Y": round(rec["y_offset"], 2)},
            "Rotation": round(rec["rotation"], 2),
        }
    }
    print("\n--- OpenTabletDriver JSON Snippet ---")
    print(json.dumps(otd_patch, indent=2))

    svg_str = render_report_svg(res)
    args.svg_out.write_text(svg_str, encoding="utf-8")
    print(f"\nSaved SVG card -> {args.svg_out}")

    if args.png_out and shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", "1080", "-h", "560", str(args.svg_out), "-o", str(args.png_out)], check=True)
        print(f"Saved PNG card -> {args.png_out}")

    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved JSON     -> {args.json_out}")


if __name__ == "__main__":
    main()
