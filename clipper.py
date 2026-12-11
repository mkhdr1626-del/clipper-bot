#!/usr/bin/env python3
"""
K-drama highlight clipper -- ffmpeg only, free, no card, no account.

One episode in, N vertical clips (15-20 s) out, cut like the TikTok K-drama
edits Omar sent: ~1 s shots, hard cuts on the beat, a white letter-spaced
hook line, cool crushed grade, his handle, short end card.

  1. analyze   scene cuts + loudness for the whole episode
  2. score     rank the strongest stretches (cut density + loudness)
  3. plan      take real shots around each peak, drop black/soft ones,
               trim each to one beat so every cut lands on the beat
  4. frame     crop that follows the busiest part of the frame, 9:16 or 1:1
  5. render    one pass: concat, grade, hook, handle, end card, music bed
               under the original audio, loudness-normalized

Usage:
  python3 clipper.py episode.mp4 --out out/ --clips 3 --hook "DEFINE AURA:"
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

FPS = 30
SR = 8000

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
for cand in ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
    if os.path.exists(cand):
        FONT_BOLD = cand
        break


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd[:10])}\n{(p.stderr or '')[-2500:]}")
    return p


def probe(path):
    out = run([FFPROBE, "-v", "error", "-print_format", "json",
               "-show_format", "-show_streams", str(path)]).stdout
    info = json.loads(out)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise SystemExit(f"no video stream in {path}")
    num, den = (v.get("r_frame_rate") or "30/1").split("/")
    return {"duration": float(info["format"].get("duration") or 0),
            "width": int(v["width"]), "height": int(v["height"]),
            "fps": float(num) / float(den or 1), "has_audio": a is not None}


def detect_crop(path, info):
    """Real picture area, ignoring letterbox / pillarbox bars."""
    ss = min(max(5.0, info["duration"] * 0.1), max(1.0, info["duration"] - 20))
    span = min(45.0, max(3.0, info["duration"] - ss - 1))
    p = subprocess.run([FFMPEG, "-hide_banner", "-filter_threads", "1",
                        "-ss", f"{ss}", "-t", f"{span}",
                        "-threads", "1", "-i", str(path), "-an",
                        "-vf", "cropdetect=limit=24:round=2:reset=0",
                        "-f", "null", "-"], capture_output=True, text=True)
    hits = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", p.stderr or "")
    if not hits:
        return {"w": info["width"], "h": info["height"], "x": 0, "y": 0}
    w, h, x, y = map(int, Counter(hits).most_common(1)[0][0])
    if w < info["width"] * 0.5 or h < info["height"] * 0.5:
        return {"w": info["width"], "h": info["height"], "x": 0, "y": 0}
    return {"w": w, "h": h, "x": x, "y": y}


def detect_scenes(path, info, thr=0.10):
    meta = tempfile.mktemp(suffix=".txt")
    try:
        subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-filter_threads", "1",
                        "-threads", "1", "-i", str(path), "-an",
                        "-vf", f"fps=8,scale=320:-2,select='gt(scene,{thr})',"
                               f"metadata=print:file={meta}",
                        "-f", "null", "-"], capture_output=True, text=True, check=True)
        t, out = 0.0, []
        for line in Path(meta).read_text(errors="ignore").splitlines():
            m = re.search(r"pts_time:([\d.]+)", line)
            if m:
                t = float(m.group(1))
            m = re.search(r"scene_score=([\d.]+)", line)
            if m:
                out.append((t, float(m.group(1))))
        return out
    finally:
        if os.path.exists(meta):
            os.unlink(meta)


def loudness_curve(path, info):
    if not info["has_audio"]:
        return [(0.0, -30.0)]
    meta = tempfile.mktemp(suffix=".txt")
    try:
        subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-filter_threads", "1",
                        "-threads", "1", "-i", str(path), "-vn",
                        "-af", f"ebur128=metadata=1,ametadata=print:file={meta}",
                        "-f", "null", "-"], capture_output=True, text=True, check=True)
        t, out = 0.0, []
        for line in Path(meta).read_text(errors="ignore").splitlines():
            m = re.search(r"pts_time:([\d.]+)", line)
            if m:
                t = float(m.group(1))
            m = re.search(r"r128\.M=(-?[\d.]+)", line)
            if m:
                out.append((t, float(m.group(1))))
        return out or [(0.0, -30.0)]
    finally:
        if os.path.exists(meta):
            os.unlink(meta)


def zscore(x):
    x = np.asarray(x, dtype=float)
    iqr = np.percentile(x, 75) - np.percentile(x, 25)
    if iqr <= 1e-9:
        iqr = max(float(np.std(x)), 1e-6)
    return (x - np.median(x)) / iqr


def energy_bins(info, scenes, loud, bin_s=1.0):
    n = max(1, int(math.ceil(info["duration"] / bin_s)))
    scene_sum = np.zeros(n)
    loud_max = np.full(n, -120.0)
    for t, s in scenes:
        scene_sum[min(n - 1, int(t / bin_s))] += s
    for t, db in loud:
        if db < -70:
            continue
        i = min(n - 1, int(t / bin_s))
        loud_max[i] = max(loud_max[i], db)
    quiet = loud_max < -69
    fill = float(np.percentile(loud_max[~quiet], 20)) if (~quiet).any() else -40.0
    loud_max = np.where(quiet, fill, loud_max)
    score = 0.55 * zscore(scene_sum) + 0.45 * zscore(loud_max)
    return np.convolve(score, np.ones(3) / 3.0, mode="same")


def pick_peaks(score, min_sep_s, count, bin_s=1.0):
    picks = []
    for i in np.argsort(score)[::-1]:
        t = i * bin_s
        if all(abs(t - p) >= min_sep_s for p in picks):
            picks.append(t)
        if len(picks) >= count:
            break
    return sorted(picks)


# ---------------------------------------------------------------------- music

def decode_pcm(path, ss=0.0, t=None):
    cmd = [FFMPEG, "-v", "error", "-filter_threads", "1", "-threads", "1", "-ss", f"{ss}"]
    if t:
        cmd += ["-t", f"{t}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    p = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32768.0


def onset_envelope(x, hop=0.01):
    n = int(SR * hop)
    frames = len(x) // n
    if frames < 4:
        return np.zeros(1)
    e = np.sqrt(np.mean(x[: frames * n].reshape(frames, n) ** 2, axis=1) + 1e-9)
    return np.maximum(0.0, np.diff(e, prepend=e[0]))


def music_profile(path):
    x = decode_pcm(path, 0, 90)
    flux = onset_envelope(x)
    if len(flux) < 200:
        return {"beat": 0.5, "density": 0.0, "offset": 0.0, "energy": 0.0, "path": str(path)}
    f = flux - flux.mean()
    ac = np.correlate(f, f, mode="full")[len(f) - 1:]
    lo, hi = int(0.30 / 0.01), int(1.2 / 0.01)
    beat = (lo + int(np.argmax(ac[lo:hi]))) * 0.01
    if not 0.30 <= beat <= 1.2:
        beat = 0.5
    density = float(np.mean(flux > flux.max() * 0.25))
    idx = np.where(flux > flux.max() * 0.35)[0]
    return {"beat": beat, "density": density,
            "offset": float(idx[0]) * 0.01 if len(idx) else 0.0,
            "energy": float(np.sqrt(np.mean(x ** 2) + 1e-12)), "path": str(path)}


def load_music_dir(d):
    return [music_profile(p) for p in sorted(Path(d).glob("*.mp3"))]


def pick_track(tracks, energy_level, forced=None):
    if forced:
        for t in tracks:
            if Path(t["path"]).name == forced or t["path"] == forced:
                return t
        raise SystemExit(f"music track not found: {forced}")
    ranked = sorted(tracks, key=lambda t: t["density"] * 3 + t["energy"] * 6)
    if energy_level > 0.66:
        return ranked[-1]
    if energy_level < 0.33:
        return ranked[0]
    return ranked[len(ranked) // 2]


# --------------------------------------------------------------- shot quality

def frame_stats(path, seg, crop, width=192):
    cw, ch = crop["w"], crop["h"]
    hh = max(2, int(round(width * ch / cw / 2)) * 2)
    cmd = [FFMPEG, "-v", "error", "-filter_threads", "1",
           "-ss", f"{seg['start']}", "-t", f"{seg['len']}",
           "-threads", "1", "-i", str(path), "-an",
           "-vf", f"crop={cw}:{ch}:{crop['x']}:{crop['y']},fps=4,"
                  f"scale={width}:{hh},format=rgb24",
           "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    fb = width * hh * 3
    n = len(raw) // fb
    if n < 1:
        return {"sharp": 0.0, "luma": 0.0, "cx": 0.5, "skin": 0.0}
    rgb = np.frombuffer(raw[: n * fb], dtype=np.uint8).reshape(n, hh, width, 3).astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    yy = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = float(np.mean((yy > 55) & (cb >= 77) & (cb <= 130) & (cr >= 133) & (cr <= 178)))
    a = yy
    lap = (a[:, 1:-1, 1:-1] * 4 - a[:, :-2, 1:-1] - a[:, 2:, 1:-1]
           - a[:, 1:-1, :-2] - a[:, 1:-1, 2:])
    gx = np.abs(np.diff(a, axis=2)).mean(axis=(0, 1))
    xs = np.arange(len(gx), dtype=np.float32)
    tot = float(gx.sum())
    cx = float((gx * xs).sum() / tot / max(1, len(gx) - 1)) if tot > 0 else 0.5
    return {"sharp": float(np.mean(lap ** 2)), "luma": float(np.mean(a)), "cx": cx,
            "skin": skin}


_STATS = {}


def frame_stats_cached(path, seg, crop):
    key = (path, seg["start"], seg["len"], crop["w"], crop["h"])
    if key not in _STATS:
        _STATS[key] = frame_stats(path, seg, crop)
    return _STATS[key]


def plan_clip(peak, info, scenes, seg_dur, target_len, crop):
    """Real shots around the peak, in playback order, long enough for the target."""
    dur = info["duration"]
    bounds = sorted(set([0.0] + [t for t, _ in scenes if 0.4 < t < dur - 0.4] + [dur]))
    shots = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    need = max(4, int(round(target_len / seg_dur)))

    pool = []
    for back, fwd in ((12.0, 40.0), (30.0, 90.0), (60.0, 180.0)):
        lo, hi = max(0.0, peak - back), min(dur, peak + fwd)
        pool = [(a, b) for a, b in shots if a >= lo and b <= hi and 0.6 <= (b - a) <= 14.0]
        if len(pool) >= need + 4:
            break
    if len(pool) < 4:
        step = target_len / 5.0
        lo = max(0.0, peak - 10.0)
        pool = [(lo + i * step, lo + (i + 1) * step) for i in range(5)]

    scored = []
    for a, b in pool:
        length = min(seg_dur, max(0.8, b - a - 0.05))
        seg = {"start": round(a + 0.10, 3), "len": round(length, 3)}
        scored.append((seg, frame_stats_cached(info["path"], seg, crop)))

    sharp_med = float(np.median([st["sharp"] for _, st in scored])) if scored else 1.0
    def pick(min_skin, sharp_k):
        return [(s, st) for s, st in scored
                if st["luma"] >= 22 and st["sharp"] >= max(5.0, sharp_med * sharp_k)
                and st["skin"] >= min_skin]

    good = pick(0.020, 0.40)
    if len(good) < need:
        good = pick(0.008, 0.40)
    if len(good) < need:
        good = pick(0.0, 0.30)
    if len(good) < need:
        good = sorted(scored, key=lambda x: -(x[1]["sharp"] + x[1]["skin"] * 1e4))[: need + 2]

    good.sort(key=lambda x: x[0]["start"])
    plan, total = [], 0.0
    for seg, st in good:
        if total >= target_len or len(plan) >= need + 2:
            break
        plan.append({**seg, "cx": st["cx"]})
        total += seg["len"]
    return plan



def plan_montage(anchors, info, scenes, seg_dur, target_len, crop):
    """Shots pulled from several strong moments, in playback order."""
    n_shots = max(4, int(round(target_len / seg_dur)))
    per = max(1, int(math.ceil(n_shots / max(1, len(anchors)))))
    shots = []
    for a in anchors:
        part = plan_clip(a, info, scenes, seg_dur, per * seg_dur, crop)
        shots += part[:per]
    # de-duplicate and order by position in the episode
    seen, clean = set(), []
    for s in sorted(shots, key=lambda x: x["start"]):
        k = round(s["start"], 1)
        if k in seen:
            continue
        seen.add(k)
        clean.append(s)
    return clean[: n_shots + 2]


# --------------------------------------------------------------------- render

def crop_window(crop, cx, zoom, aspect):
    cw, ch = crop["w"], crop["h"]
    ar = 9 / 16 if aspect == "9:16" else 1.0
    tw = int(round(ch * ar))
    if tw <= cw:
        w, h = tw, ch
        x = int(round(cx * cw - w / 2))
        x = max(0, min(cw - w, x)) + crop["x"]
        y = crop["y"]
    else:
        th = int(round(cw / ar))
        w, h = cw, th
        x = crop["x"]
        y = crop["y"] + (ch - th) // 2
    if zoom != 1.0:
        w2, h2 = int(w / zoom) // 2 * 2, int(h / zoom) // 2 * 2
        x += (w - w2) // 2
        y += (h - h2) // 2
        w, h = w2, h2
    return w, h, x, y


def make_endcard(out, W, H, handle, channel, seconds=0.9):
    txt = handle
    cmd = [FFMPEG, "-hide_banner", "-v", "error", "-y", "-filter_threads", "1",
           "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={FPS}:d={seconds}",
           "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
           "-vf", (f"drawtext=fontfile={FONT_BOLD}:text='{txt}':x=(w-text_w)/2:"
                   f"y=(h-text_h)/2-30:fontsize={int(W*0.085)}:fontcolor=white,"
                   f"drawtext=fontfile={FONT_BOLD}:text='{channel}':x=(w-text_w)/2:"
                   f"y=(h-text_h)/2+60:fontsize={int(W*0.034)}:fontcolor=white@0.55"),
           "-t", f"{seconds}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
           "-threads", "1",
           "-x264-params", "threads=1:lookahead_threads=1", "-tune", "zerolatency",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
           "-ac", "2", "-shortest", str(out)]
    run(cmd)


def spaced(t):
    return " ".join(list(t.upper())) if len(t) <= 18 else t.upper()


def render_clip(src, info, crop, plan, music, out, handle, channel, hook=None,
                aspect="9:16", crf=21, orig_gain=0.38, music_gain=0.9,
                endcard_seconds=0.9):
    """Two passes, on purpose.

    Pass 1 cuts each shot on its own to a small 720p intermediate: one decoder
    alive at a time.  Pass 2 joins those, grades, draws the text and mixes the
    music.  A single pass with every shot as an input costs ~17 MB per extra
    1080p input, which is what pushed peak RSS past 512 MB.
    """
    W, H = (720, 1280) if aspect == "9:16" else (720, 720)
    total = round(sum(p["len"] for p in plan), 3)
    work = Path(tempfile.mkdtemp(prefix="clip-"))
    card = work / "card.mp4"
    hook_file = None
    try:
        parts = []
        for i, seg in enumerate(plan):
            zoom = 1.0 if i % 2 == 0 else 1.06
            cx = min(0.62, max(0.38, seg.get("cx", 0.5)))
            w, h, x, y = crop_window(crop, cx, zoom, aspect)
            part = work / f"s{i}.mp4"
            cmd = [FFMPEG, "-hide_banner", "-v", "error", "-y",
                   "-filter_threads", "1", "-threads", "1",
                   "-ss", f"{seg['start']}", "-t", f"{seg['len']}", "-i", str(src)]
            if info["has_audio"]:
                amap = "0:a:0"
            else:
                cmd += ["-f", "lavfi", "-t", f"{seg['len']}",
                        "-i", "anullsrc=r=48000:cl=stereo"]
                amap = "1:a:0"
            cmd += ["-map", "0:v:0", "-map", amap,
                    "-vf", (f"crop={w}:{h}:{x}:{y},scale={W}:{H}:flags=bicubic,"
                            f"setsar=1,fps={FPS},format=yuv420p"),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                    "-threads", "1",
                    "-x264-params", "threads=1:lookahead_threads=1",
                    "-tune", "zerolatency",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-t", f"{seg['len']}", str(part)]
            run(cmd)
            parts.append(part)

        if endcard_seconds > 0:
            make_endcard(card, W, H, handle, channel, endcard_seconds)
            parts.append(card)

        # join the pieces with a stream copy, so pass 2 has one video input
        # however many shots the clip has: peak RSS stops growing with shots
        listing = work / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        joined = work / "joined.mp4"
        try:
            run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-f", "concat",
                 "-safe", "0", "-i", str(listing), "-c", "copy", str(joined)])
            sources = [joined]
        except Exception:
            sources = parts  # fall back to one input per shot

        inputs, fparts, labels = [], [], []
        for i, part in enumerate(sources):
            inputs += ["-threads", "1", "-i", str(part)]
            fparts.append(f"[{i}:v]setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v{i}]")
            fparts.append(f"[{i}:a]aresample=48000,asetpts=PTS-STARTPTS[a{i}]")
            labels.append(f"[v{i}][a{i}]")
        n = len(sources)
        if n > 1:
            fparts.append(f"{''.join(labels)}concat=n={n}:v=1:a=1[cv][ca]")
        else:
            fparts.append("[v0]null[cv]")
            fparts.append("[a0]anull[ca]")

        grade = ("eq=contrast=1.15:brightness=-0.008:saturation=0.94,"
                 "colorbalance=bs=0.035:bm=0.015,unsharp=5:5:0.45:5:5:0.0,"
                 "vignette=PI/4.5")
        draw = (f"drawtext=fontfile={FONT_BOLD}:text='{handle}':"
                f"x={int(W*0.04)}:y={int(H*0.045)}:"
                f"fontsize={int(W*0.036)}:fontcolor=white@0.85:borderw=2:"
                f"bordercolor=black@0.45:enable='lt(t,{total})'")
        if hook:
            hook_file = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                                    encoding="utf-8")
            hook_file.write(spaced(hook))
            hook_file.close()
            draw += (f",drawtext=fontfile={FONT_BOLD}:textfile={hook_file.name}:"
                     f"x=(w-text_w)/2:y=(h-text_h)/2+{int(H*0.005)}:"
                     f"fontsize={int(W*0.062)}:fontcolor=white:"
                     f"borderw=2:bordercolor=black@0.35:"
                     f"shadowx=2:shadowy=2:shadowcolor=black@0.5:"
                     f"enable='lt(t,{total})'")
        fparts.append(f"[cv]{grade},{draw},format=yuv420p[vout]")
        fparts.append(f"[ca]volume={orig_gain}[oa]")
        fparts.append(f"[{n}:a]atrim=0:{total},asetpts=N/SR/TB,volume={music_gain},"
                      f"afade=t=in:st=0:d=0.2,"
                      f"afade=t=out:st={max(0.0, total - 0.8):.2f}:d=0.8[ma]")
        fparts.append("[oa][ma]amix=inputs=2:duration=first:dropout_transition=0,"
                      "alimiter=limit=0.95,loudnorm=I=-14:TP=-1.0:LRA=11[aout]")

        inputs += ["-threads", "1", "-ss", f"{music['offset']}",
                   "-t", f"{total + endcard_seconds}", "-i", str(music["path"])]
        cmd = [FFMPEG, "-hide_banner", "-v", "error", "-y",
               "-filter_threads", "1", "-filter_complex_threads", "1"] + inputs + \
              ["-filter_complex", ";".join(fparts),
               "-map", "[vout]", "-map", "[aout]",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
               "-threads", "1",
               "-x264-params", "threads=1:lookahead_threads=1",
               "-tune", "zerolatency",
               "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
               "-r", str(FPS), "-g", "60",
               "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
               "-t", f"{total + endcard_seconds}", "-movflags", "+faststart", str(out)]
        run(cmd)
    finally:
        if hook_file:
            os.unlink(hook_file.name)
        shutil.rmtree(work, ignore_errors=True)
    return round(total + endcard_seconds, 3)


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="out")
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--music-dir", default=str(Path(__file__).parent / "music"))
    ap.add_argument("--music", default=None)
    ap.add_argument("--handle", default="OmarPOPe")
    ap.add_argument("--channel", default="@OmarPOPe")
    ap.add_argument("--hook", default=None)
    ap.add_argument("--aspect", default="9:16", choices=["9:16", "1:1"])
    ap.add_argument("--shot-len", type=float, default=0.0,
                    help="seconds per shot; 0 = one beat from the track")
    ap.add_argument("--target-len", type=float, default=16.0)
    ap.add_argument("--min-sep", type=float, default=40.0)
    ap.add_argument("--crf", type=int, default=21)
    ap.add_argument("--no-endcard", action="store_true")
    args = ap.parse_args()

    src = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = probe(src)
    info["path"] = str(src)
    print(f"[i] {src.name}: {info['duration']:.1f}s {info['width']}x{info['height']} "
          f"@{info['fps']:.2f} audio={info['has_audio']}", flush=True)

    crop = detect_crop(src, info)
    print(f"[i] picture {crop['w']}x{crop['h']} at {crop['x']},{crop['y']}", flush=True)
    scenes = detect_scenes(src, info)
    print(f"[i] {len(scenes)} cuts", flush=True)
    loud = loudness_curve(src, info)
    score = energy_bins(info, scenes, loud)
    peaks = pick_peaks(score, args.min_sep, args.clips)
    moments = pick_peaks(score, 16.0, 16)
    print(f"[i] peaks {[round(float(p), 1) for p in peaks]} "
          f"({len(moments)} strong moments)", flush=True)

    tracks = load_music_dir(args.music_dir)
    if not tracks:
        raise SystemExit(f"no music in {args.music_dir}")
    lvl = float(np.clip((float(np.percentile(score, 90)) + 1.0) / 3.0, 0.0, 1.0))

    manifest = []
    for i, peak in enumerate(peaks, 1):
        track = pick_track(tracks, lvl, args.music)
        beat = track["beat"]
        if args.shot_len > 0:
            seg_dur = args.shot_len
        else:
            seg_dur = round(max(1, int(round(1.05 / beat))) * beat, 3)
        anchors = [float(peak)]
        for m in moments:
            if len(anchors) >= 5:
                break
            if all(abs(m - a) >= 15.0 for a in anchors):
                anchors.append(float(m))
        plan = plan_montage(anchors, info, scenes, seg_dur, args.target_len, crop)
        out = out_dir / f"{src.stem}_clip{i}.mp4"
        total = render_clip(src, info, crop, plan, track, out, args.handle,
                            args.channel, args.hook, args.aspect, args.crf,
                            endcard_seconds=0.0 if args.no_endcard else 0.9)
        manifest.append({"clip": str(out), "peak_s": round(float(peak), 1),
                         "music": Path(track["path"]).name, "length_s": total,
                         "segments": [{"start": p["start"], "len": p["len"]} for p in plan]})
        print(f"[✓] {out.name}  {total:.1f}s  {len(plan)} shots @{seg_dur}s  "
              f"music={Path(track['path']).name}", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
