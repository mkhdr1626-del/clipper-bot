#!/usr/bin/env python3
"""Tiny web wrapper around clipper.py so it can run on a hosted container.

One job at a time, on purpose: a second ffmpeg running beside the first would
double peak memory, and the free tiers this targets only give 512 MB.

POST /clip            multipart: file=<video>, optional hook/clips/target_len -> {"job": id}
GET  /job/<id>        -> {"state": queued|running|done|error, "log": tail, "files": [...]}
GET  /job/<id>/<name> -> the rendered mp4
GET  /healthz, GET /  -> liveness + upload form
"""
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

BASE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WORK_DIR", "/tmp/jobs"))
WORK.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
JOBS = {}
LOCK = threading.Lock()
QUEUE = queue.Queue()
MAX_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT_S", "3000"))


def worker():
    """Exactly one render at a time, ever."""
    while True:
        job_id = QUEUE.get()
        j = JOBS.get(job_id)
        if j is None:
            QUEUE.task_done()
            continue
        out_dir = WORK / job_id / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(BASE / "clipper.py"), str(j["src"]),
               "--out", str(out_dir), "--clips", str(j["clips"]),
               "--target-len", str(j["target_len"])]
        if j["hook"]:
            cmd += ["--hook", j["hook"]]
        j["state"] = "running"
        j["started"] = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=JOB_TIMEOUT)
            j["log"] = (p.stdout or "") + (p.stderr or "")
            j["returncode"] = p.returncode
            files = sorted(x.name for x in out_dir.glob("*.mp4") if x.stat().st_size > 0)
            j["files"] = files
            j["state"] = "done" if files else "error"
        except subprocess.TimeoutExpired:
            j["state"] = "error"
            j["log"] = (j.get("log") or "") + "\n[!] job exceeded the time limit"
        except Exception as e:  # noqa: BLE001
            j["state"] = "error"
            j["log"] = (j.get("log") or "") + f"\n[!] {e}"
        finally:
            j["seconds"] = round(time.time() - j["started"], 1)
            j["peak_rss_mb"] = _peak_rss(job_id)
            QUEUE.task_done()


def _peak_rss(job_id):
    """Peak RSS of this job's whole process tree, sampled by a watcher thread."""
    return JOBS[job_id].get("peak_rss_mb")


def watch(job_id, stop):
    peak = 0
    while not stop.is_set():
        peak = max(peak, _tree_rss())
        JOBS[job_id]["peak_rss_mb"] = round(peak / 1024, 1)
        time.sleep(0.5)


def _tree_rss():
    kids, me = {}, os.getpid()
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            st = open(f"/proc/{p}/stat").read().split()
            kids.setdefault(int(st[3]), []).append(int(p))
        except Exception:  # noqa: BLE001
            pass
    total, stack = 0, [me]
    while stack:
        pid = stack.pop()
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
                    break
        except Exception:  # noqa: BLE001
            pass
        stack += kids.get(pid, [])
    return total


threading.Thread(target=worker, daemon=True).start()


@app.get("/")
def index():
    return Response("""<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>clipper</title><body style="font-family:system-ui;margin:2rem">
<h3>Highlight clipper</h3>
<form method=post action="/clip" enctype="multipart/form-data">
<input type=file name=file required><br><br>
<input name=hook placeholder="hook text" style="width:60%"><br><br>
<input type=submit value="Cut clips">
</form></body>""", mimetype="text/html")


@app.get("/healthz")
def healthz():
    return jsonify(ok=True, ffmpeg=shutil.which("ffmpeg") or "missing",
                   jobs=len(JOBS), queued=QUEUE.qsize())


@app.post("/clip")
def clip():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="no file"), 400
    job_id = uuid.uuid4().hex[:12]
    d = WORK / job_id
    d.mkdir(parents=True, exist_ok=True)
    src = d / Path(f.filename).name
    f.save(str(src))
    if src.stat().st_size > MAX_MB * 1024 * 1024:
        shutil.rmtree(d, ignore_errors=True)
        return jsonify(error=f"file over {MAX_MB} MB"), 413
    JOBS[job_id] = {"state": "queued", "log": "", "files": [], "src": str(src),
                    "hook": (request.form.get("hook") or "").strip() or None,
                    "clips": int(request.form.get("clips") or 1),
                    "target_len": float(request.form.get("target_len") or 8),
                    "peak_rss_mb": 0.0}
    QUEUE.put(job_id)
    return jsonify(job=job_id, status=f"/job/{job_id}", position=QUEUE.qsize()), 202


@app.get("/job/<job_id>")
def job(job_id):
    j = JOBS.get(job_id)
    if not j:
        return jsonify(error="unknown job"), 404
    return jsonify(job=job_id, state=j["state"], seconds=j.get("seconds"),
                   peak_rss_mb=j.get("peak_rss_mb"), files=j.get("files", []),
                   log=(j.get("log") or "")[-4000:])


@app.get("/job/<job_id>/<name>")
def job_file(job_id, name):
    p = WORK / job_id / "out" / name
    if not p.exists():
        return jsonify(error="not found"), 404
    return send_file(str(p), mimetype="video/mp4")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), threaded=True)
