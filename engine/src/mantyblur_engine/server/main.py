"""MantyBlur engine server: JSON-lines over stdin/stdout (see docs/architecture.md §2).

Request  (app → engine):  {"id": 7, "cmd": "track", "params": {...}}
Events   (engine → app):  {"id": 7, "event": "progress", "done": 240, "total": 900, "stage": "track"}
                          {"id": 7, "event": "result", ...}
                          {"id": 7, "event": "error", "message": "..."}
                          {"id": 7, "event": "cancelled"}

Coordinates in requests and replies are *normalised* to the displayed (upright) frame:
x, y in [0, 1] with the origin at the top-left. The engine converts to analysis pixels.

Threads: anything that writes project state or uses the GPU (open/preview/track/render/
delete_object) runs one at a time on a worker thread; cheap read-only requests (overlay/status/
faces) run on a second thread so the UI stays responsive while tracking or rendering; ``cancel``
is handled immediately on the reader thread. Mask/meta files are replaced atomically, so the
read-only thread never sees a half-written file.

Everything is local. The server opens no sockets; it only reads/writes files and runs ffmpeg,
ffprobe and the Apple Vision face-detector helper as child processes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import device as dev
from ..audio import (CHECKPOINT, CHECKPOINT_URL, STEMS, AudioExportError, checkpoint_path, export_stems,
                     load_separator, probe_audio, stem_paths, video_frame_times)
from .. import stem_cache, timeline_import
from ..remix import DEFAULT_GAINS_DB, check_not_source, gains_linear, output_suffix, remix
from ..effects import EffectSettings
from ..faces import detect_faces
from ..masks import CONT_VERSION, FrameResult, MaskStore, merge_ranges, segments, subtract_range, update_continuity
from ..media import FFPROBE, EncodeSettings, ExtractCancelled, extract_analysis_frames, probe
from ..matte import export_matte
from ..render import RenderCancelled, render
from ..tracking import CancelledError, ChunkedTracker, Prompt, build_predictor, predict_frame

PROTOCOL_VERSION = 1
DEFAULT_CKPT_DIR = Path.home() / ".cache/mantyblur/checkpoints"
DEFAULT_PROJECTS_DIR = Path.home() / "Library/Caches/MantyBlur/projects"
HEAVY = {"open", "preview", "track", "render", "delete_object", "review", "set_range", "export_matte",
         "export_audio", "remix", "analyze_audio"}
LIGHT = {"overlay", "status", "faces", "hello", "probe", "import_timeline"}


class RequestError(Exception):
    """A request the engine cannot serve (bad params, missing project...): reported, not fatal.

    ``code`` is a stable machine-readable reason for errors the app reacts to (the message is
    user-facing text and may change): ``unanalysed``, ``suspect``, ``lost``, ``range_changed``,
    ``vfr``, ``exists``, ``no_audio``, ``model_missing``.
    """

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Project:
    work: Path
    wi: dict

    @property
    def store(self) -> MaskStore:
        return MaskStore(self.work / "masks")  # fresh per use: no cache shared across threads


def project_dir(root: Path, video: Path) -> Path:
    key = hashlib.sha1(str(video.resolve()).encode()).hexdigest()[:10]
    return root / f"{video.stem}-{key}"


def _source_stamp(video: Path) -> dict:
    st = video.stat()
    return {"size": st.st_size, "mtime": int(st.st_mtime)}


def _png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("png encode failed")
    return base64.b64encode(buf.tobytes()).decode()


def _ranges(xs) -> list[list[int]]:
    return [list(r) for r in xs]


def _clip(ranges, lo: int, hi: int) -> list[list[int]]:
    return [[max(a, lo), min(b, hi)] for a, b in ranges if b >= lo and a <= hi]


class Server:
    def __init__(self, out, projects_root: Path = DEFAULT_PROJECTS_DIR, ckpt_dir: Path = DEFAULT_CKPT_DIR,
                 device: str = "auto"):
        self._out = out
        self._out_lock = threading.Lock()
        self.projects_root = projects_root
        self.ckpt_dir = ckpt_dir
        self.device = dev.select_device(device)
        self.project: Project | None = None  # swapped in one assignment; read by both workers
        self._predictor = None
        self._predictor_model: str | None = None
        self._separator = None  # audio stem model, loaded on first use (tests may preset a fake)
        self._lock = threading.Lock()  # guards the three fields below
        self._live: set = set()     # ids queued or running
        self._cancel: set = set()   # subset of _live asked to stop
        self._shutdown = False      # stdin closed: cancel whatever runs, take nothing new
        self._heavy: queue.Queue = queue.Queue()
        self.stem_root = Path(projects_root) / "_sound"  # separated sound per media file (stem_cache)
        self._light: queue.Queue = queue.Queue()

    # ------------------------------------------------------------------ plumbing

    def send(self, msg: dict) -> None:
        line = json.dumps(msg, default=_json_default, allow_nan=False)
        with self._out_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def _is_cancelled(self, rid) -> bool:
        with self._lock:
            return self._shutdown or rid in self._cancel

    def _progress(self, rid, stage: str):
        last = [0.0]

        def cb(done: int, total: int) -> bool:
            now = time.monotonic()
            if done >= total or now - last[0] >= 0.25:  # at most ~4 events/s
                last[0] = now
                self.send({"id": rid, "event": "progress", "stage": stage, "done": done, "total": total})
            return not self._is_cancelled(rid)

        return cb

    def _run(self, req: dict) -> None:
        rid = req.get("id")
        try:
            if self._is_cancelled(rid):  # cancelled while still queued
                raise CancelledError()
            fn = getattr(self, "cmd_" + req["cmd"])
            result = fn(rid, req.get("params") or {})
            self.send({"id": rid, "event": "result", **result})
        except (CancelledError, RenderCancelled, ExtractCancelled):
            self.send({"id": rid, "event": "cancelled"})
        except RequestError as e:
            self.send({"id": rid, "event": "error", "message": str(e), **({"code": e.code} if e.code else {})})
        except Exception as e:  # report and keep serving; details go to stderr for the log
            traceback.print_exc(file=sys.stderr)
            self.send({"id": rid, "event": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            with self._lock:
                self._live.discard(rid)
                self._cancel.discard(rid)

    def _worker(self, q: queue.Queue) -> None:
        while True:
            req = q.get()
            if req is None:
                return
            self._run(req)

    def _dispatch(self, line: str) -> None:
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            self.send({"event": "error", "message": f"bad request: {e}"})
            return
        if not isinstance(req, dict):
            self.send({"event": "error", "message": "bad request: not an object"})
            return
        rid, cmd, params = req.get("id"), req.get("cmd"), req.get("params", {})
        if not isinstance(cmd, str) or not isinstance(params, (dict, type(None))):
            self.send({"id": rid if isinstance(rid, (int, str)) else None, "event": "error",
                       "message": "bad request: need a string 'cmd' and an object 'params'"})
            return
        if cmd == "cancel":
            target = (params or {}).get("target")
            with self._lock:
                if target in self._live:
                    self._cancel.add(target)
            self.send({"id": rid, "event": "result"})
        elif cmd in HEAVY or cmd in LIGHT:
            with self._lock:
                self._live.add(rid)
            (self._heavy if cmd in HEAVY else self._light).put(req)
        else:
            self.send({"id": rid, "event": "error", "message": f"unknown command {cmd!r}"})

    def serve(self, inp) -> None:
        workers = [threading.Thread(target=self._worker, args=(q,), daemon=True) for q in (self._heavy, self._light)]
        for w in workers:
            w.start()
        self.send({"event": "ready", "protocol": PROTOCOL_VERSION, "device": str(self.device)})
        for line in inp:
            line = line.strip()
            if line:
                try:
                    self._dispatch(line)
                except Exception:  # never let one request take the reader (and the engine) down
                    traceback.print_exc(file=sys.stderr)
        # stdin closed: the app quit or died. Cancel running work (a cancelled render deletes its
        # partial output, a cancelled prepare stops ffmpeg), drop queued work, exit when stopped.
        with self._lock:
            self._shutdown = True
        for q in (self._heavy, self._light):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put(None)
        for w in workers:
            w.join()

    # ------------------------------------------------------------------ helpers

    def _need_project(self) -> Project:
        p = self.project
        if p is None:
            raise RequestError("no video open")
        return p

    def _predictor_for(self, model: str):
        if self._predictor is None or self._predictor_model != model:
            self._predictor = None
            self._predictor = build_predictor(model, self.ckpt_dir, self.device)
            self._predictor_model = model
        return self._predictor

    @staticmethod
    def _check_frame(wi: dict, frame: int) -> int:
        if not 0 <= frame < wi["num_frames"]:
            raise RequestError(f"frame {frame} outside 0..{wi['num_frames'] - 1}")
        return frame

    def _prompt(self, proj: Project, p: dict, obj: int) -> Prompt:
        wi = proj.wi
        w, h = wi["analysis_w"], wi["analysis_h"]
        frame = self._check_frame(wi, int(p["frame"]))
        pos = [(x * w, y * h) for x, y in p.get("points") or []]
        neg = [(x * w, y * h) for x, y in p.get("neg") or []]
        box = None
        if p.get("box"):
            x0, y0, x1, y1 = p["box"]
            box = (min(x0, x1) * w, min(y0, y1) * h, max(x0, x1) * w, max(y0, y1) * h)
        if box is None and not pos:
            raise RequestError("a prompt needs a box or at least one positive point")
        return Prompt(obj, frame, points=pos + neg, labels=[1] * len(pos) + [0] * len(neg), box=box)

    def _frame_path(self, proj: Project, frame: int) -> Path:
        return proj.work / "frames" / f"{self._check_frame(proj.wi, frame):05d}.jpg"

    @staticmethod
    def _work_range(proj: Project) -> tuple[int, int]:
        """The part of the clip the user edits with ("사용 구간"); the whole clip by default.
        Tracking defaults, review and output checks are limited to it."""
        n = proj.wi["num_frames"]
        try:
            lo, hi = json.loads((proj.work / "settings.json").read_text())["work_range"]
            lo, hi = max(0, int(lo)), min(n - 1, int(hi))
            if lo <= hi:
                return lo, hi
        except (OSError, KeyError, TypeError, ValueError):
            pass  # unreadable: the whole clip (the safe direction: more frames are checked)
        return 0, n - 1

    def _objects(self, proj: Project) -> list[dict]:
        """Every object on disk. Unreadable or never-finished ones are reported with ``error``
        (never silently dropped: render refuses until the user deletes or re-tracks them).

        Segments outside the work range are reported but not ``active``: only active suspect
        segments need review, and only gaps inside the range block an output."""
        store = proj.store
        lo, hi = self._work_range(proj)
        objs = []
        for oid in store.object_dirs():
            try:
                meta = store.load_meta(oid)
            except FileNotFoundError:
                objs.append({"obj": oid, "error": "추적이 끝나지 않았습니다(중단됨). 삭제 후 다시 추가하세요."})
                continue
            except (OSError, ValueError, KeyError) as e:
                objs.append({"obj": oid, "error": f"추적 정보를 읽을 수 없습니다: {e}"})
                continue
            segs = segments(meta)
            for s in segs:
                s["active"] = s["range"][1] >= lo and s["range"][0] <= hi
            lost, unanalysed = meta.lost_ranges(), meta.unanalysed_ranges()
            objs.append({"obj": oid, "present_ranges": _ranges(meta.present_ranges()),
                         "lost_ranges": _ranges(lost), "unanalysed_ranges": _ranges(unanalysed),
                         "lost_in_range": _clip(lost, lo, hi), "unanalysed_in_range": _clip(unanalysed, lo, hi),
                         "segments": segs,
                         "suspect_ranges": [s["range"] for s in segs if s["status"] == "suspect" and s["active"]]})
        return objs

    def _project_reply(self, proj: Project) -> dict:
        wi = proj.wi
        return {"work": str(proj.work), "frames_dir": str(proj.work / "frames"), "video": wi["video"],
                "num_frames": wi["num_frames"], "analysis_w": wi["analysis_w"], "analysis_h": wi["analysis_h"],
                "display_w": wi["display_w"], "display_h": wi["display_h"],
                "fps": wi.get("fps"), "work_range": list(self._work_range(proj)), "objects": self._objects(proj)}

    # ------------------------------------------------------------------ commands

    def cmd_hello(self, rid, p) -> dict:
        return {"protocol": PROTOCOL_VERSION, "device": str(self.device)}

    def cmd_probe(self, rid, p) -> dict:
        """What a media file holds, so the app can open a video (``open``) or treat an audio-only
        file as a sound clip (audio separation and subtitles need no analysis frames)."""
        path = Path(p["path"]).expanduser().resolve()
        if not path.is_file():
            raise RequestError(f"파일이 없습니다: {path}")
        try:
            out = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                                  str(path)], check=True, capture_output=True, text=True).stdout
            data = json.loads(out)
        except (subprocess.CalledProcessError, ValueError):
            raise RequestError(f"영상·오디오 파일로 읽을 수 없습니다: {path.name}") from None
        streams = data.get("streams", [])
        # cover art in MP3/M4A is a one-picture "video" stream: not a video
        has_video = any(s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
                        for s in streams)
        a = probe_audio(path)
        if not has_video and a is None:
            raise RequestError(f"영상·오디오 스트림이 없습니다: {path.name}")
        try:
            duration = float(data.get("format", {}).get("duration") or 0)
        except ValueError:
            duration = 0.0
        return {"path": str(path), "has_video": has_video, "has_audio": a is not None, "duration": duration,
                "sample_rate": a.sample_rate if a else None, "channels": a.channels if a else None,
                "timecode": a.timecode if a else None}

    def cmd_import_timeline(self, rid, p) -> dict:
        """An edited timeline exported from DaVinci Resolve (``.otio`` / ``.fcpxml``): its clips
        (track, file, source and record seconds) and, per file, the source ranges the edit uses."""
        try:
            return timeline_import.load(Path(p["path"]).expanduser()).to_json()
        except timeline_import.TimelineError as e:
            raise RequestError(str(e)) from None

    def cmd_open(self, rid, p) -> dict:
        video = Path(p["video"]).expanduser().resolve()
        if not video.is_file():
            raise RequestError(f"not a file: {video}")
        work = project_dir(Path(p.get("projects_root") or self.projects_root), video)
        stamp = _source_stamp(video)
        wj = work / "work.json"
        wi = json.loads(wj.read_text()) if wj.exists() else None
        if wi is None or wi.get("video") != str(video) or wi.get("source_stamp") != stamp:
            # new or changed source: (re)build analysis frames; old masks no longer match it
            info = probe(video)
            if self.project is not None and self.project.work == work:
                self.project = None
            if work.exists():
                shutil.rmtree(work)
            work.mkdir(parents=True)
            try:
                w, h, n = extract_analysis_frames(info, work / "frames", int(p.get("max_side", 1024)),
                                                  progress=self._progress(rid, "prepare"))
            except BaseException:
                shutil.rmtree(work, ignore_errors=True)  # never leave a half-prepared project
                raise
            dw, dh = info.display_size
            wi = {"video": str(video), "source_stamp": stamp, "analysis_w": w, "analysis_h": h, "num_frames": n,
                  "display_w": dw, "display_h": dh,
                  "fps": float(info.avg_frame_rate) if info.avg_frame_rate else None,
                  "source": {k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v)
                             for k, v in asdict(info).items()}}
            tmp = wj.with_name("work.json.tmp")
            tmp.write_text(json.dumps(wi, indent=1))
            os.replace(tmp, wj)
        proj = Project(work, wi)
        self._migrate(proj)
        self.project = proj
        return self._project_reply(proj)

    @staticmethod
    def _migrate(proj: Project) -> None:
        """Objects tracked before identity review existed get their mask continuity computed."""
        store = proj.store
        for oid in store.object_ids():
            try:
                meta = store.load_meta(oid)
                if meta.continuity >= CONT_VERSION:
                    continue
                update_continuity(store, meta)
                store.save_meta(meta)
            except Exception:  # unreadable objects are reported by _objects; never block opening
                traceback.print_exc(file=sys.stderr)

    def cmd_set_range(self, rid, p) -> dict:
        """Set (``range``: [lo, hi]) or clear (``range``: null) the work range."""
        proj = self._need_project()
        n = proj.wi["num_frames"]
        path = proj.work / "settings.json"
        try:
            cur = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            cur = {}
        if p.get("range") is None:
            cur.pop("work_range", None)
        else:
            lo, hi = (int(x) for x in p["range"])
            if not 0 <= lo <= hi < n:
                raise RequestError(f"range [{lo}, {hi}] outside 0..{n - 1}")
            cur["work_range"] = [lo, hi]
        tmp = path.with_name("settings.json.tmp")
        tmp.write_text(json.dumps(cur))
        os.replace(tmp, path)
        return {"work_range": list(self._work_range(proj)), "objects": self._objects(proj)}

    def cmd_status(self, rid, p) -> dict:
        proj = self._need_project()
        return {"objects": self._objects(proj), "work_range": list(self._work_range(proj))}

    def cmd_faces(self, rid, p) -> dict:
        proj = self._need_project()
        faces = detect_faces([self._frame_path(proj, int(p["frame"]))])[0]
        w, h = proj.wi["analysis_w"], proj.wi["analysis_h"]
        return {"faces": [{"box": [max(0.0, x0 / w), max(0.0, y0 / h), min(1.0, x1 / w), min(1.0, y1 / h)],
                           "confidence": c} for x0, y0, x1, y1, c in faces]}

    def cmd_preview(self, rid, p) -> dict:
        proj = self._need_project()
        prompt = self._prompt(proj, p, obj=1)
        predictor = self._predictor_for(p.get("model", "small"))
        t0 = time.perf_counter()
        mask, score = predict_frame(predictor, self._frame_path(proj, prompt.frame), prompt,
                                    p.get("precision", "fp16"))
        r, g, b = p.get("color", [255, 0, 0])
        rgba = np.zeros((*mask.shape, 4), np.uint8)
        rgba[mask] = (b, g, r, 255)  # OpenCV writes BGRA
        return {"frame": prompt.frame, "area": float(mask.mean()), "score": None if score != score else score,
                "present": bool(mask.any() and score > 0), "mask_png": _png_b64(rgba),
                "seconds": round(time.perf_counter() - t0, 2)}

    def cmd_track(self, rid, p) -> dict:
        proj = self._need_project()
        wi = proj.wi
        obj = int(p["obj"])
        if obj < 1:
            raise RequestError("obj must be >= 1")
        prompt = self._prompt(proj, p, obj)
        lo, hi = p.get("range") or (0, wi["num_frames"] - 1)
        lo, hi = int(lo), int(hi)
        if not 0 <= lo <= prompt.frame <= hi < wi["num_frames"]:
            raise RequestError(f"range [{lo}, {hi}] must contain frame {prompt.frame} and lie in "
                               f"0..{wi['num_frames'] - 1}")
        predictor = self._predictor_for(p.get("model", "small"))
        tracker = ChunkedTracker(predictor, proj.work / "frames", proj.store,
                                 (wi["analysis_w"], wi["analysis_h"]), wi["num_frames"],
                                 progress=self._progress(rid, "track"), precision=p.get("precision", "fp16"))
        t0 = time.perf_counter()
        st = tracker.track([prompt], lo, hi, note={"model": p.get("model", "small")})
        secs = time.perf_counter() - t0
        return {"obj": obj, "frames_tracked": st.frames_tracked, "seconds": round(secs, 1),
                "fps": round(st.frames_tracked / st.track_s, 2) if st.track_s else None,
                "objects": self._objects(proj)}

    def cmd_delete_object(self, rid, p) -> dict:
        proj = self._need_project()
        d = proj.work / "masks" / f"obj_{int(p['obj'])}"
        if d.exists():
            shutil.rmtree(d)
        return {"objects": self._objects(proj)}

    def cmd_review(self, rid, p) -> dict:
        """The user's verdict on a stretch of one object's track.

        ``ok``: it is the right person (the stretch stops being suspect).
        ``exclude``: it is someone/something else, so the frames become "lost" (no effect there;
        the app shows them as lost, and render asks the user to accept lost frames).
        """
        proj = self._need_project()
        n = proj.wi["num_frames"]
        obj = int(p["obj"])
        a, b = (int(x) for x in p["range"])
        if not 0 <= a <= b < n:
            raise RequestError(f"range [{a}, {b}] outside 0..{n - 1}")
        verdict = p.get("verdict")
        if verdict not in ("ok", "exclude"):
            raise RequestError("verdict must be 'ok' or 'exclude'")
        store = proj.store
        try:
            meta = store.load_meta(obj)
        except FileNotFoundError:
            raise RequestError(f"no tracked object {obj}") from None
        if verdict == "ok":
            meta.reviewed = merge_ranges(meta.reviewed + [[a, b]])
        else:
            empty = np.zeros((meta.height, meta.width), bool)
            for t in range(a, b + 1):
                r = meta.frames.get(t)
                if r is not None and r.present:
                    store.put(obj, t, empty)
                    meta.frames[t] = FrameResult(False, 0, r.score, None)
            meta.reviewed = subtract_range(meta.reviewed, a, b)
            # a prompt inside the excluded stretch no longer vouches for anything there
            meta.prompts = [q for q in meta.prompts if not a <= int(q["frame"]) <= b]
            store.flush()  # masks first: until meta is saved, render covers the recorded boxes
            try:
                update_continuity(store, meta, a, b)
            except Exception:  # never leave meta unsaved over it; segments fall back to gaps
                traceback.print_exc(file=sys.stderr)
                meta.continuity = 0
        store.save_meta(meta)
        return {"objects": self._objects(proj)}

    def cmd_overlay(self, rid, p) -> dict:
        """Tracked masks of all objects on one frame, tinted, as one transparent PNG."""
        proj = self._need_project()
        wi = proj.wi
        frame = self._check_frame(wi, int(p["frame"]))
        h, w = wi["analysis_h"], wi["analysis_w"]
        store = proj.store
        colors = {int(k): v for k, v in (p.get("colors") or {}).items()}
        rgba = np.zeros((h, w, 4), np.uint8)
        present, failed = [], []
        for oid in store.object_ids():
            try:
                m = store.get(oid, frame, (h, w))
            except Exception:  # report, never show a stale or partial overlay as if complete
                failed.append(oid)
                continue
            if m is None or not m.any():
                continue
            r, g, b = colors.get(oid, [255, 0, 0])
            rgba[m] = (b, g, r, 255)
            present.append(oid)
        return {"frame": frame, "present": present, "failed": failed,
                "mask_png": _png_b64(rgba) if present else None}

    def _check_source(self, proj: Project, p: dict) -> Path:
        """The project's source, unchanged since analysis, and the work range the app showed."""
        wi = proj.wi
        video = Path(wi["video"])
        if not video.is_file() or _source_stamp(video) != wi.get("source_stamp"):
            raise RequestError("원본 영상이 분석 이후 바뀌었거나 없습니다. 영상을 다시 열어 분석하세요.")
        # The app sends the work range it showed the user; if it changed since, every answer below
        # may be about other frames: ask again.
        if p.get("work_range") is not None and [int(x) for x in p["work_range"]] != list(self._work_range(proj)):
            raise RequestError("사용 구간이 바뀌었습니다. 다시 확인하세요.", code="range_changed")
        return video

    def _check_output(self, proj: Project, p: dict) -> tuple[list[dict], Path, Path]:
        """Checks shared by every output (render, matte): returns (objects, source, out)."""
        wi = proj.wi
        objs = self._objects(proj)
        if not objs:
            raise RequestError("no tracked objects to render")
        broken = [o for o in objs if "error" in o]
        if broken:
            raise RequestError("렌더할 수 없는 인물이 있습니다: " +
                               "; ".join(f"인물 {o['obj']}: {o['error']}" for o in broken))
        video = Path(wi["video"])
        out = Path(p["out"]).expanduser().resolve()
        if out == video.resolve() or (out.exists() and out.samefile(video)):
            raise RequestError("출력 파일이 원본 영상과 같습니다. 다른 이름으로 저장하세요.")
        self._check_source(proj, p)
        # Each risk the user accepts is sent as the exact [obj, a, b] list they were shown; any
        # other set (stale app list, range changed meanwhile) is refused and asked about again.
        for key, accept, code, what in (
                ("unanalysed_in_range", "accept_unanalysed", "unanalysed",
                 "추적하지 않은 구간이 있습니다. 그 구간에서는 얼굴이 노출됩니다"),
                ("suspect_ranges", "accept_suspect", "suspect",
                 "다른 사람으로 바뀌었을 수 있는 확인 필요 구간이 있습니다"),
                ("lost_in_range", "accept_lost", "lost",
                 "인물을 못 찾은 구간이 있습니다. 그 구간에서 인물이 보이면 가려지지 않습니다")):
            current = sorted([o["obj"], a, b] for o in objs for a, b in o[key])
            accepted = sorted(list(map(int, x)) for x in (p.get(accept) or []))
            if current and current != accepted:
                detail = ", ".join(f"인물 {oid}: {sum(1 for s in current if s[0] == oid)}구간"
                                   for oid in sorted({s[0] for s in current}))
                raise RequestError(f"{what} ({detail}).", code=code)
        return objs, video, out

    @staticmethod
    def _effect_settings(p: dict) -> EffectSettings:
        return EffectSettings(effect=p.get("effect", "mosaic"), region=p.get("region", "mask"),
                              block_px=int(p.get("block_px", 48)), blur_sigma_px=float(p.get("blur_sigma_px", 40)),
                              expand=float(p.get("expand", 0.12)), feather_px=int(p.get("feather_px", 12)))

    def cmd_export_matte(self, rid, p) -> dict:
        """Greyscale ProRes matte of every object (what a render would cover), full clip length,
        black outside the work range. Same checks as render."""
        proj = self._need_project()
        objs, video, out = self._check_output(proj, p)
        if out.suffix.lower() != ".mov":
            raise RequestError("매트는 .mov(ProRes)로만 저장합니다.")
        info = probe(video)
        if info.is_vfr:
            raise RequestError(
                f"가변 프레임레이트 영상(평균 {float(info.avg_frame_rate):.3f} fps, 기준 {float(info.frame_rate):.3f} fps)은 "
                "매트가 편집 프로그램의 프레임과 어긋날 수 있어 아직 지원하지 않습니다. 렌더(모자이크 영상)를 사용하세요.",
                code="vfr")
        s = self._effect_settings(p)
        out.parent.mkdir(parents=True, exist_ok=True)
        st = export_matte(info, proj.store, {o["obj"]: s for o in objs}, out, proj.wi["num_frames"],
                          work_range=self._work_range(proj), hardware=not p.get("software", False),
                          progress=self._progress(rid, "matte"))
        return {"out": str(out), "frames": st.frames, "covered_frames": st.covered_frames,
                "seconds": round(st.seconds, 1), "fps": round(st.fps, 1),
                "box_fallback_frames": {str(k): v for k, v in (st.box_fallback_frames or {}).items()}}

    def cmd_export_audio(self, rid, p) -> dict:
        """Speech / effects / music WAV stems of the clip's sound (see ``audio``), separated inside
        the work range, silent outside it, timecode-stamped to line up with the source.

        ``out_dir``: folder; ``base``: file name stem (default: the source's), giving
        ``<base>_speech.wav`` etc. Existing files are only replaced with ``overwrite: true``.
        Needs no tracked person. With ``source`` (an audio-only file, or any media path) no project
        is needed and the whole file is separated."""
        proj, video = self._audio_source(p)
        out_dir = Path(p["out_dir"]).expanduser().resolve()
        base = str(p.get("base") or video.stem)
        if (not base or base in (".", "..") or any(c in base for c in "/:\x00")
                or (base.startswith(".") and base != video.stem)):
            raise RequestError(f"잘못된 파일 이름: {base!r}")
        if out_dir.exists() and not out_dir.is_dir():
            raise RequestError(f"저장 위치가 폴더가 아닙니다: {out_dir}")
        paths = stem_paths(out_dir, base)
        existing = sorted(q.name for q in paths.values() if q.exists())
        if existing and not p.get("overwrite"):
            raise RequestError("이미 있는 파일: " + ", ".join(existing), code="exists")
        src = probe_audio(video)
        if src is None or src.num_samples <= 0:
            raise RequestError("이 파일에는 오디오가 없습니다.", code="no_audio")
        separator = self._separator_ready()
        time_range = self._audio_time_range(proj, video, src)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            st = export_stems(src, separator, paths, time_range, progress=self._progress(rid, "audio"),
                              overwrite=bool(p.get("overwrite")))
        except AudioExportError as e:
            raise RequestError(str(e)) from None
        return {"paths": {k: str(v) for k, v in paths.items()}, "seconds": round(st.seconds, 1),
                "speed": round(st.speed, 1), "separated": [round(x, 3) for x in st.separated],
                "level_db": st.level_db, "sample_rate": st.sample_rate, "num_samples": st.num_samples,
                "time_reference": st.time_reference, "timecode": src.timecode, "warning": st.warning}

    def _audio_source(self, p) -> tuple[Project | None, Path]:
        """``source`` (any media file, used whole) or the open project's checked source."""
        if p.get("source"):
            path = Path(p["source"]).expanduser().resolve()
            if not path.is_file():
                raise RequestError(f"파일이 없습니다: {path}")
            return None, path
        proj = self._need_project()
        return proj, self._check_source(proj, p)

    def _separator_ready(self):
        if self._separator is None:
            if not checkpoint_path(self.ckpt_dir).is_file():
                raise RequestError(
                    f"음성 분리 모델이 없습니다. {CHECKPOINT} 를 {self.ckpt_dir} 에 내려받으세요 "
                    f"(README 참고: {CHECKPOINT_URL}).", code="model_missing")
            try:
                self._separator = load_separator(self.ckpt_dir, self.device)
            except AudioExportError as e:
                raise RequestError(str(e), code="model_missing") from None
        return self._separator

    def _audio_time_range(self, proj: Project | None, video: Path, src) -> tuple[float, float] | None:
        """The work range in seconds of the video timeline (None: the whole file)."""
        if proj is None:
            return None
        n = proj.wi["num_frames"]
        lo, hi = self._work_range(proj)
        if (lo, hi) == (0, n - 1):
            return None
        if probe(video).is_vfr:
            # frame index / fps drifts on variable-rate clips: use the frames' real times
            times = video_frame_times(video)
            if len(times) < 2:
                raise RequestError("영상 프레임 시간을 읽을 수 없습니다.")
            t0 = times[min(lo, len(times) - 1)]
            t1 = times[hi + 1] if hi + 1 < len(times) else times[-1] + (times[-1] - times[-2])
            return (t0 - src.video_start, t1 - src.video_start)
        fps = float(proj.wi.get("fps") or 0) or float(src.frame_rate)
        return (lo / fps, (hi + 1) / fps)

    def _media(self, p) -> Path:
        """``source`` or the open project's video (whole file, no work range)."""
        if p.get("source"):
            return self._audio_source(p)[1]
        return self._check_source(self._need_project(), {})

    def cmd_analyze_audio(self, rid, p) -> dict:
        """Separate the whole sound of the media (``source`` or the open video) once and keep it
        (see ``stem_cache``) so the app can play and mix it, and ``remix`` only mixes. Returns the
        entry: ``stems`` / ``original`` WAV paths, ``sample_rate``, ``num_samples``, ``offset``
        (seconds of the video timeline at the files' first sample), ``cached``. With
        ``only_cached: true`` nothing is separated: ``{"cached": false}`` when there is no entry."""
        media = self._media(p)
        hit = stem_cache.lookup(self.stem_root, media)
        if hit:
            return {**hit, "cached": True}
        if p.get("only_cached"):
            return {"cached": False}
        src = probe_audio(media)
        if src is None or src.num_samples <= 0:
            raise RequestError("이 파일에는 오디오가 없습니다.", code="no_audio")
        separator = self._separator_ready()
        stem_cache.sweep_partial(self.stem_root)
        try:
            entry = stem_cache.build(self.stem_root, src, separator, progress=self._progress(rid, "audio"))
        except AudioExportError as e:
            raise RequestError(str(e)) from None
        return {**entry, "cached": False}

    def cmd_remix(self, rid, p) -> dict:
        """A new file with the clip's sound replaced: separated stems mixed with ``gains`` (dB per
        stem, null = muted; default music off, speech +4, effects -6) inside the work range, the
        original sound outside it. Videos keep their video stream (copied) and timecode track in
        a .mov; audio-only sources give a .wav. ``out``: path (suffix is set from the source)."""
        if not isinstance(p.get("out"), str) or not p["out"]:
            raise RequestError("저장할 파일(out)을 지정하세요.")
        proj, source = self._audio_source(p)
        src = probe_audio(source)
        if src is None or src.num_samples <= 0:
            raise RequestError("이 파일에는 오디오가 없습니다.", code="no_audio")
        # same test as `probe` (album art is no video): audio files give a WAV
        video_info = probe(source) if self.cmd_probe(rid, {"path": str(source)})["has_video"] else None
        out = output_suffix(video_info is not None, Path(p["out"]).expanduser().resolve())
        if out.exists() and not p.get("overwrite"):
            raise RequestError(f"이미 있는 파일: {out.name}", code="exists")
        if out.parent.exists() and not out.parent.is_dir():
            raise RequestError(f"저장 위치가 폴더가 아닙니다: {out.parent}")
        gains = p.get("gains") or {}
        if not isinstance(gains, dict) or any(k not in STEMS for k in gains):
            raise RequestError(f"잘못된 음량 설정: {gains!r}")
        try:  # cheap checks before loading the model
            gains_linear({**DEFAULT_GAINS_DB, **gains})
            check_not_source(out, source)
        except AudioExportError as e:
            raise RequestError(str(e)) from None
        hit = stem_cache.lookup(self.stem_root, source)  # already separated: only mix
        separator = None if hit else self._separator_ready()
        time_range = self._audio_time_range(proj, source, src)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            st = remix(src, video_info, separator, out, {**DEFAULT_GAINS_DB, **gains}, time_range,
                       progress=self._progress(rid, "audio"), overwrite=bool(p.get("overwrite")),
                       stems=stem_cache.stem_paths(hit) if hit else None)
        except AudioExportError as e:
            raise RequestError(str(e)) from None
        return {"out": str(st.out), "seconds": round(st.seconds, 1), "speed": round(st.speed, 1),
                "separated": [round(x, 3) for x in st.separated], "clipped": st.clipped,
                "has_video": video_info is not None,
                "level_db": st.level_db or (hit or {}).get("level_db", {}), "warning": st.warning,
                "reused": hit is not None}

    def cmd_render(self, rid, p) -> dict:
        """Render every object of the project. There is deliberately no way to leave one out:
        a person the user selected is never silently dropped from the output."""
        proj = self._need_project()
        store = proj.store
        objs, video, out = self._check_output(proj, p)
        s = self._effect_settings(p)
        out.parent.mkdir(parents=True, exist_ok=True)
        enc = EncodeSettings(codec=p.get("codec", "hevc"), hardware=not p.get("software", False),
                             bitrate=p.get("bitrate"))
        info = probe(video)
        st = render(info, store, {o["obj"]: s for o in objs}, out, enc, progress=self._progress(rid, "render"),
                    work_range=self._work_range(proj))
        return {"out": str(out), "frames": st.frames, "seconds": round(st.seconds, 1), "fps": round(st.fps, 1),
                "lost_ranges": {str(k): v for k, v in st.lost_ranges.items()},
                "box_fallback_frames": {str(k): v for k, v in st.box_fallback_frames.items()}}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o).__name__)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="mantyblur-engine", description=__doc__.splitlines()[0])
    ap.add_argument("--projects", default=str(DEFAULT_PROJECTS_DIR))
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    # The protocol owns the real stdout. Anything else that prints (libraries, warnings) goes to
    # stderr so it can never corrupt the JSON stream.
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    Server(proto, Path(a.projects), Path(a.ckpt_dir), a.device).serve(sys.stdin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
