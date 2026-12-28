"""Engine server protocol, driven through a real child process like the app does (no SAM model)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from mantyblur_engine.masks import FrameResult, MaskStore, TrackMeta, bbox_of

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class Engine:
    def __init__(self, projects, device="cpu"):
        self.p = subprocess.Popen([sys.executable, "-m", "mantyblur_engine.server", "--projects", str(projects),
                                   "--device", device], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.ready = self._read()
        self.next_id = 0

    def _read(self):
        line = self.p.stdout.readline()
        assert line, "engine exited"
        return json.loads(line)

    def call(self, cmd, **params):
        self.next_id += 1
        rid = self.next_id
        self.p.stdin.write(json.dumps({"id": rid, "cmd": cmd, "params": params}) + "\n")
        self.p.stdin.flush()
        events = []
        while True:
            m = self._read()
            if m.get("id") != rid:
                continue
            events.append(m)
            if m["event"] in ("result", "error", "cancelled"):
                return m, events

    def close(self):
        self.p.stdin.close()
        assert self.p.wait(timeout=20) == 0


@pytest.fixture
def clip(tmp_path):
    src = tmp_path / "clip.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
    return src


@needs_ffmpeg
def test_server_open_overlay_render_flow(tmp_path, clip):
    eng = Engine(tmp_path / "projects")
    try:
        assert eng.ready["event"] == "ready" and eng.ready["protocol"] == 1

        r, _ = eng.call("overlay", frame=0)
        assert r["event"] == "error" and "no video open" in r["message"]

        r, events = eng.call("open", video=str(clip))
        assert r["event"] == "result", r
        assert r["num_frames"] == 30 and r["objects"] == [] and r["fps"] == pytest.approx(30)
        assert (r["display_w"], r["display_h"]) == (320, 240)
        work = r["work"]

        # reopening the same file reuses the analysis frames (no prepare progress)
        r2, events2 = eng.call("open", video=str(clip))
        assert r2["work"] == work and not [e for e in events2 if e["event"] == "progress"]

        r, _ = eng.call("render", out=str(tmp_path / "o.mov"))
        assert r["event"] == "error" and "no tracked objects" in r["message"]

        # fake a tracked object covering only part of the video
        store = MaskStore(tmp_path / "projects" / work.split("/")[-1] / "masks")
        meta = TrackMeta(2, r2["analysis_w"], r2["analysis_h"], 30)
        m = np.zeros((r2["analysis_h"], r2["analysis_w"]), bool)
        m[10:40, 20:60] = True
        for t in range(20):
            store.put(2, t, m)
            meta.frames[t] = FrameResult(True, int(m.sum()), 5.0, bbox_of(m))
        store.flush()
        store.save_meta(meta)

        r, _ = eng.call("status")
        (o,) = r["objects"]
        assert o["obj"] == 2 and o["present_ranges"] == [[0, 19]] and o["unanalysed_ranges"] == [[20, 29]]
        # no prompt recorded for it: the whole track is unverified
        assert o["suspect_ranges"] == [[0, 19]] and o["segments"][0]["status"] == "suspect"

        r, _ = eng.call("overlay", frame=5, colors={"2": [0, 255, 0]})
        assert r["present"] == [2] and r["mask_png"]
        r, _ = eng.call("overlay", frame=25)
        assert r["present"] == [] and r["mask_png"] is None

        out = tmp_path / "o.mov"
        r, _ = eng.call("render", out=str(out), codec="h264", software=True)
        assert r["event"] == "error" and r["code"] == "unanalysed" and not out.exists()
        r, _ = eng.call("render", out=str(out), codec="h264", software=True, accept_unanalysed=[[2, 20, 29]])
        assert r["event"] == "error" and "확인 필요" in r["message"] and not out.exists()
        assert r["code"] == "suspect"
        r, _ = eng.call("render", out=str(out), codec="h264", software=True, accept_unanalysed=[[2, 20, 29]],
                        accept_suspect=[[2, 0, 5]])  # not what is on disk: asked again
        assert r["event"] == "error" and r["code"] == "suspect" and not out.exists()
        r, _ = eng.call("render", out=str(out), codec="h264", software=True, accept_unanalysed=[[2, 20, 29]],
                        accept_suspect=[[2, 0, 19]], work_range=[0, 20])
        assert r["event"] == "error" and r["code"] == "range_changed"
        r, events = eng.call("render", out=str(out), codec="h264", software=True, accept_unanalysed=[[2, 20, 29]],
                             accept_suspect=[[2, 0, 19]], work_range=[0, 29])
        assert r["event"] == "result" and r["frames"] == 30 and out.exists()
        assert [e for e in events if e["event"] == "progress"][-1]["done"] == 30

        r, _ = eng.call("faces", frame=0)
        assert r["event"] == "result" and r["faces"] == []

        r, _ = eng.call("preview", frame=0)  # no box/points
        assert r["event"] == "error"

        r, _ = eng.call("delete_object", obj=2)
        assert r["objects"] == []

        r, _ = eng.call("nope")
        assert r["event"] == "error" and "unknown command" in r["message"]
    finally:
        eng.close()


@needs_ffmpeg
def test_server_rejects_dangerous_or_broken_requests(tmp_path, clip):
    eng = Engine(tmp_path / "projects")
    try:
        # malformed requests are answered, and the engine keeps serving
        for bad in ['[1, 2]', '{"id": 50, "cmd": ["x"]}', '{"id": 51, "cmd": "status", "params": [1]}', 'not json']:
            eng.p.stdin.write(bad + "\n")
            eng.p.stdin.flush()
            assert eng._read()["event"] == "error"
        r, _ = eng.call("hello")
        assert r["event"] == "result"

        r, _ = eng.call("open", video=str(clip))
        work = tmp_path / "projects" / r["work"].split("/")[-1]
        store = MaskStore(work / "masks")
        m = np.zeros((r["analysis_h"], r["analysis_w"]), bool)
        m[10:40, 20:60] = True
        meta = TrackMeta(1, r["analysis_w"], r["analysis_h"], 30)
        for t in range(30):
            store.put(1, t, m)
            meta.frames[t] = FrameResult(True, int(m.sum()), 5.0, bbox_of(m))
        store.flush()
        store.save_meta(meta)

        # rendering over the source is refused (ffmpeg -y would truncate it while reading)
        r, _ = eng.call("render", out=str(clip), codec="h264", software=True)
        assert r["event"] == "error" and "원본" in r["message"]
        assert clip.stat().st_size > 0

        # a track range that does not contain the prompt frame or leaves the video is refused
        r, _ = eng.call("track", obj=1, frame=5, box=[0.1, 0.1, 0.3, 0.3], range=[10, 20])
        assert r["event"] == "error" and "range" in r["message"]
        r, _ = eng.call("track", obj=1, frame=5, box=[0.1, 0.1, 0.3, 0.3], range=[0, 999])
        assert r["event"] == "error"

        # an object whose meta is unreadable (crash mid-write) or missing (first track killed)
        # is reported, never dropped, and blocks rendering
        (work / "masks" / "obj_2").mkdir(parents=True)
        (work / "masks" / "obj_3").mkdir(parents=True)
        (work / "masks" / "obj_3" / "meta.json").write_text('{"obj_id": 3, "frames": {')
        r, _ = eng.call("status")
        errs = {o["obj"]: o.get("error") for o in r["objects"]}
        assert errs[1] is None and errs[2] and errs[3]
        out = tmp_path / "o.mov"
        r, _ = eng.call("render", out=str(out), codec="h264", software=True)
        assert r["event"] == "error" and "인물 2" in r["message"] and "인물 3" in r["message"]
        assert not out.exists()
        eng.call("delete_object", obj=2)
        eng.call("delete_object", obj=3)
        r, _ = eng.call("render", out=str(out), codec="h264", software=True)
        assert r["event"] == "error" and "확인 필요" in r["message"]
        r, _ = eng.call("review", obj=1, range=[0, 29], verdict="ok")
        assert r["objects"][0]["suspect_ranges"] == []
        r, _ = eng.call("render", out=str(out), codec="h264", software=True)
        assert r["event"] == "result" and out.exists()

        # a request cancelled while still queued never runs
        eng.next_id += 1
        first, second = eng.next_id, eng.next_id + 1
        eng.next_id += 1
        out2 = tmp_path / "o2.mov"
        for rid in (first, second):
            eng.p.stdin.write(json.dumps({"id": rid, "cmd": "render", "params": {
                "out": str(tmp_path / f"q{rid}.mov"), "codec": "h264", "software": True}}) + "\n")
        eng.p.stdin.write(json.dumps({"id": 900, "cmd": "cancel", "params": {"target": second}}) + "\n")
        eng.p.stdin.flush()
        done = {}
        while len(done) < 2:
            m_ = eng._read()
            if m_.get("id") in (first, second) and m_["event"] in ("result", "error", "cancelled"):
                done[m_["id"]] = m_["event"]
        assert done[second] == "cancelled" and not (tmp_path / f"q{second}.mov").exists()
        assert not out2.exists()
    finally:
        eng.close()


@needs_ffmpeg
def test_server_review_marks_and_excludes_switched_segments(tmp_path, clip):
    eng = Engine(tmp_path / "projects")
    try:
        r, _ = eng.call("open", video=str(clip))
        w, h = r["analysis_w"], r["analysis_h"]
        work = tmp_path / "projects" / r["work"].split("/")[-1]
        store = MaskStore(work / "masks")
        a = np.zeros((h, w), bool)
        a[10:40, 20:60] = True
        b = np.zeros((h, w), bool)
        b[50:90, 200:260] = True  # another person, elsewhere
        meta = TrackMeta(1, w, h, 30)
        for t in range(30):
            m = a if t < 15 else b
            store.put(1, t, m)
            meta.frames[t] = FrameResult(True, int(m.sum()), 9.0, bbox_of(m))
        meta.prompts = [{"frame": 5}]
        store.flush()
        store.save_meta(meta)

        # an object tracked before continuity existed is upgraded when the video is opened
        r, _ = eng.call("open", video=str(clip))
        (o,) = r["objects"]
        assert [(s_["range"], s_["reason"], s_["status"]) for s_ in o["segments"]] == [
            ([0, 14], "start", "anchor"), ([15, 29], "jump", "suspect")]
        assert o["suspect_ranges"] == [[15, 29]]

        r, _ = eng.call("review", obj=1, range=[15, 29], verdict="maybe")
        assert r["event"] == "error"
        r, _ = eng.call("review", obj=1, range=[15, 40], verdict="ok")
        assert r["event"] == "error"
        r, _ = eng.call("review", obj=9, range=[0, 1], verdict="ok")
        assert r["event"] == "error"

        r, _ = eng.call("review", obj=1, range=[15, 29], verdict="exclude")
        (o,) = r["objects"]
        assert o["present_ranges"] == [[0, 14]] and o["lost_ranges"] == [[15, 29]] and o["suspect_ranges"] == []
        assert o["lost_in_range"] == [[15, 29]]
        # lost frames are published only with the exact list the user was shown
        out = tmp_path / "x.mov"
        r, _ = eng.call("render", out=str(out), codec="h264", software=True)
        assert r["event"] == "error" and r["code"] == "lost" and not out.exists()
        r, _ = eng.call("render", out=str(out), codec="h264", software=True, accept_lost=[[1, 15, 28]])
        assert r["event"] == "error" and r["code"] == "lost"
        r, _ = eng.call("render", out=str(out), codec="h264", software=True, accept_lost=[[1, 15, 29]])
        assert r["event"] == "result" and out.exists()
        assert store.get(1, 20, (h, w)) is not None and not store.get(1, 20, (h, w)).any()
        r, _ = eng.call("overlay", frame=20)
        assert r["present"] == []
    finally:
        eng.close()


@needs_ffmpeg
def test_server_work_range_limits_checks_and_exports_matte(tmp_path, clip):
    eng = Engine(tmp_path / "projects")
    try:
        r, _ = eng.call("open", video=str(clip))
        assert r["work_range"] == [0, 29]
        w, h = r["analysis_w"], r["analysis_h"]
        store = MaskStore(tmp_path / "projects" / r["work"].split("/")[-1] / "masks")
        a = np.zeros((h, w), bool)
        a[10:40, 20:60] = True
        b = np.zeros((h, w), bool)
        b[50:90, 200:260] = True
        meta = TrackMeta(1, w, h, 30)
        for t in range(5, 25):  # tracked 5..24 only; a jump to someone else from 18
            m = a if t < 18 else b
            store.put(1, t, m)
            meta.frames[t] = FrameResult(True, int(m.sum()), 9.0, bbox_of(m))
        meta.prompts = [{"frame": 8}]
        meta.continuity = 0
        store.flush()
        store.save_meta(meta)
        r, _ = eng.call("open", video=str(clip))  # computes continuity
        (o,) = r["objects"]
        assert o["suspect_ranges"] == [[18, 24]] and o["unanalysed_in_range"] == [[0, 4], [25, 29]]

        r, _ = eng.call("set_range", range=[3, 40])
        assert r["event"] == "error"
        r, _ = eng.call("set_range", range=[6, 15])
        assert r["work_range"] == [6, 15]
        (o,) = r["objects"]
        # outside the range: neither the suspect segment nor the untracked frames block output
        assert o["suspect_ranges"] == [] and o["unanalysed_in_range"] == [] and o["lost_in_range"] == []
        assert [s_["active"] for s_ in o["segments"]] == [True, False]
        r, _ = eng.call("open", video=str(clip))
        assert r["work_range"] == [6, 15]  # persisted with the project

        out = tmp_path / "m.mp4"
        r, _ = eng.call("export_matte", out=str(out), software=True)
        assert r["event"] == "error" and ".mov" in r["message"]
        out = tmp_path / "m.mov"
        r, ev = eng.call("export_matte", out=str(out), software=True)
        assert r["event"] == "result", r
        assert r["frames"] == 30 and r["covered_frames"] == 10 and out.exists()
        assert [e for e in ev if e["event"] == "progress"][-1]["stage"] == "matte"
        r, _ = eng.call("export_matte", out=str(clip), software=True)
        assert r["event"] == "error" and "원본" in r["message"]

        r, _ = eng.call("set_range", range=None)
        assert r["work_range"] == [0, 29]
        r, _ = eng.call("export_matte", out=str(out), software=True)
        assert r["event"] == "error" and r["code"] == "unanalysed"
    finally:
        eng.close()
