"""실시간 도난감지 데모 (Jetson + USB 카메라).
- 입력 정책: Latest-frame (14주차) — 카메라 스레드가 최신 프레임 1장만 보관, 처리 루프는 항상 가장 새 프레임만 처리
- 화면 표시: FSM 상태 · 판정 경로(FAST 바로 결론 / ESCALATE 상위 판정 / HOLD 보류) · 처리 fps
- 실패 처리: 카메라 끊김 → 판정 보류(UNKNOWN) + 재연결 시도, VLM 실패 → 경량 결과, 조명 변화 → 보류
- 결과 보기: 노트북 브라우저 http://192.168.55.1:8090  (녹화본: --record)

예)
  bash ~/cam_setup.sh                       # 자동 노출·WB 끄기 (먼저)
  python3 live_demo.py --mode P --backend ort --record demo.mp4 \
      --llama-server ~/llama.cpp/build/bin/llama-server \
      --vlm-model ~/vlm_lab/models/smolvlm2/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf \
      --mmproj ~/vlm_lab/models/smolvlm2/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf
  # 카메라 없이 연습: --camera clips/c001_T1_on.mp4  (영상을 실시간 속도로 재생해 입력)
시작하면 2초 동안 빈 책상을 비춰 둔다(기준 화면). 터미널에서  r + Enter = 기준 화면 다시 잡기,  q + Enter = 종료
"""
import argparse, contextlib, csv, http.server, os, sys, threading, time

import cv2
import numpy as np

from theft.config import Cfg
from theft.pipeline import Scene, TAKEN
from theft.s1_person import PersonDetector
from main import decide

PATH_TEXT = {"light": "FAST (light)", "vlm": "ESCALATE (VLM)", "fallback": "FALLBACK (VLM fail)",
             "input_error": "HOLD (input)", "no_take": "-"}


# ---------------- 카메라: 최신 프레임 1장만 보관 ----------------
class Camera:
    def __init__(self, src, w, h, fps):
        self.src, self.w, self.h, self.fps = src, w, h, fps
        self.is_file = isinstance(src, str) and os.path.isfile(src)
        self.lock = threading.Lock()
        self.frame, self.t, self.seq = None, 0.0, 0
        self.lost, self.lost_since, self.reconnects, self.dropped = False, None, 0, 0
        self.running = True
        self.cap = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        if self.is_file:
            cap = cv2.VideoCapture(self.src)
        else:
            cap = cv2.VideoCapture(int(self.src), cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap if cap.isOpened() else None

    def _loop(self):
        fail_since, last_try = None, 0.0
        period = 1.0 / (self.fps or 30)
        while self.running:
            if self.cap is None:
                if time.time() - last_try >= 2.0:       # 끊기면 2초마다 재연결 시도
                    last_try = time.time()
                    self.cap = self._open()
                    if self.cap is not None and self.lost:
                        self.reconnects += 1
                        self.lost, self.lost_since = False, None
                        fail_since = None
                if self.cap is None:
                    self._mark_lost()
                    time.sleep(0.1)
                    continue
            t0 = time.time()
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:                        # 연습 영상 끝 → 처음부터 다시
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fail_since = fail_since or time.time()
                if time.time() - fail_since >= 1.0:     # 1초 이상 못 읽으면 '끊김'
                    self.cap.release()
                    self.cap = None
                    self._mark_lost()
                time.sleep(0.02)
                continue
            fail_since = None
            with self.lock:
                if self.frame is not None:
                    self.dropped += 1                   # 처리 못 하고 덮어쓴 프레임 (latest-frame 정책)
                self.frame, self.t, self.seq = f, time.time(), self.seq + 1
            if self.is_file:                            # 파일은 실시간 속도로
                time.sleep(max(0.0, period - (time.time() - t0)))

    def _mark_lost(self):
        if not self.lost:
            self.lost, self.lost_since = True, time.time()

    def latest(self):
        with self.lock:
            f, t, s = self.frame, self.t, self.seq
            self.frame = None                           # 꺼내 간 프레임은 비움
        return f, t, s


# ---------------- 브라우저로 보기 (MJPEG) ----------------
class Stream:
    def __init__(self, port):
        self.jpg = None
        self.cond = threading.Condition()
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with outer.cond:
                            outer.cond.wait(timeout=2)
                            jpg = outer.jpg
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except Exception:
                    pass

        srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def push(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cond:
                self.jpg = buf.tobytes()
                self.cond.notify_all()


# ---------------- 화면 그리기 ----------------
COLORS = {"red": (0, 0, 230), "green": (0, 170, 0), "amber": (0, 165, 255), "gray": (110, 110, 110)}


def big_alert(out, color, title, sub=""):
    """평가용 큰 알림: 화면 전체 테두리 + 가운데 위쪽 큰 글씨 (화면만 보고 바로 알 수 있게)."""
    h, w = out.shape[:2]
    col = COLORS[color]
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), col, 28)
    scale, th = 3.2, 8
    (tw, tht), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, scale, th)
    x, y = (w - tw) // 2, 150
    cv2.rectangle(out, (x - 30, y - tht - 30), (x + tw + 30, y + 30), col, -1)
    cv2.putText(out, title, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)
    if sub:
        (sw_, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(out, ((w - sw_) // 2 - 12, y + 40), ((w + sw_) // 2 + 12, y + 80), (0, 0, 0), -1)
        cv2.putText(out, sub, ((w - sw_) // 2, y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


def draw(img, scene, info):
    out = img.copy()
    for b in scene.boxes:
        x1, y1, x2, y2 = map(int, b[:4])
        tid = b[5] if len(b) > 5 else "?"
        owner = scene.owner_tids and tid == scene.owner_tids[0]
        col = (255, 160, 0) if owner else (0, 220, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"ID {tid}" + (" owner" if owner else ""), (x1 + 4, max(24, y2 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    if scene.obj_box is not None:
        x1, y1, x2, y2 = map(int, scene.obj_box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 230, 255), 2)
        cv2.putText(out, "object", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 2, cv2.LINE_AA)

    # 아래쪽 작은 상태 줄 (FSM 상태 · 판정 경로 · fps — 가산점 표시 항목)
    h = out.shape[0]
    lines = [f"STATE {info['state']}  |  PATH {info['path']}",
             f"FPS {info['fps']:.1f} proc  YOLO {info['yolo_ms']:.0f}ms  gate {'ON' if scene.gate else 'off'}  "
             f"light {scene.light*100:.0f}% gain {scene.gain:.2f}  tracks {scene.tracker.next_id - 1}  dropped {info['dropped']}  t {info['t']:.1f}s"]
    cv2.rectangle(out, (28, h - 28 - 26 * len(lines) - 8), (900, h - 28), (0, 0, 0), -1)
    for i, s_ in enumerate(lines):
        cv2.putText(out, s_, (38, h - 28 - 26 * (len(lines) - 1 - i) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (255, 255, 255), 1, cv2.LINE_AA)
    big_alert(out, *info["alert"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="카메라 번호(0) 또는 연습용 영상 파일")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8090, help="브라우저로 볼 포트 (llama-server는 8080)")
    ap.add_argument("--record", default=None, help="화면(상태 표시 포함) 녹화 파일, 예: demo.mp4")
    ap.add_argument("--log", default="live_log.csv")
    ap.add_argument("--mode", default="P", choices=["B1", "P", "B3"])
    ap.add_argument("--model", default="models/yolo11n.onnx")
    ap.add_argument("--backend", default="ort", choices=["onnx", "ort", "ultralytics"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--debounce", type=float, default=1.0)
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--vlm-timeout", type=float, default=3.0)
    ap.add_argument("--vlm-mode", default="direct", choices=["attr", "direct", "both"])
    ap.add_argument("--duration", type=float, default=0, help="이 시간(초) 뒤 자동 종료 (0=계속)")
    ap.add_argument("--unknown-as", default="unknown", choices=["unknown", "theft", "normal"],
                    help="UNKNOWN 판정을 화면에 어떻게 보일지 (평가 화면은 빨강/초록만 정의됨)")
    ap.add_argument("--leave-sec", type=float, default=0.7,
                    help="반출 뒤 화면에서 사람이 이만큼 안 보이면(=B 퇴장) 판정을 확정해 표시")
    ap.add_argument("--no-adapt", action="store_true", help="v9 조명 적응(밝기 보정·기준 재설정) 끄기 = v8 동작")
    a = ap.parse_args()

    cfg = Cfg()
    cfg.debounce_sec, cfg.det_imgsz = a.debounce, a.imgsz
    cfg.live_adapt = not a.no_adapt                  # v9: 실시간 조명 적응 (끄려면 --no-adapt)
    cfg.bg_require_empty = True                      # 실행 뒤 손을 못 대므로: 사람 없고 조용할 때 스스로 기준 화면
    cfg_light = dict(lo=12.0, hi=25.0, use_bottom=True, skin_guard=None if a.no_adapt else 40.0)
    det = PersonDetector(a.model, a.backend, cfg.det_conf, cfg.det_imgsz)

    vlm, server = None, contextlib.nullcontext()
    if a.mode in ("P", "B3"):
        from theft.s3_vlm import VLMJudge, LlamaServer
        if a.llama_server:
            server = LlamaServer(a.llama_server, a.vlm_model, a.mmproj)
            url = server.url
        else:
            url = a.server_url or "http://127.0.0.1:8080"
        vlm = VLMJudge(url, a.vlm_timeout)

    stream = Stream(a.port)
    cmd = {"reset": False, "quit": False}

    def stdin_loop():
        for line in sys.stdin:
            c = line.strip().lower()
            if c == "r":
                cmd["reset"] = True
            elif c == "q":
                cmd["quit"] = True
                break
    threading.Thread(target=stdin_loop, daemon=True).start()

    logf = open(a.log, "w", newline="", encoding="utf-8")
    log = csv.writer(logf)
    log.writerow(["wall_time", "t", "event", "detail"])

    def ev(t, name, detail=""):
        log.writerow([time.strftime("%H:%M:%S"), round(t, 2), name, detail])
        logf.flush()
        print(f"[{t:6.1f}s] {name} {detail}")

    with server:
        cam = Camera(a.camera, a.width, a.height, a.fps)
        print(f">>> 브라우저: http://192.168.55.1:{a.port}   (r+Enter: 기준 화면 다시, q+Enter: 종료)")
        print(">>> 화면에 사람이 없으면 자동으로 기준 화면을 잡습니다 (STARTING → NORMAL)")
        writer = None
        shots = {}
        scene, t0 = None, None
        judge = {"thread": None, "verdict": "", "path": "-", "done_for": None, "shown": False, "pred": None}
        fps_ema, last_proc, n_ev = 0.0, None, 0
        lost_logged = False
        period = 1.0 / cfg.proc_fps
        start_wall = time.time()

        def new_scene(W, H, why):
            nonlocal scene, t0, n_ev
            scene, t0, n_ev = Scene(det, cfg, W, H), None, 0
            shots.clear()
            judge.update(thread=None, verdict="", path="-", done_for=None, shown=False, pred=None)
            ev(0, "RESET", why)

        def run_judge(snapshot, detect_t):
            t_s3 = time.perf_counter()
            pred, by, light, score, vinfo, s3 = decide(snapshot, a.mode, vlm, cfg_light, a.vlm_mode)
            e2e = (detect_t - snapshot["t_take_est"]) + s3 if snapshot["t_take_est"] is not None else None
            judge["verdict"] = f"{pred}  (t_take {snapshot['t_take_est']}s, E2E {e2e:.1f}s)" if e2e is not None else pred
            judge["path"] = PATH_TEXT.get(by, by)
            judge["pred"] = pred
            ev(detect_t, "VERDICT", f"{pred} path={by} light={light} score={score} s3={s3:.2f}s "
                                    f"t_take={snapshot['t_take_est']} e2e(반출→판정)={e2e:.2f}s" if e2e is not None else pred)
            try:                                       # v9: 판정 근거 확인용 — 특징 차이 + 주인/가져간 사람 사진 저장
                keys = ("d_top", "d_bot", "d_skin", "d_tex", "top_L", "skin_used", "same_answer", "vlm_s", "error", "conflict", "reason", "input_error")
                ev(detect_t, "DETAIL", " ".join(f"{k}={vinfo[k]}" for k in keys if isinstance(vinfo, dict) and k in vinfo))
                rows = []
                for crops in (snapshot.get("owner") or [], snapshot.get("taker") or []):
                    tiles = [cv2.resize(c[1], (120, 240)) for c in crops[:5] if c[1] is not None and c[1].size]
                    tiles += [np.zeros((240, 120, 3), np.uint8)] * (5 - len(tiles))
                    rows.append(np.hstack(tiles))
                fn = f"verdict_{time.strftime('%H%M%S')}.jpg"
                cv2.imwrite(fn, np.vstack(rows))
                ev(detect_t, "CROPS", f"{fn} (위: 주인, 아래: 가져간 사람)")
            except Exception as e:
                ev(detect_t, "CROPS", f"저장 실패 {e}")

        try:
            while not cmd["quit"]:
                if a.duration and time.time() - start_wall >= a.duration:
                    break
                frame, tcap, _ = cam.latest()
                if cam.lost:                                       # ---- 카메라 끊김: 판정 보류 ----
                    blank = np.zeros((a.height, a.width, 3), np.uint8)
                    big_alert(blank, "amber", "CAMERA LOST", "hold (UNKNOWN), reconnecting every 2 s")
                    stream.push(blank)
                    if not lost_logged:
                        ev((time.time() - start_wall), "CAMERA_LOST", "판정 보류(UNKNOWN), 2초마다 재연결 시도")
                        lost_logged = True
                    scene = None                                   # 다시 연결되면 기준 화면부터 새로
                    time.sleep(0.2)
                    continue
                if lost_logged:
                    ev((time.time() - start_wall), "CAMERA_OK", f"재연결 {cam.reconnects}회")
                    lost_logged = False
                if frame is None:
                    time.sleep(0.005)
                    continue
                H, W = frame.shape[:2]
                if scene is None or cmd["reset"]:
                    cmd["reset"] = False
                    new_scene(W, H, "start" if cam.reconnects == 0 else f"camera reconnected #{cam.reconnects}")
                if t0 is None:
                    t0 = tcap
                t = tcap - t0

                a_ = time.perf_counter()
                calls0, ms0 = det.calls, det.total_ms
                scene.step(frame, t)
                dt = time.perf_counter() - a_
                yolo_ms = (det.total_ms - ms0) / max(det.calls - calls0, 1) if det.calls > calls0 else 0.0
                now = time.perf_counter()
                if last_proc is not None:
                    inst = 1.0 / max(now - last_proc, 1e-3)
                    fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
                last_proc = now

                # 새 이벤트 로그
                while n_ev < len(scene.events):
                    et, name = scene.events[n_ev]
                    ev(et, name)
                    n_ev += 1

                # 반출 → 판정 계산은 바로 시작(별도 스레드), 화면 표시는 B가 화면을 떠난 뒤 확정
                if scene.state == TAKEN and judge["done_for"] != scene.taken_t:
                    judge.update(done_for=scene.taken_t, verdict="", path="...", shown=False, pred=None)
                    snap = scene.result(end_t=t)
                    th = threading.Thread(target=run_judge, args=(snap, t), daemon=True)
                    judge["thread"] = th
                    th.start()
                elif scene.state != TAKEN and judge["done_for"] is not None:
                    judge.update(verdict="", path="-", done_for=None, shown=False, pred=None)
                    ev(t, "CANCELLED", "물건이 다시 보임 → 반출 취소 (N2 등)")

                if judge["done_for"] is not None and not judge["shown"] and judge["pred"] is not None:
                    gone = scene.last_person_t is None or (t - scene.last_person_t) >= a.leave_sec
                    waited = t - (scene.taken_detect_t or t)
                    if gone or waited >= 10.0:                 # B 퇴장 확인 (10초 넘게 머물면 그냥 표시)
                        judge["shown"] = True
                        judge["shown_t"], judge["saved"] = t, False
                        b_left = scene.last_person_t if scene.last_person_t is not None else t
                        ev(t, "VERDICT_SHOWN", f"{judge['pred']} | B 퇴장 {b_left:.1f}s → 표시 {t:.1f}s "
                                               f"(지연 {t - b_left:.1f}s)")

                # ---- 큰 알림 정하기 ----
                if not scene.ready:
                    state, alert = "BASELINE", ("gray", "STARTING", "keep the scene empty (no person) ...")
                elif scene.lighting and t - scene.light_since >= cfg.light_sec:
                    state, judge["path"] = "LIGHT CHANGE", "HOLD (lighting)"
                    alert = ("amber", "HOLD", "lighting changed -> UNKNOWN")
                elif judge["shown"]:
                    state, pred = scene.state, judge["pred"]
                    if pred == "UNKNOWN" and a.unknown_as != "unknown":
                        pred = "THEFT" if a.unknown_as == "theft" else "NORMAL"
                    alert = {"THEFT": ("red", "THEFT", "object taken by a different person"),
                             "OWNER": ("green", "OWNER", "owner took the object (normal)"),
                             "NORMAL": ("green", "NORMAL", "")}.get(pred, ("amber", "UNKNOWN", "not sure -> hold"))
                else:
                    state = scene.state
                    sub = "checking..." if judge["done_for"] is not None else ""
                    alert = ("green", "NORMAL", sub)

                img = draw(frame, scene, dict(state=state, path=judge["path"], alert=alert,
                                              fps=fps_ema, yolo_ms=yolo_ms, dropped=cam.dropped, t=t))
                stream.push(img)
                # v9: 보고서용 캡처 — 물건 놓음 / 가져감 / 결과 화면을 자동 저장 (cap_시각_결과.jpg, story_시각_결과.jpg)
                if scene.ready and "empty" not in shots and not scene.boxes:
                    shots["empty"] = img.copy()
                if scene.state != "EMPTY" and "person 1" not in shots:
                    shots["person 1"] = img.copy()                 # 주인이 물건을 놓은 직후
                if scene.state == "OWNER_AWAY" and "object placed" not in shots:
                    shots["object placed"] = img.copy()            # 주인이 떠나고 물건만 남음
                if scene.state == "OWNER_AWAY" and scene.boxes and scene.obj_box is not None:
                    ox, oy = (scene.obj_box[0] + scene.obj_box[2]) / 2, (scene.obj_box[1] + scene.obj_box[3]) / 2
                    d = min(abs((b[0] + b[2]) / 2 - ox) + abs((b[1] + b[3]) / 2 - oy) for b in scene.boxes)
                    if d < shots.get("_p2d", 1e9):              # 주인이 떠난 뒤 물건에 가장 가까이 온 순간 (가져가든 아니든)
                        shots["person 2"], shots["_p2d"] = img.copy(), d
                if scene.state == TAKEN and "person 2" not in shots:
                    shots["person 2"] = img.copy()                 # (가까이 온 장면이 없으면) 가져간 순간
                shots["_last"] = (img.copy(), alert[1])
                if judge.get("shown") and not judge.get("saved") and t - judge.get("shown_t", t) >= 0.5:
                    judge["saved"] = True
                    tag = f"{time.strftime('%H%M%S')}_{alert[1]}"
                    cv2.imwrite(f"cap_{tag}.jpg", img)
                    tiles = []
                    for name in ("empty", "person 1", "object placed", "person 2", "result"):
                        im = img if name == "result" else shots.get(name)
                        tile = cv2.resize(im if im is not None else np.zeros_like(img), (480, 270))
                        cv2.rectangle(tile, (0, 0), (len(name) * 13 + 14, 30), (0, 0, 0), -1)
                        cv2.putText(tile, name, (7, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                        tiles.append(tile)
                    cv2.imwrite(f"story_{tag}.jpg", np.hstack(tiles))
                    ev(t, "CAPTURE", f"cap_{tag}.jpg / story_{tag}.jpg (빈 화면 → 주인 → 물건 → 가져감 → 결과)")
                if a.record:
                    if writer is None:
                        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), cfg.proc_fps, (W, H))
                    writer.write(img)
                time.sleep(max(0.0, period - dt))                 # 목표 10fps, 밀리면 다음 최신 프레임으로

        except KeyboardInterrupt:
            print("\n>>> Ctrl+C: 녹화·로그 저장 후 종료")
        # v9: 끝까지 판정이 없던 시나리오(들었다 놓음·지나감·머묾·아무 일 없음)도 종료할 때 캡처
        if not judge.get("saved") and "object placed" in shots and "_last" in shots:
            img, label = shots["_last"]
            tag = f"{time.strftime('%H%M%S')}_{label}"
            cv2.imwrite(f"cap_{tag}.jpg", img)
            tiles = []
            for name in ("empty", "person 1", "object placed", "person 2", "result"):
                im = img if name == "result" else shots.get(name)
                tile = cv2.resize(im if im is not None else np.zeros_like(img), (480, 270))
                cv2.rectangle(tile, (0, 0), (len(name) * 13 + 14, 30), (0, 0, 0), -1)
                cv2.putText(tile, name, (7, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(tile)
            cv2.imwrite(f"story_{tag}.jpg", np.hstack(tiles))
            print(f">>> 캡처: cap_{tag}.jpg / story_{tag}.jpg (판정 없이 끝난 시나리오)")
        cam.running = False
        if writer is not None:
            writer.release()
        logf.close()
        print(f">>> 종료. 처리 fps 평균 약 {fps_ema:.1f}, 버린 프레임 {cam.dropped}, 카메라 재연결 {cam.reconnects}회")
        print(f">>> 로그: {a.log}" + (f", 녹화: {a.record}" if a.record else ""))


if __name__ == "__main__":
    main()
