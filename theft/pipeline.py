"""S0(변화 감지) → S1(사람 검출, 변화 있을 때만) → S2(물건 상태 FSM).
물건의 종류·위치는 하드코딩하지 않는다: '빈 화면에 새로 생겨 머무는 것'을 물건으로 본다.
출력: 놓인 시각, 가져간 시각(t_take 추정), 주인/가져간 사람 crop (S3 입력)."""
import os
import time
from collections import deque

import cv2
import numpy as np

from .config import Cfg
from .s1_person import IoUTracker

EMPTY, PLACED, OWNER_AWAY, TAKEN = "EMPTY", "PLACED", "OWNER_AWAY", "TAKEN"


def _gap(box, obj):
    """사람 박스와 물건 박스 사이 거리 (겹치면 0)."""
    dx = max(obj[0] - box[2], box[0] - obj[2], 0)
    dy = max(obj[1] - box[3], box[1] - obj[3], 0)
    return (dx * dx + dy * dy) ** 0.5


class Scene:
    """한 장면(영상 1개 또는 카메라 세션)의 S0→S1→S2 상태. 프레임마다 step(frame, t)를 부른다.
    녹화 영상(process_clip)과 실시간 데모(live_demo.py)가 같은 로직을 쓴다."""

    def __init__(self, det, cfg, W, H):
        self.det, self.cfg = det, cfg
        self.sw, self.sh = cfg.small_w, int(round(cfg.small_w * H / W))
        self.sx, self.sy = self.sw / W, self.sh / H
        self.kernel = np.ones((3, 3), np.uint8)
        self.bg_frames, self.bg = [], None
        self.bg_color_frames, self.bg_color = [], None
        self.keyframes = {}
        self.taken_detect_t = None
        self.cnt = np.zeros((self.sh, self.sw), np.int32)       # 픽셀별 '바뀐 채로 머문' 프레임 수
        self.ring = deque(maxlen=int(cfg.proc_fps * 6))          # 최근 6초: (t, frame, boxes)
        self.state, self.events = EMPTY, []
        self.obj_mask = self.obj_box = self.obj_dil = None
        self.t_place = self.last_present = self.absent_since = self.taken_t = self.reappear_since = None
        self.last_person_t = None
        self.owner, self.taker, self.owner_tids, self.taker_tids = [], [], [], []
        self.tracker = IoUTracker(cfg.track_iou, cfg.track_max_age)
        self.light_since, self.light_events = None, 0
        self.s0_ms, self.n_proc, self.n_gate_open = 0.0, 0, 0
        self.boxes, self.gate, self.light = [], False, 0.0      # 화면 표시용 (실시간 데모)
        self.start_t = None
        self.prev_free, self.gain = None, 1.0

    @property
    def ready(self):
        return self.bg is not None

    @property
    def lighting(self):
        return self.light_since is not None

    def step(self, frame, t):
        cfg, sw, sh, sx, sy = self.cfg, self.sw, self.sh, self.sx, self.sy
        if self.start_t is None:
            self.start_t = t
        self.n_proc += 1

        # ---------- S0: 변화 감지 ----------
        a = time.perf_counter()
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.bg is None:
            if cfg.bg_require_empty:                   # 실시간: 사람이 있거나 화면이 움직이면 처음부터 다시
                prev = self.bg_frames[-1] if self.bg_frames else None
                if prev is not None and cfg.live_adapt:   # v9: 밝기만 출렁이는 건 '움직임'으로 보지 않음
                    k = float(np.median(prev)) / max(1.0, float(np.median(g)))
                    gg = np.clip(g.astype(np.float32) * k, 0, 255).astype(np.uint8)
                else:
                    gg = g
                moving = prev is not None and float(cv2.absdiff(gg, prev).mean()) > 3.0
                if self.det(frame) or moving:
                    self.bg_frames, self.bg_color_frames, self.start_t = [], [], t
                    self.s0_ms += (time.perf_counter() - a) * 1000
                    return
            self.bg_frames.append(g)
            if len(self.bg_color_frames) < 8:
                self.bg_color_frames.append(frame)
            if t - self.start_t + 1e-6 >= cfg.bg_sec:
                self.bg = np.median(np.stack(self.bg_frames), axis=0).astype(np.uint8)
                self.bg_color = np.median(np.stack(self.bg_color_frames), axis=0).astype(np.uint8)
                self.keyframes["empty"] = (0.0, frame)
            self.s0_ms += (time.perf_counter() - a) * 1000
            return
        if cfg.live_adapt:                             # v9 실시간 전용: 화면 전체 밝기 변화(해·구름·노출)를 상쇄
            ref = self.prev_free if self.prev_free is not None and self.prev_free.any() else slice(None)
            m_g, m_b = float(np.median(g[ref])), float(np.median(self.bg[ref]))
            if m_g > 1:
                self.gain = min(1.6, max(0.6, m_b / m_g))
                g = np.clip(g.astype(np.float32) * self.gain, 0, 255).astype(np.uint8)
        mask = cv2.morphologyEx((cv2.absdiff(g, self.bg) > cfg.diff_thr).astype(np.uint8), cv2.MORPH_OPEN, self.kernel)
        # 이미 등록된 물건 자리는 '변화'에서 제외 (물건이 놓여 있는 동안 게이트가 계속 열리지 않게)
        gate_mask = mask if self.obj_dil is None else (mask & (self.obj_dil == 0))
        changed = float(gate_mask.mean())
        self.s0_ms += (time.perf_counter() - a) * 1000

        # ---------- S1: 사람 검출 + 추적 (게이트) ----------
        self.gate = changed >= cfg.gate_min or not cfg.use_gate
        boxes = self.tracker.update(self.det(frame), t) if self.gate else []
        self.boxes = boxes
        self.n_gate_open += self.gate
        pmask = np.zeros((sh, sw), np.uint8)
        for x1, y1, x2, y2, *_ in boxes:
            mx, my = 0.08 * (x2 - x1), 0.05 * (y2 - y1)
            cv2.rectangle(pmask, (int((x1 - mx) * sx), int((y1 - my) * sy)),
                          (int((x2 + mx) * sx), int((y2 + my) * sy)), 1, -1)
        if boxes:
            self.last_person_t = t
        if cfg.live_adapt and abs(self.gain - 1.0) > 0.03:   # v9: 사람 사진도 같은 밝기 기준으로 (조명 바뀌어도 옷 색 비교 유지)
            frame = cv2.convertScaleAbs(frame, alpha=self.gain)
        self.ring.append((t, frame, boxes))

        # ---------- 조명 변화 감시 (fail-safe) ----------
        free = (pmask == 0) if self.obj_dil is None else ((pmask == 0) & (self.obj_dil == 0))
        self.prev_free = free
        self.light = float(mask[free].mean()) if free.any() else 0.0
        if self.light >= cfg.light_thr:
            if self.light_since is None:
                self.light_since = t
                self.light_events += 1
                self.events.append((round(t, 2), "LIGHT_CHANGE"))
            # v9 실시간 전용: 바뀐 조명이 이어지고 사람이 없으면 기준 화면을 새로 잡음 (물건 자리는 예전 기준 유지)
            quiet = self.last_person_t is None or t - self.last_person_t >= cfg.rebase_sec
            if cfg.live_adapt and quiet and t - self.light_since >= cfg.rebase_sec and self.state != TAKEN:
                if self.obj_dil is None:
                    self.bg = g.copy()
                else:                                  # 물건 자리: 예전 기준을 주변 밝기 변화만큼 맞춰서 유지
                    band = (cv2.dilate(self.obj_dil, np.ones((25, 25), np.uint8)) > 0) & (self.obj_dil == 0) & (pmask == 0)
                    k = float(np.median(g[band])) / max(1.0, float(np.median(self.bg[band]))) if band.any() else 1.0
                    old_obj = np.clip(self.bg.astype(np.float32) * k, 0, 255).astype(np.uint8)
                    self.bg = np.where(self.obj_dil > 0, old_obj, g).astype(np.uint8)
                self.cnt[:] = 0
                self.light_since = None
                self.events.append((round(t, 2), "REBASE"))
            return                                     # 화면 전체가 바뀌는 동안은 물건 상태를 판단하지 않음(보류)
        elif self.light_since is not None:
            self.events.append((round(t, 2), "LIGHT_OK"))
            self.light_since = None

        # ---------- S2: FSM ----------
        self.cnt = np.where(pmask > 0, self.cnt, np.where(mask > 0, self.cnt + 1, 0))

        if self.state == EMPTY:
            need = int(cfg.place_sec * cfg.proc_fps)
            cand = ((self.cnt >= need) & (pmask == 0)).astype(np.uint8)
            if cand.any():
                n, lab, stats, _ = cv2.connectedComponentsWithStats(cand)
                best = None
                for i in range(1, n):
                    area = stats[i, cv2.CC_STAT_AREA] / (sw * sh)
                    if cfg.min_area <= area <= cfg.max_area and (best is None or stats[i, 4] > stats[best, 4]):
                        best = i
                if best is not None:
                    self.obj_mask = (lab == best)
                    self.obj_dil = cv2.dilate(self.obj_mask.astype(np.uint8), np.ones((9, 9), np.uint8))
                    x, y, w_, h_ = stats[best, :4]
                    self.obj_box = (x / sx, y / sy, (x + w_) / sx, (y + h_) / sy)
                    self.t_place = t - cfg.place_sec
                    self.last_present = t
                    self.state = PLACED
                    self.events.append((round(self.t_place, 2), "PLACED"))
                    # 물건을 손에 든 순간은 피함: 주인은 '놓은 직후'
                    self.owner, self.owner_tids = _pick_crops(self.ring, self.obj_box, self.t_place + 0.3, t, cfg.n_crops, self.bg_color)
                    if not self.owner:
                        self.owner, self.owner_tids = _pick_crops(self.ring, self.obj_box, self.t_place - 1.0, t, cfg.n_crops, self.bg_color)
                    self.keyframes["person 1"] = (self.owner[0][0], self.owner[0][2]) if self.owner else (self.t_place, frame)
                    self.keyframes["object placed"] = (t, frame)

        elif self.state in (PLACED, OWNER_AWAY, TAKEN):
            vis = self.obj_mask & (pmask == 0)
            occluded = vis.sum() < 0.3 * self.obj_mask.sum()
            present = None if occluded else float(mask[vis].mean())

            if self.state == PLACED and self.last_person_t is not None and t - self.last_person_t >= 1.0:
                self.state = OWNER_AWAY
                self.events.append((round(t, 2), "OWNER_AWAY"))
                # 사람이 모두 빠진 뒤 물건 영역을 다시 잡는다 (놓는 순간엔 일부가 사람에 가려져 있었음)
                n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
                hit = [i for i in range(1, n) if (self.obj_dil[lab == i] > 0).any()]
                new_mask = np.isin(lab, hit) if hit else None
                if new_mask is not None and new_mask.sum() <= cfg.max_area * sw * sh:
                    self.obj_mask = new_mask
                    ys, xs = np.nonzero(self.obj_mask)
                    self.obj_box = (xs.min() / sx, ys.min() / sy, (xs.max() + 1) / sx, (ys.max() + 1) / sy)
                    self.obj_dil = cv2.dilate(self.obj_mask.astype(np.uint8), np.ones((9, 9), np.uint8))

            if self.state in (PLACED, OWNER_AWAY):
                if present is not None and present >= cfg.present_hi:
                    self.last_present, self.absent_since = t, None
                elif present is not None and present <= cfg.present_lo:
                    self.absent_since = self.absent_since or t
                    if t - self.absent_since >= cfg.debounce_sec:
                        # 사람에 가려진 동안 사라졌으면, 가림이 끝난 시점 직전에 들었다고 본다
                        self.state = TAKEN
                        self.taken_t = max(self.last_present, self.absent_since - cfg.reveal_lag)
                        self.events.append((round(self.taken_t, 2), "TAKEN"))
                        # 가져간 사람은 '들기 직전' (손에 든 물건이 특징 비교를 흐리지 않게)
                        self.taker, self.taker_tids = _pick_crops(self.ring, self.obj_box, self.taken_t - 1.5, self.taken_t - 0.1, cfg.n_crops, self.bg_color)
                        if not self.taker:
                            self.taker, self.taker_tids = _pick_crops(self.ring, self.obj_box, self.taken_t - 1.0, self.taken_t + 0.5, cfg.n_crops, self.bg_color)
                        self.taken_detect_t = t
                        self.keyframes["person 2"] = (self.taker[0][0], self.taker[0][2]) if self.taker else (self.taken_t, frame)
                        self.keyframes["after"] = (t, frame)
                        self.reappear_since = None
            elif self.state == TAKEN:  # 제자리에 다시 놓였는지 확인 (N2 같은 경우)
                if present is not None and present >= cfg.present_hi:
                    self.reappear_since = self.reappear_since or t
                    if t - self.reappear_since >= cfg.revert_sec:
                        self.state = OWNER_AWAY
                        self.events.append((round(t, 2), "RETURNED"))
                        self.taken_detect_t = None
                        self.taken_t, self.absent_since, self.last_present = None, None, t
                else:
                    self.reappear_since = None

    def result(self, wall=0.0, n_read=None, fps=30.0, total_frames=0, end_t=None):
        cfg = self.cfg
        taken = self.state == TAKEN
        input_error = None
        if n_read is not None:                         # 녹화 영상: 길이·읽기 실패 검사
            dur = n_read / fps
            if self.bg is None or dur < cfg.min_clip_sec:
                input_error = f"short_clip({dur:.1f}s)"
            elif total_frames and n_read < 0.95 * total_frames:
                input_error = f"read_fail({n_read}/{total_frames})"
        if input_error is None and self.light_since is not None and end_t is not None \
                and end_t - self.light_since >= cfg.light_sec:
            input_error = f"lighting(since {self.light_since:.1f}s)"
        return {
            "placed_t": None if self.t_place is None else round(self.t_place, 2),
            "taken": taken,
            "t_take_est": round(self.taken_t, 2) if taken else None,
            "final_state": self.state,
            "events": self.events,
            "n_proc_frames": self.n_proc,
            "n_gate_open": self.n_gate_open,
            "s0_ms_per_frame": round(self.s0_ms / max(self.n_proc, 1), 2),
            "wall_s": round(wall, 2),
            "taken_detect_t": round(self.taken_detect_t, 2) if taken and self.taken_detect_t else None,
            "owner": self.owner,
            "taker": self.taker if taken else [],
            "keyframes": self.keyframes,
            "input_error": input_error,
            "light_events": self.light_events,
            "n_tracks": self.tracker.next_id - 1,
            "owner_tid": self.owner_tids[0] if self.owner_tids else None,
            "taker_tid": self.taker_tids[0] if (taken and self.taker_tids) else None,
        }


def process_clip(path, det, cfg=Cfg(), crop_dir=None, log=None):
    """녹화 영상 1개 처리 (오프라인 평가용)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / cfg.proc_fps)))
    scene = Scene(det, cfg, W or 1280, H or 720)
    idx, n_read, t = -1, 0, 0.0
    t_start = time.perf_counter()
    while True:
        if not cap.grab():
            break
        idx += 1
        n_read += 1
        if idx % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = idx / fps
        scene.step(_inject(frame, t, cfg), t)          # 고장 주입 (평가용, 원본 파일은 그대로)
    cap.release()
    res = scene.result(time.perf_counter() - t_start, n_read, fps, total_frames, end_t=(n_read - 1) / fps)
    if crop_dir is not None:
        os.makedirs(crop_dir, exist_ok=True)
        if res["placed_t"] is not None:
            res["owner_crops"] = _save(res["owner"], crop_dir, "owner")
        if res["taken"]:
            res["taker_crops"] = _save(res["taker"], crop_dir, "taker")
    return res


def _pick_crops(ring, obj_box, t0, t1, k, bg_color=None):
    """구간 [t0,t1]에서 물건에 가장 가까운 사람 crop k장 → ([(t, crop, 원본프레임, 전경마스크)], [track ID])"""
    cands = []
    for t, frame, boxes in ring:
        if t0 <= t <= t1:
            for b in boxes:
                cands.append((_gap(b, obj_box), t, frame, b))
    cands.sort(key=lambda c: c[0])
    out, tids = [], []
    for _, t, frame, b in cands[:k]:
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        crop = frame[y1:y2, x1:x2].copy()
        fg = None
        if bg_color is not None and crop.size:
            d = cv2.absdiff(crop, bg_color[y1:y2, x1:x2]).max(axis=2)
            fg = cv2.morphologyEx((d > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        out.append((t, crop, frame, fg))
        tids.append(b[5] if len(b) > 5 else None)
    return out, tids


def _inject(frame, t, cfg):
    """평가용 고장 주입: 화면 밝기를 일부러 바꿔 조명 변화를 흉내 낸다."""
    f, t0 = cfg.fault, cfg.fault_t
    if f == "flicker" and t0 <= t < t0 + 0.5:
        g = cfg.fault_gain or 1.5
    elif f == "dim" and t0 <= t < t0 + 3.0:
        g = cfg.fault_gain or 0.5
    elif f == "dark_after" and t >= t0:
        g = cfg.fault_gain or 0.7
    else:
        return frame
    return np.clip(frame.astype(np.float32) * g, 0, 255).astype(np.uint8)


def _save(crops, d, name):
    paths = []
    for i, (t, img, _, fg) in enumerate(crops):
        if img.size:
            p = os.path.join(d, f"{name}_{i}_{t:.1f}s.jpg")
            cv2.imwrite(p, img)
            paths.append(p)
    return paths


def make_strip(keyframes, path, width=320):
    """예시처럼 empty → person 1 → object placed → person 2 → after 띠 이미지."""
    order = ["empty", "person 1", "object placed", "person 2", "after"]
    tiles = []
    for name in order:
        if name not in keyframes:
            continue
        t, fr = keyframes[name]
        h = int(fr.shape[0] * width / fr.shape[1])
        tile = cv2.resize(fr, (width, h))
        bar = np.zeros((22, width, 3), np.uint8)
        cv2.putText(bar, f"{name}  {t:.2f}s", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, tile]))
    if tiles:
        cv2.imwrite(path, np.hstack(tiles))
