"""S1: 사람 검출. 기본은 OpenCV DNN + YOLO11n ONNX (설치 없이 동작).
Jetson에서 ultralytics/TensorRT를 쓰려면 backend='ultralytics'."""
import time
import cv2
import numpy as np


class PersonDetector:
    def __init__(self, model="models/yolo11n.onnx", backend="onnx", conf=0.35, imgsz=640):
        self.backend, self.conf, self.imgsz = backend, conf, imgsz
        self.calls, self.total_ms = 0, 0.0
        if backend == "onnx":
            self.net = cv2.dnn.readNetFromONNX(model)          # OpenCV >= 4.9 필요
        elif backend == "ort":
            import onnxruntime as ort                         # OpenCV가 낮을 때 (Jetson 4.8)
            self.sess = ort.InferenceSession(model, providers=ort.get_available_providers())
            self.inp = self.sess.get_inputs()[0].name
        else:
            from ultralytics import YOLO
            self.model = YOLO(model)

    def __call__(self, frame):
        """frame: BGR 원본. 반환: [(x1,y1,x2,y2,score), ...] 원본 좌표."""
        t0 = time.perf_counter()
        boxes = self._ultra(frame) if self.backend == "ultralytics" else self._onnx(frame)
        self.calls += 1
        self.total_ms += (time.perf_counter() - t0) * 1000
        return boxes

    def _ultra(self, frame):
        r = self.model.predict(frame, classes=[0], conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        return [(*b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes]

    def _onnx(self, frame):
        h, w = frame.shape[:2]
        s = self.imgsz / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True)
        if self.backend == "ort":
            raw = self.sess.run(None, {self.inp: blob})[0][0]
        else:
            self.net.setInput(blob)
            raw = self.net.forward()[0]
        if raw.shape[-1] == 6:                   # YOLO26: NMS 없는 end2end 출력 (300, 6) = x1,y1,x2,y2,score,cls
            res = []
            for x1, y1, x2, y2, sc, cl in raw:
                if int(cl) == 0 and sc >= self.conf:
                    res.append((max(0, (x1 - left) / s), max(0, (y1 - top) / s),
                                min(w, (x2 - left) / s), min(h, (y2 - top) / s), float(sc)))
            return res
        out = raw.T                              # YOLO11: (8400, 84)
        score = out[:, 4]                         # class 0 = person
        keep = score >= self.conf
        if not keep.any():
            return []
        cx, cy, bw, bh = out[keep, 0], out[keep, 1], out[keep, 2], out[keep, 3]
        sc = score[keep]
        x1 = (cx - bw / 2 - left) / s
        y1 = (cy - bh / 2 - top) / s
        rects = [[float(a), float(b), float(c / s), float(d / s)] for a, b, c, d in zip(x1, y1, bw, bh)]
        idx = cv2.dnn.NMSBoxes(rects, sc.tolist(), self.conf, 0.5)
        res = []
        for i in np.array(idx).flatten():
            x, y, ww, hh = rects[i]
            res.append((max(0, x), max(0, y), min(w, x + ww), min(h, y + hh), float(sc[i])))
        return res


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class IoUTracker:
    """S1 사람 추적: 이전 프레임 박스와 IoU로 이어 붙여 track ID를 부여 (가벼운 SORT 방식, 칼만 필터 없음).
    max_age초 동안 안 보이면 그 track은 종료, 다시 나타나면 새 ID."""
    def __init__(self, iou_thr=0.3, max_age=1.0):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks = {}          # tid -> (box, last_t)
        self.next_id = 1

    def update(self, boxes, t):
        self.tracks = {k: v for k, v in self.tracks.items() if t - v[1] <= self.max_age}
        out, used = [], set()
        pairs = sorted(((_iou(b, tb), i, tid) for i, b in enumerate(boxes)
                        for tid, (tb, _) in self.tracks.items()), reverse=True)
        assign = {}
        for iou, i, tid in pairs:
            if iou < self.iou_thr or i in assign or tid in used:
                continue
            assign[i] = tid
            used.add(tid)
        for i, b in enumerate(boxes):
            tid = assign.get(i)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
            self.tracks[tid] = (b, t)
            out.append((*b[:5], tid))
        return out
