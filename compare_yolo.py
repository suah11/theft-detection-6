"""S1 YOLO 후보 비교: 사람 놓침 비율 + 1회 검출 시간.
- 각 클립에서 0.5초마다, 빈 화면과 달라진 프레임(사람이 있을 가능성)만 뽑는다.
- 후보 중 하나라도 사람을 찾은 프레임 = '사람 있음'으로 보고, 후보별로 몇 % 놓쳤는지 센다.
사용:
  python3 compare_yolo.py --clips ~/clips --labels labels_v2.csv --split dev --backend ort \
      --cand yolo11n.onnx:640 yolo11n.onnx:960 yolo26n.onnx:640
"""
import argparse, csv, glob, os, time
import cv2
import numpy as np
from theft.s1_person import PersonDetector


def sample_frames(path, every=0.5, bg_sec=2.0, thr=25, min_ratio=0.01):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    bgs, frames, idx = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = idx / fps
        if idx % int(round(fps * every)) == 0:
            _, f = cap.retrieve()
            g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            if t < bg_sec:
                bgs.append(g)
            else:
                bg = np.median(np.stack(bgs), 0).astype(np.uint8)
                if (cv2.absdiff(g, bg) > thr).mean() >= min_ratio:
                    frames.append((t, f))
        idx += 1
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--labels", default="labels_v2.csv")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--backend", default="ort")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--cand", nargs="+", default=["yolo11n.onnx:640", "yolo11n.onnx:960", "yolo26n.onnx:640"])
    ap.add_argument("--out", default="yolo_compare.csv")
    a = ap.parse_args()

    labels = {r["clip_id"]: r for r in csv.DictReader(open(a.labels, encoding="utf-8-sig"))}
    clips = [p for p in sorted(glob.glob(os.path.join(os.path.expanduser(a.clips), "c*_on.mp4")))
             if labels.get(os.path.basename(p)[:4], {}).get("split") == a.split]
    cands = []
    for c in a.cand:
        m, sz = c.split(":")
        cands.append((c, PersonDetector(os.path.join(a.models_dir, m), a.backend, 0.35, int(sz))))

    hits = {c: 0 for c, _ in cands}
    ms = {c: [] for c, _ in cands}
    union = 0
    for p in clips:
        frames = sample_frames(p)
        for t, f in frames:
            found = {}
            for c, det in cands:
                t0 = time.perf_counter()
                found[c] = len(det(f)) > 0
                ms[c].append((time.perf_counter() - t0) * 1000)
            if any(found.values()):
                union += 1
                for c in found:
                    hits[c] += found[c]
        print(f"{os.path.basename(p)}: 검사 프레임 {len(frames)}개")

    rows = []
    print(f"\n사람 있음(후보 중 하나라도 검출) 프레임: {union}개")
    for c, _ in cands:
        miss = 100 * (1 - hits[c] / max(union, 1))
        row = dict(candidate=c, person_frames=union, detected=hits[c], miss_pct=round(miss, 1),
                   ms_mean=round(float(np.mean(ms[c][1:])), 1), ms_p95=round(float(np.percentile(ms[c][1:], 95)), 1))
        rows.append(row)
        print(f"{c:18s} 놓침 {row['miss_pct']:5.1f}%  | 1회 {row['ms_mean']:6.1f}ms (P95 {row['ms_p95']}ms)")
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f">>> {a.out}")


if __name__ == "__main__":
    main()
