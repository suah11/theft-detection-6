"""클립 폴더 + labels.csv → 클립별 S0~S2 결과(results_s2.csv)와 t_take 정확도 요약.
사용: python run_clips.py --clips clips --labels labels.csv --split dev"""
import argparse, csv, glob, json, os, shutil, time
from theft.config import Cfg
from theft.pipeline import process_clip
from theft.s1_person import PersonDetector


def load_labels(p):
    with open(p, encoding="utf-8-sig") as f:
        return {r["clip_id"]: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--split", default="all", help="dev / test / all")
    ap.add_argument("--model", default="models/yolo11n.onnx")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO 입력 크기 (640/960)")
    ap.add_argument("--backend", default="onnx", choices=["onnx", "ort", "ultralytics"])
    ap.add_argument("--out", default="out")
    ap.add_argument("--no-gate", action="store_true", help="S0 게이트 끄기 (ablation)")
    ap.add_argument("--debounce", type=float, default=None)
    a = ap.parse_args()

    cfg = Cfg()
    cfg.det_imgsz = a.imgsz
    if a.no_gate: cfg.use_gate = False
    if a.debounce is not None: cfg.debounce_sec = a.debounce
    labels = load_labels(a.labels) if os.path.exists(a.labels) else {}
    det = PersonDetector(a.model, a.backend, cfg.det_conf, cfg.det_imgsz)
    os.makedirs(a.out, exist_ok=True)

    rows, hit, tot = [], 0, 0
    for path in sorted(glob.glob(os.path.join(a.clips, "c*_on.mp4"))):
        cid = os.path.basename(path).split("_")[0]
        lab = labels.get(cid, {})
        if a.split != "all" and lab.get("split") != a.split:
            continue
        calls0, ms0 = det.calls, det.total_ms
        cdir = os.path.join(a.out, "crops", cid)
        shutil.rmtree(cdir, ignore_errors=True)
        r = process_clip(path, det, cfg, crop_dir=cdir)
        true = lab.get("t_take", "")
        est = r["t_take_est"]
        if true in ("", None):
            ok = None
        elif true == "-":
            ok = not r["taken"]
        else:
            ok = r["taken"] and abs(est - float(true)) <= 1.0
        if ok is not None:
            tot += 1; hit += ok
        yolo_calls = det.calls - calls0
        row = dict(clip_id=cid, type=lab.get("type", ""), t_take_true=true,
                   t_take_est="-" if est is None else est, take_ok=ok,
                   placed_t=r["placed_t"], final_state=r["final_state"],
                   frames=r["n_proc_frames"], yolo_calls=yolo_calls,
                   yolo_ms_per_call=round((det.total_ms - ms0) / max(yolo_calls, 1), 1),
                   s0_ms_per_frame=r["s0_ms_per_frame"], wall_s=r["wall_s"],
                   events=json.dumps(r["events"], ensure_ascii=False))
        rows.append(row)
        print(f"{cid} {row['type']:3s} true={true:>6s} est={row['t_take_est']!s:>6s} ok={ok} "
              f"yolo={yolo_calls}/{r['n_proc_frames']} events={r['events']}")

    out_csv = os.path.join(a.out, "results_s2.csv")
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"\n반출 판정 정확도(±1s, 없음은 '-' 일치): {hit}/{tot}  → {out_csv}")


if __name__ == "__main__":
    main()
