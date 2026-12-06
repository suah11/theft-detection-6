"""도난감지 E2E: 영상 → THEFT / OWNER / UNKNOWN + 반출 시각.
모드:  B1 = 경량(옷 색)만,  P = 애매할 때만 VLM (우리 방법),  B3 = 반출 때 항상 VLM
예)
  python main.py --clips clips --labels labels.csv --split dev --mode B1
  python main.py --clips ~/clips --labels labels.csv --mode P \
      --llama-server ~/llama.cpp/build/bin/llama-server --vlm-model <gguf> --mmproj <mmproj.gguf>
"""
import argparse, contextlib, csv, glob, json, os, shutil, sys, time
import numpy as np

from theft.config import Cfg
from theft.pipeline import process_clip, make_strip, _save
from theft.s1_person import PersonDetector
from theft import s3_light


def peak_mem_mb():
    try:
        import resource                      # Linux / Jetson
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        try:
            import psutil                    # Windows
            return psutil.Process().memory_info().peak_wset / 1024 / 1024
        except Exception:
            return float("nan")


def best_crop(crops):
    """가장 큰 crop 1장 (VLM 입력용)."""
    crops = [c for c in crops if c[1] is not None and c[1].size]
    return max(crops, key=lambda c: c[1].shape[0] * c[1].shape[1])[1] if crops else None


def decide(r, mode, vlm, cfg_light, vlm_mode):
    """반환: pred, judged_by, light_label, light_score, vlm_info, s3_seconds"""
    if r.get("input_error"):                       # 입력 이상(녹화 끊김·조명 변화) → 정상이라고 답하지 않고 보류
        return "UNKNOWN", "input_error", None, None, {"input_error": r["input_error"]}, 0.0
    if not r["taken"]:
        return "OWNER", "no_take", None, None, {}, 0.0
    t0 = time.perf_counter()
    light, score, detail = s3_light.judge(r["owner"], r["taker"], **cfg_light)
    s3 = time.perf_counter() - t0
    need_vlm = (mode == "B3") or (mode == "P" and light == "AMBIG")
    if need_vlm and vlm is not None:
        oc, tc = best_crop(r["owner"]), best_crop(r["taker"])
        if oc is not None and tc is not None:
            v, info = vlm.judge(oc, tc, vlm_mode)
            s3 = time.perf_counter() - t0
            info.update(detail)
            if v is not None:
                return v, "vlm", light, score, info, s3
            # VLM 실패·불일치 → 경량 결과로 대체(fallback), 경량도 애매하면 UNKNOWN(fail-safe)
            return (light if light != "AMBIG" else "UNKNOWN"), "fallback", light, score, info, s3
    return (light if light != "AMBIG" else "UNKNOWN"), "light", light, score, detail, s3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--split", default="all")
    ap.add_argument("--mode", default="P", choices=["B1", "P", "B3"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default="models/yolo11n.onnx")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO 입력 크기 (640/960)")
    ap.add_argument("--backend", default="onnx", choices=["onnx", "ort", "ultralytics"])
    # 경량 판정 기준 (애매 구간 폭 ablation)
    ap.add_argument("--lo", type=float, default=12.0)
    ap.add_argument("--hi", type=float, default=25.0)
    ap.add_argument("--no-bottom", action="store_true", help="하의 색 특징 끄기 (ablation)")
    # S0/S2 ablation
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--debounce", type=float, default=None)
    # VLM
    ap.add_argument("--server-url", default=None, help="이미 켜 둔 llama-server 주소")
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--vlm-timeout", type=float, default=3.0, help="상위 판정 timeout(초). 넘기면 경량 결과로 대체")
    ap.add_argument("--vlm-mode", default="both", choices=["attr", "direct", "both"])
    ap.add_argument("--no-think", action="store_true", help="Gemma 계열 thinking 끄기")
    # 고장 주입 (실패 처리 평가용)
    ap.add_argument("--fault", default=None, choices=["flicker", "dim", "dark_after", "bad_json"],
                    help="flicker/dim/dark_after: 조명 변화 흉내, bad_json: VLM이 깨진 JSON을 낸 것처럼")
    ap.add_argument("--fault-t", type=float, default=15.0, help="조명 고장 시작 시각(초)")
    ap.add_argument("--fault-gain", type=float, default=None, help="밝기 배율 (기본: flicker 1.5, dim 0.5, dark_after 0.7)")
    a = ap.parse_args()

    cfg = Cfg()
    cfg.det_imgsz = a.imgsz
    if a.no_gate: cfg.use_gate = False
    if a.debounce is not None: cfg.debounce_sec = a.debounce
    if a.fault in ("flicker", "dim", "dark_after"):
        cfg.fault, cfg.fault_t, cfg.fault_gain = a.fault, a.fault_t, a.fault_gain
    cfg_light = dict(lo=a.lo, hi=a.hi, use_bottom=not a.no_bottom)

    labels = {}
    if os.path.exists(a.labels):
        with open(a.labels, encoding="utf-8-sig") as f:
            labels = {r["clip_id"]: r for r in csv.DictReader(f)}
    paths = []
    for p in sorted(glob.glob(os.path.join(os.path.expanduser(a.clips), "c*_on.mp4"))):
        cid = os.path.basename(p).split("_")[0]
        if a.split == "all" or labels.get(cid, {}).get("split") == a.split:
            paths.append((cid, p))
    if not paths:
        sys.exit("영상이 없습니다. --clips 경로와 --split을 확인하세요.")

    det = PersonDetector(a.model, a.backend, cfg.det_conf, cfg.det_imgsz)
    os.makedirs(a.out, exist_ok=True)

    vlm, server = None, contextlib.nullcontext()
    if a.mode in ("P", "B3"):
        from theft.s3_vlm import VLMJudge, LlamaServer
        if a.llama_server:
            server = LlamaServer(a.llama_server, a.vlm_model, a.mmproj)
            url = server.url
        else:
            url = a.server_url or "http://127.0.0.1:8080"
        vlm = VLMJudge(url, a.vlm_timeout, a.no_think, fault=a.fault)

    rows = []
    with server:
        for cid, path in paths:
            lab = labels.get(cid, {})
            calls0 = det.calls
            r = process_clip(path, det, cfg)
            pred, by, light, score, info, s3 = decide(r, a.mode, vlm, cfg_light, a.vlm_mode)
            e2e = None
            if r["taken"] and r["taken_detect_t"] is not None:
                e2e = round(r["taken_detect_t"] - r["t_take_est"] + s3, 2)   # 반출 → 판정 출력까지

            # 채점 (과제 기준)
            ans, tt = lab.get("answer", ""), lab.get("t_take", "")
            ans = "OWNER" if ans == "NONE" else ans
            if ans == "THEFT":
                ok = pred == "THEFT" and r["t_take_est"] is not None and abs(r["t_take_est"] - float(tt)) <= 1.0
            elif ans == "OWNER":
                ok = pred == "OWNER"
            else:
                ok = None
            credit = None if ok is None else (1.0 if ok else (0.5 if pred == "UNKNOWN" else 0.0))

            # 결과물: crop, 장면 띠
            cdir = os.path.join(a.out, "crops", cid)
            shutil.rmtree(cdir, ignore_errors=True); os.makedirs(cdir, exist_ok=True)
            _save(r["owner"], cdir, "owner"); _save(r["taker"], cdir, "taker")
            make_strip(r["keyframes"], os.path.join(a.out, f"{cid}_strip.jpg"))

            ev = dict(r["events"] and [(e[1], e[0]) for e in r["events"]])
            print(f"[{os.path.basename(path)[:-4]}] {pred:7s} | 판정: {by}"
                  f" | 경량 {light} (색차 {score}) | S3 {s3:.2f}s, 클립 처리 {r['wall_s']:.1f}s")
            print(f"    물건 놓임 {r['placed_t']}s | 주인 떠남 {ev.get('OWNER_AWAY')}s"
                  f" | 물건 사라진 시각 {r['t_take_est']}s | 정답 {ans or '?'} {tt} → {'O' if ok else ('X' if ok is False else '-')}")
            print(f"    사람 track {r['n_tracks']}개 | 주인 ID {r['owner_tid']} → 가져간 사람 ID {r['taker_tid']}"
                  + (f" | ⚠ 입력 이상: {r['input_error']}" if r.get('input_error') else "")
                  + (f" | 조명 변화 {r['light_events']}회" if r['light_events'] else ""))
            if by in ("vlm", "fallback"):
                print("    VLM:", json.dumps({k: v for k, v in info.items() if k != 'reason'}, ensure_ascii=False))

            rows.append(dict(clip_id=cid, type=lab.get("type", ""), answer=ans, t_take_true=tt,
                             pred=pred, t_take_est="-" if r["t_take_est"] is None else r["t_take_est"],
                             correct=ok, credit=credit, judged_by=by, light=light, light_score=score,
                             vlm_info=json.dumps(info, ensure_ascii=False) if by in ("vlm", "fallback", "input_error") else "",
                             input_error=r.get("input_error") or "", light_events=r["light_events"],
                             n_tracks=r["n_tracks"], owner_tid=r["owner_tid"], taker_tid=r["taker_tid"],
                             yolo_calls=det.calls - calls0, frames=r["n_proc_frames"],
                             s3_s=round(s3, 3), e2e_latency_s=e2e, clip_wall_s=r["wall_s"]))

    out_csv = os.path.join(a.out, f"results_{a.mode}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

    # ---------- 요약 ----------
    sc = [r for r in rows if r["credit"] is not None]
    fa = sum(r["answer"] == "OWNER" and r["pred"] == "THEFT" for r in sc)
    miss = sum(r["answer"] == "THEFT" and r["pred"] == "OWNER" for r in sc)
    e2es = [r["e2e_latency_s"] for r in rows if r["e2e_latency_s"] is not None]
    print(f"\n===== {a.mode} 요약 ({len(sc)}개 채점) =====")
    if sc:
        print(f"정확도 {sum(r['correct'] for r in sc)}/{len(sc)} | 점수(UNKNOWN 0.5) {sum(r['credit'] for r in sc):.1f}"
              f" | 오경보(OWNER→THEFT) {fa} | 도난 놓침(THEFT→OWNER) {miss}"
              f" | UNKNOWN {sum(r['pred'] == 'UNKNOWN' for r in sc)}")
    by_type = {}
    for r in sc:
        by_type.setdefault(r["type"], []).append(r["correct"])
    print("유형별:", "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(by_type.items())))
    if e2es:
        print(f"E2E latency(반출→판정) 평균 {np.mean(e2es):.2f}s, P95 {np.percentile(e2es, 95):.2f}s")
    if vlm is not None:
        print(f"VLM 호출 {vlm.calls}회, 평균 {vlm.total_ms / max(vlm.calls, 1) / 1000:.2f}s, "
              f"실패(timeout·연결) {vlm.failures}회, JSON 재시도 {vlm.retries}회")
    paths_by = {}
    for r in rows:
        paths_by[r["judged_by"]] = paths_by.get(r["judged_by"], 0) + 1
    print("판정 경로:", "  ".join(f"{k} {v}" for k, v in sorted(paths_by.items())),
          "(no_take=안 가져감, light=경량 바로 결론, vlm=상위 판정, fallback=상위 판정 실패→경량/UNKNOWN, input_error=입력 이상→UNKNOWN)")
    print(f"YOLO 호출 {det.calls}회, 평균 {det.total_ms / max(det.calls, 1):.0f}ms"
          f" | 파이썬 peak 메모리 {peak_mem_mb():.0f}MB (VLM 서버 메모리는 tegrastats로 따로 측정)")
    print(f">>> 결과: {out_csv}")


if __name__ == "__main__":
    main()
