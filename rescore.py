"""결과 csv를 (새) 라벨로 다시 채점. 파이프라인은 다시 돌리지 않음.
사용: python3 rescore.py labels_v2.csv final_B1/results_B1.csv final_P/results_P.csv final_B3/results_B3.csv"""
import csv, sys

lab = {r["clip_id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))}
for path in sys.argv[2:]:
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    sc, by = [], {}
    for r in rows:
        L = lab.get(r["clip_id"])
        if not L or L["split"] != "test":
            continue
        ans = "OWNER" if L["answer"] == "NONE" else L["answer"]
        pred, est = r["pred"], r["t_take_est"]
        if ans == "THEFT":
            ok = pred == "THEFT" and est not in ("-", "") and abs(float(est) - float(L["t_take"])) <= 1.0
        else:
            ok = pred == "OWNER"
        credit = 1.0 if ok else (0.5 if pred == "UNKNOWN" else 0.0)
        sc.append((r["clip_id"], L["type"], ans, pred, ok, credit))
        by.setdefault(L["type"], []).append(ok)
    fa = sum(a == "OWNER" and p == "THEFT" for _, _, a, p, _, _ in sc)
    miss = sum(a == "THEFT" and p == "OWNER" for _, _, a, p, _, _ in sc)
    unk = sum(p == "UNKNOWN" for _, _, _, p, _, _ in sc)
    print(f"== {path}  ({len(sc)}개)")
    print(f"정확도 {sum(s[4] for s in sc)}/{len(sc)} | 점수 {sum(s[5] for s in sc):.1f} | 오경보 {fa} | 도난 놓침 {miss} | UNKNOWN {unk}")
    print("유형별:", "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(by.items())))
    print("틀린 클립:", ", ".join(f"{c}({t} {p})" for c, t, a, p, ok, _ in sc if not ok) or "없음")
