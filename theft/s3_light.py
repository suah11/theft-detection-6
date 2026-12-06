"""S3 경량 판정: 상의·하의 색을 여러 프레임 평균으로 비교 (얼굴 사용 안 함).
반환: ("THEFT"|"OWNER"|"AMBIG", 점수, 상세)"""
import cv2
import numpy as np

# 사람 박스 안에서 상의/하의로 볼 세로 구간 (박스 높이 비율)
TOP_ROWS = (0.08, 0.45)
BOT_ROWS = (0.60, 0.92)
COLS = (0.2, 0.8)


def _region_lab(crop, fg, rows):
    h, w = crop.shape[:2]
    y0, y1 = int(h * rows[0]), int(h * rows[1])
    x0, x1 = int(w * COLS[0]), int(w * COLS[1])
    lab = cv2.cvtColor(crop[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if fg is not None:
        m = fg[y0:y1, x0:x1].reshape(-1) > 0
        if m.sum() > 50:               # 배경 빼고 사람 픽셀만
            lab = lab[m]
    if len(lab) == 0:
        return None
    # OpenCV Lab(0~255) → 실제 Lab 단위
    L = lab[:, 0] * 100 / 255
    a = lab[:, 1] - 128
    b = lab[:, 2] - 128
    return np.array([np.median(L), np.median(a), np.median(b)])


def _skin_ratio(crop, fg):
    """상체(팔 포함)에서 피부색 비율 → 반팔/긴팔 구분."""
    h = crop.shape[0]
    reg, f = crop[int(h * .1):int(h * .6)], fg[int(h * .1):int(h * .6)] > 0
    ycc = cv2.cvtColor(reg, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    skin = (cr > 135) & (cr < 175) & (cb > 85) & (cb < 135) & f
    return skin.sum() / max(f.sum(), 1)


def _torso_skin(crop, fg):
    """몸통 가운데(옷만 있어야 하는 곳)가 피부색으로 잡히는 비율 → 높으면 옷 색이 피부와 비슷해 소매 단서를 못 믿음."""
    h, w = crop.shape[:2]
    reg = crop[int(h * .15):int(h * .40), int(w * .35):int(w * .65)]
    f = fg[int(h * .15):int(h * .40), int(w * .35):int(w * .65)] > 0
    if reg.size == 0:
        return 0.0
    ycc = cv2.cvtColor(reg, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    skin = (cr > 135) & (cr < 175) & (cb > 85) & (cb < 135) & f
    return skin.sum() / max(f.sum(), 1)


def _texture(crop, fg):
    """상의 영역 에지 밀도 → 무늬·로고 단서."""
    h, w = crop.shape[:2]
    sl = (slice(int(h * TOP_ROWS[0]), int(h * TOP_ROWS[1])), slice(int(w * COLS[0]), int(w * COLS[1])))
    e = cv2.Canny(cv2.cvtColor(crop[sl], cv2.COLOR_BGR2GRAY), 50, 150) > 0
    f = fg[sl] > 0
    return (e & f).sum() / max(f.sum(), 1)


def features(crops):
    """crops: [(t, crop, frame, fg), ...] → 여러 프레임 중앙값 특징."""
    tops, bots, skins, texs, torsos = [], [], [], [], []
    for _, crop, _, fg in crops:
        if crop is None or crop.size == 0 or crop.shape[0] < 40:
            continue
        if fg is None:
            fg = np.ones(crop.shape[:2], np.uint8)
        t = _region_lab(crop, fg, TOP_ROWS)
        b = _region_lab(crop, fg, BOT_ROWS)
        if t is not None:
            tops.append(t)
        if b is not None:
            bots.append(b)
        skins.append(_skin_ratio(crop, fg))
        texs.append(_texture(crop, fg))
        torsos.append(_torso_skin(crop, fg))
    med = lambda v: np.median(v, axis=0) if v else None
    return {"top": med(tops), "bot": med(bots), "skin": med(skins), "tex": med(texs), "torso": med(torsos)}


def judge(owner_crops, taker_crops, lo=12.0, hi=25.0, w_top=0.7, use_bottom=True,
          skin_lo=0.02, skin_hi=0.06, tex_lo=0.015, skin_guard=None):
    """확실히 다르면 THEFT(빠른 판정), 모든 특징이 거의 같으면 OWNER, 그 외는 AMBIG(→ 상위 판정).
    - 색: 상의·하의 Lab 거리(ΔE)
    - 소매: 피부 노출 비율 차이 (반팔 vs 긴팔)
    - 무늬: 상의 에지 밀도 차이 (줄무늬·로고) → 다르면 '애매'로만 사용"""
    o, k = features(owner_crops), features(taker_crops)
    if o["top"] is None or k["top"] is None:
        return "AMBIG", None, {"reason": "crop 없음"}
    d_top = float(np.linalg.norm(o["top"] - k["top"]))
    d_bot = None
    if use_bottom and o["bot"] is not None and k["bot"] is not None:
        d_bot = float(np.linalg.norm(o["bot"] - k["bot"]))
    score = d_top if d_bot is None else w_top * d_top + (1 - w_top) * d_bot
    if d_bot is not None and d_bot >= hi * 1.2:      # 하의만 크게 다른 경우 (c022)
        score = max(score, d_bot)
    d_skin = abs(o["skin"] - k["skin"])
    d_tex = abs(o["tex"] - k["tex"])
    detail = {"d_top": round(d_top, 1), "d_bot": None if d_bot is None else round(d_bot, 1),
              "d_skin": round(float(d_skin), 3), "d_tex": round(float(d_tex), 3)}
    # v9(실시간 전용, skin_guard 지정 시): 소매(피부 비율)만으로는 THEFT를 내지 않고 VLM에 넘김.
    #   리허설에서 같은 사람도 자세·조명에 따라 피부 비율이 0.11~0.2까지 달라짐(흰 옷은 노란 조명에서 피부로 잡힘)
    if skin_guard is not None:
        detail["top_L"] = round(float(max(o["top"][0], k["top"][0])), 1)
        if score >= hi:
            label = "THEFT"
        elif score <= lo and d_skin <= skin_lo and d_tex <= tex_lo:
            label = "OWNER"
        else:
            label = "AMBIG"
        if d_skin >= skin_hi and label == "AMBIG":
            detail["skin_used"] = "vlm"
        return label, round(score, 1), detail
    if score >= hi or d_skin >= skin_hi:
        label = "THEFT"
    elif score <= lo and d_skin <= skin_lo and d_tex <= tex_lo:
        label = "OWNER"
    else:
        label = "AMBIG"
    return label, round(score, 1), detail
