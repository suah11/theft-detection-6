"""파이프라인 기본 설정값. dev 클립으로만 조정한다."""
from dataclasses import dataclass, asdict


@dataclass
class Cfg:
    # 공통
    proc_fps: float = 10.0        # 30fps 영상 중 초당 몇 프레임을 처리할지
    small_w: int = 320            # S0/S2용 축소 해상도 (가로)
    # S0 변화 감지
    bg_sec: float = 2.0           # 시작 몇 초를 빈 화면(기준)으로 쓸지
    diff_thr: int = 25            # 기준 화면과 밝기 차이 임계값
    gate_min: float = 0.002       # 바뀐 픽셀 비율이 이보다 작으면 S1 생략
    use_gate: bool = True         # False면 S0 게이트 끔 (ablation)
    # S1 사람 검출
    det_conf: float = 0.35
    det_imgsz: int = 640
    # S2 FSM
    place_sec: float = 2.0        # 새로 생긴 것이 이만큼 머물면 '놓임'
    min_area: float = 0.002       # 물건 최소 크기 (화면 비율)
    max_area: float = 0.15        # 물건 최대 크기 (사람 오검출 방지)
    present_hi: float = 0.5       # 물건 영역 중 '바뀐' 비율이 이 이상이면 물건 있음
    present_lo: float = 0.25      # 이 이하면 물건 없음 (빈 책상)
    debounce_sec: float = 2.0     # 없음이 이만큼 계속되면 '가져감'
    reveal_lag: float = 0.5       # 가려졌다 드러난 시점에서 이만큼 앞을 반출 시각으로
    revert_sec: float = 1.0       # 가져감 뒤 다시 이만큼 보이면 '제자리에 놓음'으로 취소
    n_crops: int = 5              # S3로 넘길 사람 crop 개수
    # 추적
    track_iou: float = 0.3        # 이전 박스와 이 이상 겹치면 같은 사람(track)
    track_max_age: float = 1.0    # 이만큼 안 보이면 track 종료
    # 실패 처리 (fail-safe)
    min_clip_sec: float = 30.0    # 이보다 짧은 영상 = 녹화 끊김 → UNKNOWN
    light_thr: float = 0.4        # 사람·물건 밖 화면의 이 비율 이상이 바뀌면 '조명 변화'
    light_sec: float = 2.0        # 조명 변화가 영상 끝까지 이만큼 이어지면 → UNKNOWN
    bg_require_empty: bool = False  # 실시간: 사람이 보이면 기준 화면 수집을 처음부터 다시
    live_adapt: bool = False      # v9 실시간 전용: 밝기 보정 + 조명 바뀐 채 조용하면 기준 화면 재설정 (녹화 영상 평가는 끔 = v8과 동일)
    rebase_sec: float = 3.0       # 조명 변화가 이만큼 이어지고 사람도 이만큼 없으면 기준 화면 재설정
    # 고장 주입 (평가용): None / flicker / dim / dark_after
    fault: str = None
    fault_t: float = 15.0
    fault_gain: float = None

    def dict(self):
        return asdict(self)
