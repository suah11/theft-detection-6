# 6조 오프라인 도난 감지 시스템

온디바이스 인공지능 실습 기말 프로젝트 · 이수아 / 박하윤 / 박종성

책상에 놓인 물건이 사라졌을 때 **주인이 가져갔는지(OWNER), 다른 사람이 가져갔는지(THEFT)** 를 카메라 1대와 Jetson Orin Nano Super만으로 판단한다. 입력은 영상뿐이고, 물건 종류·위치는 주지 않으며 얼굴은 쓰지 않는다. 판단이 어려우면 UNKNOWN으로 보류한다.

핵심 아이디어: 구분이 쉬우면 옷 색 비교 같은 경량 특징으로 바로 결론을 내고, **애매할 때만 VLM을 호출**한다(구성 P).

| 구성 (test 21개, v8) | 정확도 | 오경보 | 도난 놓침 | UNKNOWN | VLM 호출 | 지연 P95 |
|---|---|---|---|---|---|---|
| B1 (경량만) | 19/21 | 0 | 0 | 2 | 0 | 1.66초 |
| **P (제안, 최종)** | **20/21** | 0 | 1 | 0 | **2** | **3.54초** |
| B3 (항상 VLM) | 20/21 | 0 | 1 | 0 | 14 | 3.62초 |

※ 위 표는 팀이 촬영한 30개(data/labels_all30.csv) 중 test 21개로 평가한 결과입니다. 저장소에는 제출 규정(팀당 20클립, THEFT 10 / OWNER 10)에 따라 영상 20개(data/labels.csv)만 포함되어 있어 평가 대상이 다릅니다(test 21개 중 c020·c031·c032 미포함, dev 클립 c011·c026 포함). 아래 명령으로 제출 영상 20개를 실행하면 기대 결과는 P 19/20, B3 19/20, B1 17/20 + UNKNOWN 3이며, P·B3의 유일한 오답은 c019(소매 길이만 다른 도난)이고, B1은 오답 없이 c011·c013·c019를 UNKNOWN으로 보류합니다(B1은 VLM 없이 재현 확인).

보드 최대 메모리 4.06GB. 실시간 데모 리허설 9개 시나리오 9/9 (판정 표시 지연 평균 2.0초, 최대 3.5초).

---

## 폴더 구조
```
README.md              ← 이 문서 (실행 방법)
main.py                ← 녹화 영상 평가 (B1 / P / B3)
live_demo.py           ← 실시간 카메라 데모 (브라우저에 THEFT 빨강 / NORMAL·OWNER 초록)
run_demo.sh            ← 실시간 데모 실행 스크립트 (카메라 설정 + VLM 서버 + 데모)
run_clips.py           ← S0~S2만 빠르게 확인
rescore.py             ← 검증 라벨로 결과 CSV 재채점
compare_yolo.py        ← YOLO 후보 비교
theft/
  config.py            ← 모든 설정값
  pipeline.py          ← S0 변화 감지 · S2 상태 기계 (EMPTY→PLACED→OWNER_AWAY→TAKEN)
  s1_person.py         ← S1 YOLO11n 사람 검출 + IoU 추적
  s3_light.py          ← S3 경량 판정 (상의·하의 색, 소매 피부 비율, 무늬)
  s3_vlm.py            ← S3 상위 판정 (llama-server VLM, timeout·재시도·fallback)
data/
  clips/               ← 제출 영상 20개 (MP4)
  labels.csv           ← 제출 영상 20개 라벨 (THEFT 10, OWNER 10)
  labels_all30.csv     ← 보고서 실험에 쓴 30개 전체 라벨 (dev/test 구분 포함)
docs/
  보고서 · 발표자료 · DEVLOG.md(버전별 개발 기록)
```

## 데이터셋
- C270 웹캠 고정, 1280×720, 30fps, 약 40초. 자동 화이트밸런스·노출 끔 (WB 7000, 노출 70, gain 0).
- 촬영 순서: 빈 책상(3초 이상) → 주인이 물건을 놓고 머묾 → 주인 퇴장, 5초 이상 공백 → 다른 사람 등장·행동.
- 제출 20개: 유형마다 2개씩(N1은 3개, N5는 1개), hard case(T2·T3·T4·N1·N2·N3) 포함.

| 유형 | 상황 | 정답 | 제출 클립 |
|---|---|---|---|
| T1 | 옷 색이 확연히 다른 사람이 가져감 | THEFT | c001, c022 |
| T2 | 같은 색 계열, 무늬·로고만 다름 | THEFT | c008, c009 |
| T3 | 같은 색, 옷 종류·소매 길이만 다름 | THEFT | c019, c026 |
| T4 | 같은 옷, 백팩만 다름 | THEFT | c013, c014 |
| T5 | 몸으로 가리며 빠르게 가져감 | THEFT | c010, c028 |
| N1 | 주인이 다른 방향에서 돌아와 가져감 | OWNER | c003, c011, c024 |
| N2 | 다른 사람이 들었다가 제자리에 놓음 | OWNER | c004, c030 |
| N3 | 다른 사람이 물건 옆에 머물다 떠남 | OWNER | c005, c027 |
| N4 | 다른 사람이 물건 앞을 지나가며 가림 | OWNER | c006, c012 |
| N5 | 주인이 잠깐 떠났다 돌아와 머물다 떠남 | OWNER | c007 |

**라벨 형식 (`data/labels.csv`)**

| 열 | 뜻 |
|---|---|
| clip_id | 영상 번호 (파일 이름 앞부분, 예: `c001_T1_on.mp4` → `c001`) |
| type | 유형 (T1~T5, N1~N5) |
| answer | 정답 `THEFT` / `OWNER` (아무도 안 가져간 경우도 `OWNER`) |
| t_take | 반출 시각(초). 가방 바닥이 책상에서 처음 떨어지는 순간, 0.25초 간격으로 검증. 가린 채 드는 T5는 몸을 돌려 떠나기 시작하는 순간. 반출이 없으면 `-` |
| diff | 도난자와 주인의 차이 (color, logo, type, sleeve, item, bottom) |
| split | 우리 실험에서의 구분 (dev = 설정값 조정용, test = 최종 평가용) |

---

## 설치

### Jetson Orin Nano (JetPack 6, 실험 환경)
```bash
pip3 install --user onnxruntime          # OpenCV 4.8은 YOLO11 ONNX를 못 읽어서 --backend ort 사용
pip3 uninstall -y numpy                  # onnxruntime이 깐 numpy 2.x가 시스템 OpenCV를 깨뜨리면 제거
mkdir -p models
wget -O models/yolo11n.onnx https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx
```
VLM: llama.cpp의 `llama-server` + SmolVLM2-2.2B-Instruct-Q4_K_M.gguf, mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf

### PC (B1만, VLM 없이)
```bash
pip install opencv-python numpy onnxruntime
mkdir models && wget -O models/yolo11n.onnx https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx
```

## 실행 1 — 녹화 영상 평가

**최종 구성 P (애매할 때만 VLM, 직접 질의, debounce 1초)**
```bash
# VLM 서버를 먼저 켬 (포트 8080)
~/llama.cpp/build/bin/llama-server -m ~/models/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf \
  --mmproj ~/models/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf --port 8080 &

python3 main.py --clips data/clips --labels data/labels.csv --mode P \
  --vlm-mode direct --debounce 1.0 --backend ort \
  --server-url http://127.0.0.1:8080 --out results_P
```
**비교 실험군**
```bash
python3 main.py --clips data/clips --labels data/labels.csv --mode B1 --debounce 1.0 --backend ort --out results_B1
python3 main.py --clips data/clips --labels data/labels.csv --mode B3 --vlm-mode direct --debounce 1.0 \
  --backend ort --server-url http://127.0.0.1:8080 --out results_B3
```
- `--split dev` / `--split test`로 일부만 실행 (`labels_all30.csv` 사용 시)
- 결과: `results_*/results_*.csv` (클립별 판정, 반출 시각, 판정 경로, 지연), `*_strip.jpg` (장면 띠)
- 터미널 요약: 정확도, 오경보, 도난 놓침, UNKNOWN, VLM 호출 수, 지연 평균/P95
- 고장 주입 실험: `--fault flicker|dim|dark_after|bad_json`, `--vlm-timeout 0.1`, 서버 없이 실행

## 실행 2 — 실시간 데모 (Jetson + 웹캠)
```bash
./run_demo.sh                      # 카메라 설정 → VLM 서버(처음 한 번) → 데모
```
노트북 브라우저에서 `http://<Jetson IP>:8090` → F11 전체화면.
- 화면에 사람이 없으면 기준 화면을 자동으로 잡고 초록 NORMAL 표시 → 이후 손대지 않음
- 반출자가 화면을 떠난 뒤 0.7초 확인하고 결과 표시: **빨강 THEFT** / 초록 OWNER·NORMAL / 노랑 UNKNOWN
- 화면 아래에 FSM 상태, 판정 경로(FAST/ESCALATE/FALLBACK), fps 표시
- 노출은 장소 조명에 맞춰 시작 전에 `run_demo.sh`의 `EXP`를 83의 배수(83/166/250)로 설정 (형광등 60Hz 깜빡임 방지)
- 저장: `live_*.csv`(이벤트 로그), `demo_*.mp4`(녹화), `cap_*.jpg` · `story_*.jpg`(결과 화면 캡처)

## 주요 설정값 (`theft/config.py`, 근거는 보고서 4.1절)
| 설정 | 값 | 근거 |
|---|---|---|
| 기준 화면 | 시작 2초 | 촬영 규칙(빈 화면 3초 이상)보다 짧게 여유 |
| 물건 등록 | 2초 머묾 | 종류·위치 하드코딩 없음 |
| debounce | 1초 | 1/2/3초 ablation에서 정확도 같고 가장 빠름 |
| 경량 애매 구간 | 색차 12~25 | 25 이상 THEFT, 12 이하이고 소매·무늬도 같으면 OWNER, 사이는 VLM |
| VLM timeout / 재시도 | 3초 / 1회 | 14주차 19쪽 실패 처리 패턴 |
| 조명 변화 | 화면 40% | 넘으면 판정 보류, 끝까지 이어지면 UNKNOWN |

## 버전
- v5: 정상 성능 측정 · v6: 고장 주입 후 실패 처리 추가 · v8: 회귀 테스트(성능 동일)
- **v9 (제출)**: v8 + 실시간 데모 전용 개선(조명 밝기 보정·기준 화면 재설정, 소매 차이는 VLM에 질의, 결과 캡처). 녹화 영상 평가 결과는 v8과 같음. 자세한 기록은 `docs/DEVLOG.md`.

## AI 도구 사용
코드 작성, 실험, 결과 정리, 보고서 초안에 Claude를 사용했다. 모든 결과는 Jetson에서 직접 실행해 확인했고, 촬영·라벨 검증·최종 구성 선택은 팀이 직접 했다.
