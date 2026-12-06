# 6조 오프라인 도난감지 시스템

영상 1개 → **THEFT / OWNER / UNKNOWN** + 반출 시각(t_take). 얼굴은 사용하지 않음.

## 파이프라인
| 단계 | 파일 | 하는 일 | 언제 |
|---|---|---|---|
| S0 | theft/pipeline.py | 시작 2초 빈 화면과 비교해 변화 감지 | 매 프레임 (10fps) |
| S1 | theft/s1_person.py | YOLO11n 사람 검출 + IoU 추적(track ID) | S0에서 변화가 있을 때만 |
| S2 | theft/pipeline.py | EMPTY→PLACED→OWNER_AWAY→TAKEN(→RETURNED) | 매 프레임 |
| S3-경량 | theft/s3_light.py | 상의·하의 색(Lab), 소매(피부 비율), 무늬(에지) 비교 | 반출 때만 |
| S3-상위 | theft/s3_vlm.py | llama-server VLM: 옷 속성 JSON + "같은 사람?" 직접 질의 | P: 애매할 때만 / B3: 항상 |

- 물건 = 빈 화면에 새로 생겨 2초 이상 머문 것 (종류·위치 하드코딩 없음)
- 주인 = 물건이 놓일 때 가장 가까운 사람, 가져간 사람 = 사라지기 직전 가장 가까운 사람
- 실패 처리: VLM 타임아웃·오류 → 경량 결과로 대체(fallback), 경량도 애매하면 UNKNOWN. JSON 깨지면 1회만 재시도.

## 설치
```
pip install opencv-python numpy
mkdir -p models
wget -O models/yolo11n.onnx https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx
```
(Jetson OpenCV 4.8은 YOLO11 ONNX를 못 읽음 → `pip3 install --user onnxruntime` 후 `--backend ort`)
(Windows: `Invoke-WebRequest -Uri <위 주소> -OutFile models\yolo11n.onnx`)

## 실행
```
# B1: 경량만 (VLM 없이 노트북에서도 가능)
python main.py --clips clips --labels labels.csv --split dev --mode B1

# P(우리 방법) / B3 — Jetson, llama-server 자동 시작·종료
python3 main.py --clips ~/clips --labels labels.csv --split dev --mode P \
  --llama-server ~/llama.cpp/build/bin/llama-server \
  --vlm-model ~/models/<VLM>.gguf --mmproj ~/models/<mmproj>.gguf
python3 main.py ... --mode B3

# 이미 켜 둔 서버 사용
python3 main.py ... --mode P --server-url http://127.0.0.1:8080
```
## Ablation 옵션
| 옵션 | 내용 |
|---|---|
| `--no-gate` | S0 게이트 끔 (모든 프레임에 YOLO) |
| `--debounce 1.0` / `2.0` / `3.0` | 반출 판정 debounce 길이 |
| `--lo 8 --hi 20` 등 | 경량 판정 애매 구간 폭 |
| `--no-bottom` | 하의 색 특징 끔 |
| `--vlm-mode attr / direct / both` | VLM 판정 방식 |



## 실시간 데모 평가용 (run_demo.sh)
- 시나리오마다 `./run_demo.sh` 만 실행 (설정 고정). 끝나면 Ctrl+C → 다음 시나리오에 다시 실행
- 실행 뒤 손대지 않음: 사람이 없고 조용해지면 스스로 기준 화면(STARTING → 초록 NORMAL)
- 판정 표시: 빨강 **THEFT** / 초록 **OWNER·NORMAL** (화면 전체 테두리 + 큰 글씨), B가 화면을 떠난 뒤 확정
- 시작할 때 화면에 **사람·물건이 없어야** 함 (물건이 이미 있으면 기준 화면에 포함되어 반출을 못 봄)
- llama-server는 처음 한 번만 띄워 두고 재사용 (재실행 시 로딩 시간 없음)

## 실시간 데모 (live_demo.py)
```
bash ~/cam_setup.sh            # 자동 노출·WB 끄기 (재부팅·USB 재연결 후 매번)
python3 live_demo.py --mode P --backend ort --record demo.mp4 \
  --llama-server ~/llama.cpp/build/bin/llama-server \
  --vlm-model ~/vlm_lab/models/smolvlm2/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf \
  --mmproj ~/vlm_lab/models/smolvlm2/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf
```
- 노트북 브라우저: `http://192.168.55.1:8090` (live.sh는 끄고 실행)
- 시작 후 2초간 빈 책상 → 기준 화면. 터미널 `r`+Enter: 기준 화면 다시, `q`+Enter: 종료
- 입력 정책: **latest-frame** (카메라 스레드가 최신 프레임 1장만 보관, 밀리면 오래된 프레임은 버림)
- 화면: STATE(FSM) · PATH(FAST 바로 결론 / ESCALATE 상위 판정 / FALLBACK / HOLD 보류) · 처리 fps · YOLO ms · 사람 ID · 물건 박스 · 판정 배너
- 카메라 끊김: 1초 이상 못 읽으면 CAMERA LOST → 판정 보류(UNKNOWN), 2초마다 재연결, 다시 연결되면 기준 화면부터 새로
- 결과: `live_log.csv`(이벤트·판정), `--record`로 상태 표시 화면 녹화본
- 카메라 없이 연습: `--camera clips/c001_T1_on.mp4` (영상을 실시간 속도로 입력)

## 실패 처리 (14주차 18~19쪽)
| 패턴 | 우리 구현 |
|---|---|
| Timeout | VLM 요청 3초 초과 → 취소 (`--vlm-timeout`, 기본 3.0) |
| Retry (제한) | JSON 파싱 실패 → 1회만 재요청 (무제한 재시도 없음) |
| Fallback | VLM 실패·timeout·두 답 충돌 → 경량 특징 결과로 결정 |
| Fail-safe | 경량도 애매 / 영상이 30초 미만·읽기 실패 / 조명이 끝까지 바뀐 상태 → **UNKNOWN** |
| Graceful degradation | `--mode B1`: 상위 판정 끄고 변화 감지 + 경량 판정만 |

### 고장 주입 실험 (원본 영상은 그대로, 실행 중에만 적용)
```
--fault flicker      # 15초에 0.5초간 밝기 ×1.5 (형광등 깜빡임)
--fault dim          # 15~18초 밝기 ×0.5 (불 껐다 켬)
--fault dark_after   # 15초 이후 밝기 ×0.7 (조명이 계속 바뀜)
--fault bad_json     # VLM 응답이 잘린 것처럼 (--vlm-mode attr 에서 의미 있음)
--server-url http://127.0.0.1:8080   # 서버 없이 실행 → 연결 실패
--vlm-timeout 0.1                      # timeout 강제
```
출력의 `판정 경로`: no_take / light / vlm / fallback / input_error

## YOLO 후보 비교 (S1)
```
wget -O models/yolo26n.onnx https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx
python3 compare_yolo.py --clips ~/clips --labels labels_v2.csv --split dev --backend ort
# 파이프라인에 끼워서 비교
python3 main.py ... --model models/yolo26n.onnx --imgsz 640
```
사람 놓침 비율 = 후보 중 하나라도 사람을 찾은 프레임 대비 놓친 비율.

## 결과물 (`results/`)
- `results_<모드>.csv`: 클립별 판정, 반출 시각, 정답 여부, 판정 경로(light/vlm/fallback), YOLO 호출 수, S3 시간, E2E latency
- `<clip>_strip.jpg`: empty → person 1 → object placed → person 2 → after 장면 띠
- `crops/<clip>/owner_*.jpg, taker_*.jpg`: S3 입력 crop
- 화면 마지막: 정확도, 오경보, 도난 놓침, 유형별 결과, E2E 평균·P95, VLM 호출 수, peak 메모리

## 실행 환경·버전 (최종 결과 측정 기준)
| 항목 | 버전 |
|---|---|
| 보드 | Jetson Orin Nano Super 8GB, L4T R36.5.2 |
| Python / OpenCV / NumPy | 3.10.12 / 4.8.0 / 1.21.5 |
| onnxruntime | 1.23.2 (CPU) |
| YOLO | yolo11n.onnx (ultralytics assets v8.3.0), 입력 640 |
| VLM | SmolVLM2-2.2B-Instruct-Q4_K_M.gguf + mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf |
| llama.cpp (llama-server) | 0.8.0-dev, commit e0f142d, GNU 11.4.0 aarch64 |
| 최종 구성 | `--mode P --vlm-mode direct --debounce 1.0 --backend ort --imgsz 640` |

### Jetson 설치 주의
- OpenCV 4.8 DNN은 YOLO11 ONNX를 읽지 못함 → `pip3 install --user onnxruntime` 후 `--backend ort`
- onnxruntime 설치 시 numpy 2.x가 함께 설치되어 시스템 OpenCV가 깨짐 → `pip3 uninstall -y numpy` 로 사용자 numpy 제거 (시스템 numpy 1.21.5 사용)

### 최종 실행 예 (Jetson)
```
python3 main.py --clips ~/clips --labels labels_v2.csv --split test --mode P --vlm-mode direct \
  --debounce 1.0 --backend ort \
  --llama-server ~/llama.cpp/build/bin/llama-server \
  --vlm-model ~/vlm_lab/models/smolvlm2/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf \
  --mmproj ~/vlm_lab/models/smolvlm2/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf --out final_P
```
메모리: 실행 중 `tegrastats --interval 500 > mem.log &` → 종료 후 RAM 최댓값 확인.

## v9 — 실시간 데모 전용 개선 (리허설 2026-12-05에서 발견한 문제 대응)
녹화 영상 평가(`main.py`, test 21개)는 **v8과 결과 동일** (새 기능은 `live_demo.py`에서만 켜짐, `--no-adapt`로 끄면 v8 동작).

| 리허설에서 본 문제 | v9 대응 | 위치 |
|---|---|---|
| 오후 조명이 천천히 바뀌어 HOLD가 22초 이어짐, 반출 놓침 | 화면 전체 밝기 보정(gain) + 조명이 바뀐 채 3초 넘게 조용하면 기준 화면 다시 잡기(REBASE, 물건 자리는 유지) | `pipeline.py` `live_adapt`, `rebase_sec` |
| 조명이 바뀌면 같은 옷도 색 차이가 커짐 | 사람 사진에도 같은 밝기 보정 적용 | `pipeline.py` (ring 저장 시) |
| 흰 옷이 노란 조명에서 피부로 잡힘, 반팔은 자세마다 피부 비율이 0.11~0.2 차이 → 주인인데 THEFT | 실시간에서는 소매(피부 비율) 차이만으로 THEFT를 내지 않고 VLM에 넘김 | `s3_light.py` `skin_guard` |
| Ctrl+C로 끄면 VLM 서버까지 꺼짐, 녹화 파일 깨짐 | `setsid`로 서버 분리, Ctrl+C 시 녹화·로그 저장 후 종료 | `run_demo.sh`, `live_demo.py` |
| 판정 근거 확인·보고서용 그림 | 판정마다 `DETAIL`(특징 차이) 로그, `verdict_*.jpg`(주인/가져간 사람 사진), `cap_*.jpg`(결과 화면), `story_*.jpg`(빈 화면→주인→물건→B→결과 5장) | `live_demo.py` |
| 화면 조정용 | 상태 줄에 `light %`(조명 변화량), `gain`(밝기 보정) 표시 | `live_demo.py` |

남은 한계: 역광으로 검은 옷이 실루엣(밝기 2/255)이면 색·VLM 모두 판단 불가 → 사람 앞쪽 조명, 노출(`EXP=166`, 형광등 60Hz에 맞춰 83의 배수) 조정으로 해결.
