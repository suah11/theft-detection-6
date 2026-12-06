#!/bin/bash
# 평가용 실시간 데모 실행 (설정 고정: 시나리오마다 이 스크립트만 다시 실행)
# 1) llama-server가 안 떠 있으면 한 번만 띄워 둠 (재실행 때 모델 로딩 시간 절약)
# 2) 카메라 설정 적용 → 3) live_demo 실행 (Ctrl+C로 종료 후 다시 ./run_demo.sh)
cd "$(dirname "$0")"
LLAMA=$HOME/llama.cpp/build/bin/llama-server
M=$HOME/vlm_lab/models/smolvlm2/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf
MM=$HOME/vlm_lab/models/smolvlm2/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf
UNKNOWN_AS=${UNKNOWN_AS:-unknown}     # 팀에서 정한 값으로 고정: unknown / theft / normal

if ! curl -s -m 1 http://127.0.0.1:8080/health > /dev/null; then
  echo ">>> llama-server 시작 (처음 한 번, 로딩 대기)..."
  setsid nohup $LLAMA -m $M --mmproj $MM --port 8080 -ngl 99 -c 4096 > llama_server.log 2>&1 &
  for i in $(seq 1 120); do curl -s -m 1 http://127.0.0.1:8080/health > /dev/null && break; sleep 1; done
fi
WB=7000 EXP=${EXP:-166} GAIN=0 bash $HOME/cam_setup.sh > /dev/null
python3 live_demo.py --mode P --vlm-mode direct --debounce 1.0 --backend ort \
  --server-url http://127.0.0.1:8080 --unknown-as $UNKNOWN_AS \
  --record demo_$(date +%H%M%S).mp4 --log live_$(date +%H%M%S).csv
