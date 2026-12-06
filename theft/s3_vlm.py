"""S3 상위 판정: llama-server(VLM)에 두 사람 crop을 보내 옷 속성 JSON + 직접 질의.
실패 처리: 요청 타임아웃, JSON 파싱 실패 시 1회만 재시도, 그래도 실패하면 None 반환(→ 경량 결과로 대체)."""
import base64
import json
import os
import subprocess
import time
import urllib.request

import cv2

ATTR_SCHEMA = {
    "type": "object",
    "properties": {
        "top_color": {"type": "string", "enum": ["black", "white", "gray", "navy", "blue", "red", "green",
                                                  "yellow", "brown", "beige", "pink", "purple", "orange", "other"]},
        "top_type": {"type": "string", "enum": ["t-shirt", "long-sleeve", "hoodie", "zip-up", "shirt",
                                                 "jacket", "sweater", "other"]},
        "top_pattern": {"type": "string", "enum": ["plain", "stripes", "check", "logo_or_text", "other"]},
        "bottom_color": {"type": "string", "enum": ["black", "blue_jeans", "gray", "navy", "white", "beige",
                                                     "brown", "other"]},
        "backpack_on_back": {"type": "boolean"},
    },
    "required": ["top_color", "top_type", "top_pattern", "bottom_color", "backpack_on_back"],
}
ATTR_PROMPT = ("Describe only the clothing of the person in this image. Ignore the face and the background. "
               "backpack_on_back: is a backpack worn on the back or shoulders? A bag held in the hand does not count. "
               "Answer in JSON.")
SAME_PROMPT = ("Image 1 and image 2 each show a person (faces may be cut off). "
               "Judging only by clothing (top color, top type, sleeves, pattern/logo, pants, backpack worn on the back), "
               "are they the same person wearing the same outfit? Answer only Yes or No.")
COMPARE_KEYS = ["top_color", "top_type", "top_pattern", "bottom_color", "backpack_on_back"]


def _b64(img, max_side=384):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


class VLMJudge:
    def __init__(self, url="http://127.0.0.1:8080", timeout=3.0, no_think=False, fault=None):
        self.url, self.timeout, self.no_think, self.fault = url.rstrip("/"), timeout, no_think, fault
        self.calls, self.total_ms, self.failures, self.retries = 0, 0.0, 0, 0

    def _chat(self, images, prompt, schema=None, max_tokens=120):
        content = [{"type": "image_url", "image_url": {"url": _b64(im)}} for im in images]
        content.append({"type": "text", "text": prompt})
        body = {"messages": [{"role": "user", "content": content}],
                "temperature": 0, "max_tokens": max_tokens}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "attr", "schema": schema}}
        if self.no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())["choices"][0]["message"]["content"]
        finally:
            self.calls += 1
            self.total_ms += (time.perf_counter() - t0) * 1000
        if self.fault == "bad_json" and schema:   # 고장 주입: 응답이 중간에 잘린 것처럼
            out = out[: max(1, len(out) // 2)]
        return out

    def attributes(self, crop):
        for attempt in range(2):          # JSON 깨지면 1회만 재시도 (무제한 재시도 금지)
            try:
                return json.loads(self._chat([crop], ATTR_PROMPT, ATTR_SCHEMA))
            except json.JSONDecodeError:
                if attempt == 0:
                    self.retries += 1
                continue
        return None

    def same_person(self, crop_a, crop_b):
        ans = self._chat([crop_a, crop_b], SAME_PROMPT, max_tokens=5).strip().lower()
        return True if ans.startswith("yes") else (False if ans.startswith("no") else None)

    def judge(self, owner_crop, taker_crop, mode="both"):
        """반환: ("THEFT"|"OWNER"|"UNKNOWN", 상세) / 서버 오류·타임아웃이면 (None, 상세)."""
        t0 = time.perf_counter()
        info = {}
        try:
            verdicts = []
            if mode in ("attr", "both"):
                a, b = self.attributes(owner_crop), self.attributes(taker_crop)
                info["owner_attr"], info["taker_attr"] = a, b
                if a and b:
                    diff = [k for k in COMPARE_KEYS if a.get(k) != b.get(k)]
                    info["diff"] = diff
                    verdicts.append("THEFT" if diff else "OWNER")
            if mode in ("direct", "both"):
                same = self.same_person(owner_crop, taker_crop)
                info["same_answer"] = same
                if same is not None:
                    verdicts.append("OWNER" if same else "THEFT")
            info["vlm_s"] = round(time.perf_counter() - t0, 2)
            if not verdicts:
                return None, info
            if len(set(verdicts)) == 1:
                return verdicts[0], info
            # 속성 비교와 직접 질의가 서로 다르면 VLM도 확신 없음 → 경량 결과로 대체 (fallback)
            info["conflict"] = True
            return None, info
        except Exception as e:            # 타임아웃·연결 실패 → 상위에서 경량 결과로 대체
            self.failures += 1
            info["error"] = type(e).__name__
            info["vlm_s"] = round(time.perf_counter() - t0, 2)
            return None, info


class LlamaServer:
    """llama-server 자동 시작·종료 (예시의 E2E pipeline 방식)."""
    def __init__(self, binary, model, mmproj, port=8080, ngl=99, ctx=4096):
        self.cmd = [os.path.expanduser(binary), "-m", os.path.expanduser(model),
                    "--mmproj", os.path.expanduser(mmproj), "--port", str(port),
                    "-ngl", str(ngl), "-c", str(ctx)]
        self.url = f"http://127.0.0.1:{port}"
        self.proc = None

    def __enter__(self):
        print(">>> llama-server 시작 (모델 로딩)...")
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(180):
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        print(">>> 서버 준비 완료")
                        return self
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server가 바로 종료됨 (경로·모델 파일 확인)")
            time.sleep(1)
        raise RuntimeError("llama-server 준비 시간 초과")

    def __exit__(self, *a):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            print(">>> llama-server 종료")
