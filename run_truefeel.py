"""
TrueFeel — 통합 실행 스크립트 (run_truefeel.py)
================================================
음성(voice_encoder) · 표정(face_encoder) · 채팅(chat_encoder) 세 인코더를
한 번에 불러, 융합 계층(fusion)으로 통합 감정 e_t · c_t · δ_t 를 산출한다.

같은 폴더에 아래 네 파일이 있어야 한다:
    voice_encoder.py   face_encoder.py   chat_encoder.py   fusion.py

⚠ 세 인코더의 반환 규격이 조금씩 다르다. 이 스크립트는 그 차이를 흡수한다:
    · 음성: encode(wav) -> (h:np.ndarray, c, EmotionState)  / .confidence / .label
            생성 VoiceModality(sample_rate, device), 녹음 MicRecorder
    · 표정: encode(frames) -> (h:tensor, c) + .last_state    / .conf / .top
    · 채팅: encode(msgs)   -> (h:tensor, c) + .last_state    / .conf / .top

실행 모드(MODE):
    "demo"  : 마이크/웹캠/채팅 없이 가짜 입력으로 전체 파이프라인 1회 확인
    "once"  : 마이크 N초 + 웹캠 N초 + 데모 채팅을 1회 수집해 융합
    "live"  : 주기마다 (웹캠 + 마이크 + 최근 채팅) 을 융합. Ctrl+C 로 중단.

설치(필요한 모달만):
    pip install torch numpy
    pip install sounddevice                                  # 음성(마이크)
    pip install deepface tf-keras opencv-python werkzeug     # 표정(웹캠)
    pip install sentence-transformers                        # 채팅(Ko-SBERT)
    pip install pytchat / chzzkpy                            # 라이브 채팅(live)
"""

from __future__ import annotations
import csv
import os
import time
import traceback
from datetime import datetime

import numpy as np
import torch

# ── 네 모듈 import ──
from voice_encoder import VoiceModality, MicRecorder
from face_encoder import FaceEncoderConfig, FaceModality
from chat_encoder import ChatEncoderConfig, ChatModality, demo_messages
from fusion import ConfidenceWeightedFusion, FusionConfig, ModalityInput, CANON_EMOTIONS


# ══════════════════════════════════════════════════════════════════════════
# 설정
# ══════════════════════════════════════════════════════════════════════════
MODE = "live"             # "demo" | "once" | "live"

DIM = 128                 # 세 인코더 공통 임베딩 차원
VOICE_SECONDS = 5         # 한 번에 녹음할 음성 길이(초)
FACE_SECONDS = 5          # 한 번에 캡처할 표정 길이(초)
FACE_FPS = 5
CONFLICT_THRESHOLD = 0.5  # δ_t 충돌 판정 임계값

# live 모드 채팅 설정
CHAT_PLATFORM = "chzzk"   # "youtube" | "chzzk" | "stdin"
STREAM_ID = "bb382c2c0cc9fa7c86ab3b037fb5799c"

# 결과 CSV 저장 설정
CSV_PATH = "truefeel_log_1211.csv"   # 각 사이클 결과를 한 행씩 누적저장


# ══════════════════════════════════════════════════════════════════════════
# 결과를 CSV 로 누적 저장
# ══════════════════════════════════════════════════════════════════════════
class CsvLogger:
    """사이클마다 모달별 상태 + 융합 결과를 CSV 한 행으로 저장한다.
    파일이 없으면 헤더를 쓰고, 있으면 이어서 append 한다.
    """
    def __init__(self, path: str):
        self.path = path
        self.cycle = 0
        base = ["timestamp", "cycle"]
        per_mod = []
        for m in ("voice", "face", "chat"):
            per_mod += [f"{m}_conf", f"{m}_top", f"{m}_valence", f"{m}_arousal"]
        fusion_cols = ["c_t", "valence", "arousal", "delta", "conflict",
                       "v_personal", "v_collective",
                       "w_voice", "w_face", "w_chat", "fused_top"]
        prob_cols = [f"p_{e}" for e in CANON_EMOTIONS]
        self.header = base + per_mod + fusion_cols + prob_cols
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.header)
        else:  # 이어쓰기: 직전 cycle 번호를 이어받는다
            try:
                with open(path, "r", encoding="utf-8-sig") as f:
                    rows = list(csv.reader(f))
                if len(rows) > 1 and rows[-1]:
                    self.cycle = int(rows[-1][1])
            except Exception:
                pass

    def log(self, inputs: dict, r):
        """inputs = {name: ModalityInput}, r = FusionResult"""
        self.cycle += 1
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
               "cycle": self.cycle}
        for m in ("voice", "face", "chat"):
            mi = inputs.get(m)
            row[f"{m}_conf"]    = f"{mi.c:.4f}"        if mi else ""
            row[f"{m}_top"]     = mi.top               if mi else ""
            row[f"{m}_valence"] = f"{mi.valence:+.4f}" if mi else ""
            row[f"{m}_arousal"] = f"{mi.arousal:+.4f}" if mi else ""
        w = r.weights or {}
        row.update({
            "c_t": f"{r.c_t:.4f}", "valence": f"{r.valence:+.4f}",
            "arousal": f"{r.arousal:+.4f}", "delta": f"{r.delta:.4f}",
            "conflict": int(bool(r.conflict)),
            "v_personal": f"{r.v_personal:+.4f}",
            "v_collective": f"{r.v_collective:+.4f}",
            "w_voice": f"{w.get('voice', 0.0):.4f}",
            "w_face":  f"{w.get('face', 0.0):.4f}",
            "w_chat":  f"{w.get('chat', 0.0):.4f}",
            "fused_top": r.fused_top,
        })
        fp = r.fused_probs or {}
        for e in CANON_EMOTIONS:
            row[f"p_{e}"] = f"{float(fp.get(e, 0.0)):.4f}"
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=self.header).writerow(row)
        print(f"  💾 CSV 저장 → {self.path} (cycle {self.cycle})")


# ══════════════════════════════════════════════════════════════════════════
# 공통: 서로 다른 인코더 출력을 ModalityInput 으로 흡수
# ══════════════════════════════════════════════════════════════════════════
def _to_input(name: str, h, state):
    """h(numpy 또는 tensor) + state(.conf 또는 .confidence)를 ModalityInput 으로."""
    if h is None or state is None:
        return None
    if isinstance(h, np.ndarray):                 # 음성 인코더는 numpy 반환
        h = torch.from_numpy(h).float()
    # 신뢰도 속성명: 음성=confidence, 표정/채팅=conf
    conf = getattr(state, "conf", None)
    if conf is None:
        conf = getattr(state, "confidence", 0.0)
    # 대표감정 속성명: 음성=label, 표정/채팅=top
    top = getattr(state, "top", None) or getattr(state, "label", "neutral")
    return ModalityInput(name=name, h=h, c=float(conf),
                         valence=float(getattr(state, "valence", 0.0)),
                         arousal=float(getattr(state, "arousal", 0.0)),
                         top=top,
                         probs=dict(getattr(state, "probs", {}) or {}))


def fuse(fusion, mods: dict, logger=None):
    """mods = {"voice":(h,state), "face":(h,state), "chat":(h,state)} (일부 생략 가능)"""
    inputs = {}
    for name, (h, state) in mods.items():
        mi = _to_input(name, h, state)
        if mi is not None:
            inputs[name] = mi
    if not inputs:
        print("  (융합할 모달이 없음)")
        return None
    r = fusion(inputs)
    print(f"  ⇒ 통합 감정 {r}")
    print(r.emotion_bar())
    print(r.va_plane())
    if logger is not None:
        try:
            logger.log(inputs, r)
        except Exception as e:
            print(f"  [CSV] 저장 실패 ({type(e).__name__}: {e})")
    return r


# ── 모달별 안전 수집(한 모달이 실패해도 나머지로 융합 — P1 결측 강건성) ──
def safe_voice(voice, seconds):
    try:
        rec = MicRecorder(voice.sample_rate)
        if not rec.available():
            print("  [음성] 건너뜀 (마이크 백엔드 없음: pip install sounddevice)")
            return None, None
        wav = rec.record(seconds)
        h, c, state = voice.encode(wav)                 # ★ 음성은 3개 반환
        print(f"  [음성] c_voice={c:.3f}  {state}")
        return h, state
    except Exception as e:
        print(f"  [음성] 건너뜀 ({type(e).__name__}: {e})")
        return None, None


def safe_face(face, seconds, fps):
    try:
        from face_encoder import capture_webcam
        frames = capture_webcam(seconds, fps=fps, cam_index=0, show=False)
        h, c = face.encode(frames)                      # 표정은 2개 + last_state
        print(f"  [표정] c_face={c:.3f}  {face.last_state}")
        return h, face.last_state
    except Exception as e:
        print(f"  [표정] 건너뜀 ({type(e).__name__}: {e})")
        return None, None


def safe_chat(chat, messages):
    try:
        if not messages:
            print("  [채팅] 최근 구간 메시지 없음 → 건너뜀")
            return None, None
        h, c = chat.encode(messages)                    # 채팅은 2개 + last_state
        print(f"  [채팅] c_chat={c:.3f}  {chat.last_state}")
        return h, chat.last_state
    except Exception as e:
        print(f"  [채팅] 건너뜀 ({type(e).__name__}: {e})")
        return None, None


# ── 표정(웹캠)과 음성(마이크)을 동시에 수집 (같은 시간 구간을 함께 관찰) ──
def capture_face_voice_concurrent(voice, face, face_seconds, face_fps, voice_seconds):
    """표정 캡처와 음성 녹음을 각각 별도 스레드에서 '동시에' 실행한다.
    순차(표정→음성) 대신 두 센서가 같은 구간을 함께 보도록 한다.
    반환: (hf, sf, hv, sv)
    """
    import threading
    results = {}

    def _face():
        results["face"] = safe_face(face, face_seconds, face_fps)

    def _voice():
        results["voice"] = safe_voice(voice, voice_seconds)

    t_face = threading.Thread(target=_face, daemon=True)
    t_voice = threading.Thread(target=_voice, daemon=True)

    # 동시 시작
    print(f"  [동시수집] 웹캠 {face_seconds}s + 마이크 {voice_seconds}s 병렬 시작...")
    t_face.start()
    t_voice.start()
    # 둘 다 끝날 때까지 대기 (실제 소요 ≈ max(face_seconds, voice_seconds))
    t_face.join()
    t_voice.join()

    hf, sf = results.get("face", (None, None))
    hv, sv = results.get("voice", (None, None))
    return hf, sf, hv, sv


# ══════════════════════════════════════════════════════════════════════════
# 1. demo — 외부 장치 없이 전체 파이프라인 한 번
# ══════════════════════════════════════════════════════════════════════════
def run_demo(voice, face, chat, fusion, logger=None):
    print("\n=== [DEMO] 가짜 입력으로 전체 파이프라인 1회 ===")

    # 음성: 가짜 발화 파형 직접 생성 (make_demo_audio 가 없으므로)
    try:
        sr = voice.sample_rate
        t = np.arange(sr) / sr
        wav = (0.2 * np.sin(2 * np.pi * 150 * t)
               + 0.05 * np.random.randn(sr)).astype(np.float32)
        hv, cv, sv = voice.encode(wav)                  # ★ 3개 반환
        print(f"  [음성] c_voice={cv:.3f}  {sv}")
    except Exception as e:
        print(f"  [음성] 데모 불가 ({e}) → 생략")
        hv, sv = None, None

    # 표정: 가짜 프레임
    try:
        from face_encoder import make_demo_frames
        frames = make_demo_frames()
        hf, cf = face.encode(frames)
        sf = face.last_state
        print(f"  [표정] c_face={cf:.3f}  {sf}")
    except Exception as e:
        print(f"  [표정] 데모 불가 ({e}) → 생략")
        hf, sf = None, None

    # 채팅: hype 가짜 채팅
    hc, sc = safe_chat(chat, demo_messages("hype"))

    fuse(fusion, {"voice": (hv, sv), "face": (hf, sf), "chat": (hc, sc)}, logger)


# ══════════════════════════════════════════════════════════════════════════
# 2. once — 실제 장치로 1회
# ══════════════════════════════════════════════════════════════════════════
def run_once(voice, face, chat, fusion, logger=None):
    print("\n=== [ONCE] 마이크+웹캠(동시)+데모채팅 1회 ===")
    hf, sf, hv, sv = capture_face_voice_concurrent(      # ★ 표정·음성 동시 수집
        voice, face, FACE_SECONDS, FACE_FPS, VOICE_SECONDS)
    hc, sc = safe_chat(chat, demo_messages("hype"))    # 채팅은 데모
    fuse(fusion, {"voice": (hv, sv), "face": (hf, sf), "chat": (hc, sc)}, logger)


# ══════════════════════════════════════════════════════════════════════════
# 3. live — 주기마다 (웹캠+마이크+실시간채팅) 융합
# ══════════════════════════════════════════════════════════════════════════
def run_live(voice, face, chat, fusion, logger=None):
    import threading
    from chat_encoder import ChatBuffer, collect_youtube, collect_chzzk, collect_stdin

    buffer = ChatBuffer(window_sec=chat.cfg.window_sec)
    if CHAT_PLATFORM == "youtube":
        target, args = collect_youtube, (STREAM_ID, buffer)
    elif CHAT_PLATFORM == "chzzk":
        target, args = collect_chzzk, (STREAM_ID, buffer)
    else:
        target, args = collect_stdin, (buffer,)
    threading.Thread(target=target, args=args, daemon=True).start()

    print(f"\n=== [LIVE] 채팅={CHAT_PLATFORM} · Ctrl+C 중단 ===")
    cycle = 0
    try:
        while True:
            cycle += 1
            print(f"\n──── 사이클 {cycle} ────")
            hf, sf, hv, sv = capture_face_voice_concurrent(   # ★ 표정·음성 동시 수집
                voice, face, FACE_SECONDS, FACE_FPS, VOICE_SECONDS)
            hc, sc = safe_chat(chat, buffer.recent())
            fuse(fusion, {"voice": (hv, sv), "face": (hf, sf), "chat": (hc, sc)}, logger)
            # 음성·표정 녹음 시간이 사실상 주기를 만들므로 추가 sleep 생략
    except KeyboardInterrupt:
        print("\n중단됨")


# ══════════════════════════════════════════════════════════════════════════
def main():
    print("TrueFeel 통합 파이프라인 초기화 중...")
    voice = VoiceModality(sample_rate=16000, device="cpu")      # Config 안 씀
    face = FaceModality(FaceEncoderConfig())
    chat = ChatModality(ChatEncoderConfig(), device="cpu", use_model_confidence=True)
    fusion = ConfidenceWeightedFusion(
        FusionConfig(dim=DIM, conflict_threshold=CONFLICT_THRESHOLD))
    logger = CsvLogger(CSV_PATH)                 # ★ 결과 CSV 로거
    print(f"초기화 완료. (결과는 {CSV_PATH} 에 저장됩니다)\n")

    if MODE == "demo":
        run_demo(voice, face, chat, fusion, logger)
    elif MODE == "once":
        run_once(voice, face, chat, fusion, logger)
    elif MODE == "live":
        run_live(voice, face, chat, fusion, logger)
    else:
        print(f"알 수 없는 MODE: {MODE}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()