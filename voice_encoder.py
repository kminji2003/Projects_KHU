# voice_encoder.py  (TrueFeel 음성 인코더 + 감정 상태 출력 + 마이크 녹음 분석)
# raw wav ─► EGeMAPSExtractor ─► VoiceEncoder(GRU) ─► (h_voice, c_voice, emotion_state)
#                            └► VoiceConfidenceEstimator(VAD + SNR)
#                            └► AcousticEmotion(에너지/ZCR/피치 기반 감정 추정)  ← 수정 추가
#
# ── 2026-06 수정 요약 ─────────────────────────────────────────────────────
#  문제 : c_voice 가 매 사이클 0.0x 에 고정되고, 감정 분포도 (disgust:0.22 …)로 고정.
#  원인 : ① emotion_head/conf_head 가 '학습되지 않은 무작위 가중치' → 입력과 무관한
#            고정 출력 + c_model≈0.  ② c_signal = speech_ratio × (SNR/30) 로 과도 패널티.
#  수정 : ① 무작위 감정헤드 대신 '음향 특징 기반 규칙 감정 추정'(AcousticEmotion)으로
#            실제 입력에 반응하는 분포 산출.  ② c_voice = c_signal (모델신뢰도 곱 제거,
#            설명가능) + SNR 정규화 완화(ceil 20dB) + 발화 감지 시 바닥값.
#         ※ GRU 임베딩 h_voice 는 융합용 벡터로 그대로 유지(학습 시 교체 가능).
#
# 사용 예:
#   python voice_encoder.py                 # 무음/발화 smoke test
#   python voice_encoder.py --record 3      # 마이크로 3초 녹음 후 분석
#   python voice_encoder.py --record 5 --save out.wav
#   python voice_encoder.py --stream        # 연속 실시간 분석 (Ctrl+C 종료)

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# TrueFeel 공통 감정 라벨 (표정/채팅 모달과 동일하게 맞출 것)
EMOTION_LABELS = ["neutral", "happy", "sad", "angry", "surprise", "fear", "disgust"]

# 각 감정의 대략적 arousal/valence 좌표 (해석·융합용, -1~1)
EMOTION_AV = {
    "neutral":  (0.0,  0.0),
    "happy":    (0.6,  0.8),
    "sad":      (-0.4, -0.6),
    "angry":    (0.7, -0.6),
    "surprise": (0.8,  0.2),
    "fear":     (0.6, -0.5),
    "disgust":  (0.3, -0.6),
}


# ───────────────────────── 블록 1: eGeMAPS 특징 추출 ─────────────────────────
class EGeMAPSExtractor:
    """openSMILE eGeMAPSv02로 [T, 88] 특징 시계열 추출 (미설치 시 폴백)."""
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.dim = 88
        try:
            import opensmile
            self._smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
            )
            self._ok = True
        except Exception:
            self._smile = None
            self._ok = False

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        if self._ok:
            df = self._smile.process_signal(wav, self.sample_rate)
            feats = df.to_numpy(dtype=np.float32)
            if feats.shape[1] >= self.dim:
                return feats[:, : self.dim]
            pad = np.zeros((feats.shape[0], self.dim - feats.shape[1]), np.float32)
            return np.concatenate([feats, pad], axis=1)
        # 폴백: 프레임 RMS/ZCR 기반 간이 특징 (실행 가능성 보장용)
        frame = int(0.025 * self.sample_rate)
        hop = int(0.010 * self.sample_rate)
        frames = [wav[i:i + frame] for i in range(0, max(1, len(wav) - frame), hop)]
        out = []
        for f in frames:
            rms = float(np.sqrt(np.mean(f ** 2) + 1e-9))
            zcr = float(np.mean(np.abs(np.diff(np.sign(f))) > 0))
            out.append([rms, zcr] + [0.0] * (self.dim - 2))
        return np.asarray(out or [[0.0] * self.dim], np.float32)


# ───────────────────── 블록 2: 신호 기반 신뢰도 (VAD × SNR) ─────────────────────
class VoiceConfidenceEstimator:
    """발화구간 비율(VAD) × SNR 품질 → c_signal (설명 가능한 신뢰도).

    [수정] SNR 정규화 완화(0~20dB→0~1) + 발화가 또렷하면 바닥값을 둬,
    학습 전에도 c_voice 가 실제 발화 품질을 반영하도록 했다.
    """
    def __init__(self, sample_rate: int = 16000, vad_aggr: int = 2,
                 snr_ceil_db: float = 20.0, speech_floor: float = 0.35):
        self.sample_rate = sample_rate
        self.snr_ceil_db = snr_ceil_db      # [수정] 30 → 20dB (실내 마이크 현실화)
        self.speech_floor = speech_floor    # [수정] 발화 또렷하면 최소 보장
        try:
            import webrtcvad
            self._vad = webrtcvad.Vad(vad_aggr)
            self._ok = True
        except Exception:
            self._vad = None
            self._ok = False

    def speech_ratio(self, wav: np.ndarray) -> float:
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        fl = int(0.03 * self.sample_rate)  # 30ms 프레임
        if self._ok and fl > 0:
            votes = []
            for i in range(0, len(pcm) - fl, fl):
                try:
                    votes.append(self._vad.is_speech(pcm[i:i + fl].tobytes(), self.sample_rate))
                except Exception:
                    pass
            if votes:                       # [수정] VAD가 유효할 때만 사용, 비면 폴백으로
                return float(np.mean(votes))
        # 폴백: 에너지 절대 임계 (평균 대비가 아니라 고정 RMS 바닥)
        if fl <= 0:
            return 0.0
        e = np.array([np.sqrt(np.mean(wav[i:i + fl] ** 2) + 1e-9)
                      for i in range(0, max(1, len(wav) - fl), fl)])
        if len(e) == 0:
            return 0.0
        return float(np.mean(e > 0.01))     # [수정] RMS 0.01 초과 프레임 = 발화

    def snr_quality(self, wav: np.ndarray) -> float:
        p = wav ** 2
        noise = np.percentile(p, 10) + 1e-9
        snr_db = 10 * np.log10((p.mean() + 1e-9) / noise)
        return float(np.clip(snr_db / self.snr_ceil_db, 0.0, 1.0))  # [수정] /20

    def __call__(self, wav: np.ndarray) -> float:
        ratio = self.speech_ratio(wav)
        q = self.snr_quality(wav)
        # [수정] 곱셈(둘 중 하나만 낮아도 급락) 대신, 발화비율 주도 + SNR은 완만한 보정.
        #   c = ratio × (0.5 + 0.5·q)  → SNR 이 0 이어도 발화만 또렷하면 ratio×0.5 확보.
        c = ratio * (0.5 + 0.5 * q)
        # 발화가 충분히(>0.5) 감지되면 speech_floor 를 바닥으로 보장.
        if ratio > 0.5:
            c = max(c, self.speech_floor * ratio)
        return float(np.clip(c, 0.0, 1.0))


# ───────────── 블록 2b: 음향 특징 기반 감정 추정 (학습 없이 입력에 반응) ─────────────
class AcousticEmotion:
    """에너지(RMS)·ZCR·피치로 arousal/valence 를 추정하고, EMOTION_AV 좌표와의
    거리 softmax 로 7감정 분포를 만든다.

    [배경] 기존 emotion_head 는 학습 가중치가 없어 매번 같은 고정 분포를 냈다.
    실데이터/사전학습 모델이 준비되기 전까지, 입력에 실제로 반응하는 '설명 가능한'
    규칙 기반 추정으로 대체한다. (정식 모델 준비 시 이 블록만 교체하면 됨)
    """
    def __init__(self, sample_rate: int = 16000):
        self.sr = sample_rate

    def _pitch_hz(self, wav: np.ndarray) -> float:
        # 자기상관 기반 간이 피치 추정 (80~400Hz 탐색)
        w = wav - wav.mean()
        if np.sqrt(np.mean(w ** 2)) < 1e-4:
            return 0.0
        corr = np.correlate(w, w, mode="full")[len(w) - 1:]
        lo = int(self.sr / 400)   # 400Hz
        hi = int(self.sr / 80)    # 80Hz
        if hi >= len(corr) or lo >= hi:
            return 0.0
        seg = corr[lo:hi]
        lag = int(np.argmax(seg)) + lo
        return float(self.sr / lag) if lag > 0 else 0.0

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        """return: probs[7]  (EMOTION_LABELS 순서)"""
        if len(wav) < int(0.05 * self.sr):
            return np.ones(len(EMOTION_LABELS), np.float32) / len(EMOTION_LABELS)

        fl = int(0.025 * self.sr)
        rms = np.array([np.sqrt(np.mean(wav[i:i + fl] ** 2) + 1e-9)
                        for i in range(0, max(1, len(wav) - fl), fl)])
        energy = float(np.mean(rms))
        energy_var = float(np.std(rms))                      # 억양/다이내믹
        zcr = float(np.mean(np.abs(np.diff(np.sign(wav))) > 0))
        pitch = self._pitch_hz(wav)

        # --- arousal: 크고(에너지) 빠르고(ZCR) 억양 변화(var)가 크면 ↑ ---
        arousal = np.tanh(6.0 * energy + 2.0 * zcr + 10.0 * energy_var - 0.5)
        # --- valence: 피치가 적당히 높고 안정적이면 ↑, 거칠면(고ZCR+고에너지) ↓ ---
        pitch_term = 0.0 if pitch == 0 else np.tanh((pitch - 180.0) / 120.0)
        harsh = np.tanh(4.0 * energy + 3.0 * zcr - 1.2)       # 거칠기(부정)
        valence = float(np.clip(0.5 * pitch_term - 0.6 * harsh, -1.0, 1.0))
        arousal = float(np.clip(arousal, -1.0, 1.0))

        # --- (a,v) 와 각 감정 좌표의 거리 → softmax 분포 ---
        d = np.array([ (arousal - EMOTION_AV[l][0]) ** 2 +
                       (valence - EMOTION_AV[l][1]) ** 2 for l in EMOTION_LABELS ])
        logits = -2.5 * d                                     # 가까울수록 ↑
        logits -= logits.max()
        probs = np.exp(logits); probs /= probs.sum()
        return probs.astype(np.float32)


# ───────────── 감정 상태 출력 컨테이너 ─────────────
@dataclass
class EmotionState:
    label: str                       # 현재 감정 (argmax)
    probs: dict = field(default_factory=dict)  # 감정별 확률
    arousal: float = 0.0             # 추정 흥분도 (-1~1)
    valence: float = 0.0             # 추정 정서가 (-1~1)
    confidence: float = 0.0          # c_voice (신호 신뢰도)

    def __repr__(self):
        top = ", ".join(f"{k}:{v:.2f}" for k, v in
                        sorted(self.probs.items(), key=lambda x: -x[1])[:3])
        return (f"<EmotionState {self.label} "
                f"(a={self.arousal:+.2f}, v={self.valence:+.2f}, "
                f"conf={self.confidence:.2f}) | {top}>")


# ───────────────────── 블록 3: 음성 인코더 (GRU 임베딩) ─────────────────────
class VoiceEncoder(nn.Module):
    """[B,T,88] → GRU → attention pooling → h[B,128]  (융합용 임베딩).
    감정 분류는 AcousticEmotion 이 담당하므로 여기선 임베딩만 생성한다.
    conf_head/emotion_head(미학습)는 혼선을 피하기 위해 제거했다.
    """
    def __init__(self, in_dim: int = 88, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True, bidirectional=False)
        self.attn = nn.Linear(hidden, 1)              # attention pooling

    def forward(self, x: torch.Tensor):
        """x: [B, T, in_dim] → h[B, hidden]"""
        out, _ = self.gru(x)                          # [B, T, H]
        w = torch.softmax(self.attn(out), dim=1)      # [B, T, 1]
        h = (w * out).sum(dim=1)                       # [B, H]  attention pooled
        return h


# ───────────────── 블록 4: TrueFeel 공통 모달 인터페이스 ─────────────────
class VoiceModality:
    """공통 인터페이스. encode(wav) → (h_voice, c_voice, emotion_state)."""
    def __init__(self, sample_rate: int = 16000, device: str = "cpu"):
        self.sample_rate = sample_rate
        self.device = device
        self.extractor = EGeMAPSExtractor(sample_rate)
        self.conf_est = VoiceConfidenceEstimator(sample_rate)
        self.emotion = AcousticEmotion(sample_rate)        # [수정] 규칙 기반 감정
        self.encoder = VoiceEncoder().to(device).eval()

    @torch.no_grad()
    def encode(self, wav: np.ndarray):
        wav = np.asarray(wav, np.float32).reshape(-1)
        feats = self.extractor(wav)                               # [T, 88]
        x = torch.from_numpy(feats).unsqueeze(0).to(self.device)  # [1, T, 88]
        h = self.encoder(x)

        c_voice = float(self.conf_est(wav))                       # [수정] = c_signal

        probs = self.emotion(wav)                                 # [수정] 음향 기반
        prob_map = {lab: float(p) for lab, p in zip(EMOTION_LABELS, probs)}
        label = EMOTION_LABELS[int(np.argmax(probs))]
        a = sum(prob_map[l] * EMOTION_AV[l][0] for l in EMOTION_LABELS)
        v = sum(prob_map[l] * EMOTION_AV[l][1] for l in EMOTION_LABELS)

        state = EmotionState(label=label, probs=prob_map,
                             arousal=a, valence=v, confidence=c_voice)
        h_voice = h.squeeze(0).cpu().numpy()
        return h_voice, c_voice, state


# ───────────────── 블록 5: 마이크 녹음 ─────────────────
class MicRecorder:
    """마이크로 오디오를 녹음해 float32 mono [-1,1] 파형으로 반환.
    sounddevice를 우선 사용하고, 없으면 pyaudio로 폴백한다."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._backend = None
        try:
            import sounddevice  # noqa
            self._backend = "sounddevice"
        except Exception:
            try:
                import pyaudio  # noqa
                self._backend = "pyaudio"
            except Exception:
                self._backend = None

    def available(self) -> bool:
        return self._backend is not None

    def record(self, seconds: float = 3.0) -> np.ndarray:
        if self._backend == "sounddevice":
            import sounddevice as sd
            print(f"● {seconds:.1f}초 녹음 시작... (지금 말씀하세요)")
            audio = sd.rec(int(seconds * self.sample_rate),
                           samplerate=self.sample_rate, channels=1, dtype="float32")
            sd.wait()
            print("■ 녹음 완료.")
            return audio.reshape(-1).astype(np.float32)

        if self._backend == "pyaudio":
            import pyaudio
            chunk = 1024
            pa = pyaudio.PyAudio()
            stream = pa.open(format=pyaudio.paInt16, channels=1,
                             rate=self.sample_rate, input=True,
                             frames_per_buffer=chunk)
            print(f"● {seconds:.1f}초 녹음 시작... (지금 말씀하세요)")
            buf = []
            for _ in range(int(self.sample_rate / chunk * seconds)):
                buf.append(stream.read(chunk, exception_on_overflow=False))
            stream.stop_stream(); stream.close(); pa.terminate()
            print("■ 녹음 완료.")
            pcm = np.frombuffer(b"".join(buf), dtype=np.int16).astype(np.float32)
            return pcm / 32768.0

        raise RuntimeError(
            "마이크 백엔드가 없습니다. 'pip install sounddevice' 또는 "
            "'pip install pyaudio'로 설치하세요.")

    def stream(self, window: float = 2.0, hop: float = 1.0):
        """슬라이딩 윈도우로 연속 녹음. 매 hop초마다 최근 window초 파형을 yield."""
        if self._backend != "sounddevice":
            raise RuntimeError("실시간 스트림은 sounddevice가 필요합니다. "
                               "'pip install sounddevice'")
        import sounddevice as sd
        import queue
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        buf = np.zeros(int(window * self.sample_rate), np.float32)
        hop_n = int(hop * self.sample_rate)

        def cb(indata, frames, t, status):
            q.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=self.sample_rate, channels=1,
                            dtype="float32", callback=cb):
            print("● 실시간 분석 시작 (Ctrl+C 종료)")
            acc = np.zeros(0, np.float32)
            while True:
                acc = np.concatenate([acc, q.get()])
                while len(acc) >= hop_n:
                    chunk, acc = acc[:hop_n], acc[hop_n:]
                    buf = np.concatenate([buf[hop_n:], chunk])
                    yield buf.copy()


def save_wav(path: str, wav: np.ndarray, sample_rate: int = 16000):
    """녹음 파형을 16-bit PCM WAV로 저장 (표준 wave 모듈만 사용)."""
    import wave
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def _print_result(tag: str, h, c, emo: EmotionState):
    print(f"[{tag}] h.shape={h.shape}  c_voice={c:.3f}")
    print(f"       현재 감정 상태 → {emo}")


# ─────────────────────────── 블록 6: CLI 진입점 ───────────────────────────
def main():
    ap = argparse.ArgumentParser(description="TrueFeel 음성 인코더 + 마이크 감정 분석")
    ap.add_argument("--record", type=float, default=None,
                    help="마이크로 N초 녹음 후 1회 분석")
    ap.add_argument("--stream", action="store_true",
                    help="연속 실시간 분석 (Ctrl+C 종료)")
    ap.add_argument("--save", type=str, default=None, help="녹음을 WAV로 저장할 경로")
    ap.add_argument("--sr", type=int, default=16000, help="샘플레이트 (기본 16000)")
    args = ap.parse_args()

    vm = VoiceModality(sample_rate=args.sr)

    # 1) 마이크 1회 녹음 분석
    if args.record is not None:
        rec = MicRecorder(args.sr)
        if not rec.available():
            print("⚠ 마이크 백엔드 없음 → 'pip install sounddevice' 후 다시 실행하세요.")
            return
        wav = rec.record(args.record)
        if args.save:
            save_wav(args.save, wav, args.sr)
            print(f"💾 저장: {args.save}")
        h, c, emo = vm.encode(wav)
        _print_result("녹음", h, c, emo)
        return

    # 2) 실시간 연속 분석
    if args.stream:
        rec = MicRecorder(args.sr)
        if not rec.available():
            print("⚠ 실시간 분석은 sounddevice가 필요합니다.")
            return
        try:
            for wav in rec.stream(window=2.0, hop=1.0):
                h, c, emo = vm.encode(wav)
                _print_result("실시간", h, c, emo)
        except KeyboardInterrupt:
            print("\n■ 종료.")
        return

    # 3) 인자 없으면 smoke test (무음 vs 합성 발화)
    sr = args.sr
    silence = np.zeros(sr, np.float32)
    speech = (0.2 * np.sin(2 * np.pi * 150 * np.arange(sr) / sr)
              + 0.05 * np.random.randn(sr)).astype(np.float32)
    for name, wav in [("무음", silence), ("발화", speech)]:
        h, c, emo = vm.encode(wav)
        _print_result(name, h, c, emo)
    print("\n팁: 실제 마이크로 분석하려면  python voice_encoder.py --record 3")


if __name__ == "__main__":
    main()
