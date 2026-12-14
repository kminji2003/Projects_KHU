"""
TrueFeel — Face (Facial Expression) Modality Encoder (skeleton)
===============================================================
Pipeline:  webcam frames ──► DeepFace 7-emotion probs ──► GRU ──► (h_face, c_face)

Outputs, per the TrueFeel common interface  encode(frames) -> (h, c):
    h_face : torch.Tensor  [B, D]      표정 임베딩 (기본 D=128)
    c_face : torch.Tensor  [B]         신뢰도 ∈ [0,1]  (얼굴 검출률 + 분포 선명도)

핵심 아이디어 (음성 인코더와 동일한 설계 철학)
  · DeepFace 로 프레임마다 7종 감정 확률 벡터[angry,disgust,fear,happy,sad,
    surprise,neutral] 를 뽑아 시계열([T,7]) 로 만든다.
  · GRU + attention pooling 으로 시간 흐름을 요약해 표정 임베딩 h_face 생성.
  · c_face = 얼굴_검출률 × 분포_선명도
      - 얼굴_검출률 : T 프레임 중 얼굴이 실제로 검출된 비율 (결측 강건성, P1)
      - 분포_선명도 : 7종 확률분포의 엔트로피가 낮을수록(=한 감정에 확신) ↑
    → 얼굴이 가려지거나(결측) 애매하면(오분류 위험) c_face ↓ → 융합에서 자동 비중 축소

의존(설치는 환경에 맞게):
    pip install torch deepface opencv-python numpy
    (deepface 최초 실행 시 가중치 자동 다운로드)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn


# DeepFace 감정 라벨 순서(고정) — feat_dim 과 일치
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
# 각 감정의 Valence(긍정–부정)·Arousal(각성–이완) 좌표 (circumplex 기반, [-1,1])
#   v<0 부정 / v>0 긍정,  a<0 차분 / a>0 흥분
EMOTION_VA = {
    "angry":    (-0.40, +0.80),
    "disgust":  (-0.60, +0.20),
    "fear":     (-0.60, +0.80),
    "happy":    (+0.80, +0.50),
    "sad":      (-0.60, -0.40),
    "surprise": (+0.20, +0.80),
    "neutral":  ( 0.00,  0.00),
}


class EmotionState:
    """
    한 시점의 감정 상태.  7종 감정확률 -> 대표감정 + (arousal, valence) + conf.
        probs : dict {감정명: 확률}
        conf  : 신뢰도 c_face
    출력 예:
      <EmotionState happy (a=+0.36, v=-0.14, conf=0.01) | happy:0.19, disgust:0.16, sad:0.16>
    """
    def __init__(self, probs: dict, conf: float):
        self.probs = probs
        self.conf = float(conf)
        self.top = max(probs, key=probs.get) if probs else "neutral"
        # 확률로 가중한 arousal/valence
        self.valence = sum(p * EMOTION_VA[e][0] for e, p in probs.items())
        self.arousal = sum(p * EMOTION_VA[e][1] for e, p in probs.items())

    def __repr__(self):
        top3 = sorted(self.probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
        tail = ", ".join(f"{e}:{p:.2f}" for e, p in top3)
        return (f"<EmotionState {self.top} "
                f"(a={self.arousal:+.2f}, v={self.valence:+.2f}, conf={self.conf:.2f}) "
                f"| {tail}>")


def build_emotion_state(feats_np: np.ndarray, detected: np.ndarray,
                        conf: float) -> EmotionState:
    """검출된 프레임들의 평균 감정분포 -> EmotionState."""
    det = np.asarray(detected)
    if det.any():
        mean = feats_np[det].mean(axis=0)
    else:                                   # 얼굴 미검출 -> 균등분포
        mean = np.full(7, 1 / 7, dtype=np.float32)
    s = mean.sum()
    mean = mean / s if s > 0 else mean
    probs = {EMOTION_LABELS[i]: float(mean[i]) for i in range(7)}
    return EmotionState(probs, conf)


# ──────────────────────────────────────────────────────────────────────────
# 0. 설정
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class FaceEncoderConfig:
    feat_dim: int = 7                  # DeepFace 7종 감정 확률
    hidden_dim: int = 128              # GRU hidden / 출력 임베딩 D
    num_layers: int = 1                # GRU 층 수
    bidirectional: bool = False        # 실시간이면 False 권장
    dropout: float = 0.1
    # DeepFace 설정
    detector_backend: str = "opencv"   # opencv/ssd/mtcnn/retinaface …
    # 신뢰도(c_face) 관련
    min_detect_ratio: float = 0.0      # 이 이하 검출률이면 사실상 신뢰 0
    # 엔트로피 정규화: 7종 균등분포의 엔트로피 = log(7) 로 나눠 [0,1]
    #   sharpness = 1 - H/log(7)   (균등=0, 한곳집중=1)


# ──────────────────────────────────────────────────────────────────────────
# 1. 특징 추출: DeepFace  (frames -> [T, 7] 감정확률 시계열 + 검출마스크)
# ──────────────────────────────────────────────────────────────────────────
class DeepFaceExtractor:
    """
    프레임 리스트(BGR/RGB ndarray) 마다 DeepFace 로 7종 감정 확률을 추출.
    얼굴 미검출 프레임은 '검출 실패'로 표시하고 균등분포로 채움(마스크=False).
    deepface 미설치/미검출 환경을 위해 폴백(균등분포) 도 둠.
    """
    def __init__(self, cfg: FaceEncoderConfig):
        self.cfg = cfg
        self._ok = False
        self._first_err = None          # 첫 미검출 사유 저장(진단용)
        try:
            from deepface import DeepFace  # noqa: F401
            self._DeepFace = DeepFace
            self._ok = True
            print("[DeepFaceExtractor] deepface 로드 성공 \u2714")
        except Exception as e:
            print(f"[DeepFaceExtractor] \u26a0 deepface 미설치/로드실패({e}) "
                  f"\u2192 폴백(균등분포)만 사용하므로 c_face 는 항상 0 입니다. "
                  f"'pip install deepface tf-keras' 를 설치하세요.")

    def _one(self, frame: np.ndarray) -> Tuple[np.ndarray, bool]:
        """한 프레임 -> (prob[7], detected)"""
        if not self._ok:
            return np.full(7, 1 / 7, dtype=np.float32), False
        try:
            res = self._DeepFace.analyze(
                frame, actions=["emotion"],
                detector_backend=self.cfg.detector_backend,
                enforce_detection=True, silent=True,
            )
            d = res[0] if isinstance(res, list) else res
            emo = d["emotion"]                           # dict, 0~100 스케일
            vec = np.array([emo[k] for k in EMOTION_LABELS], dtype=np.float32)
            s = vec.sum()
            vec = vec / s if s > 0 else np.full(7, 1 / 7, dtype=np.float32)
            return vec, True
        except Exception as e:
            # 얼굴 미검출 등 -> 결측 처리 (첫 사유만 저장)
            if self._first_err is None:
                self._first_err = str(e)
            return np.full(7, 1 / 7, dtype=np.float32), False

    def __call__(self, frames: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        frames: 프레임(ndarray) 리스트 — 시간순
        return: feats [T,7] float32,  detected [T] bool
        """
        if len(frames) == 0:
            return np.zeros((0, 7), dtype=np.float32), np.zeros(0, dtype=bool)
        probs, flags = [], []
        for f in frames:
            v, ok = self._one(f)
            probs.append(v); flags.append(ok)
        flags_arr = np.array(flags, dtype=bool)
        # ── 진단 로그 ──
        n_det = int(flags_arr.sum())
        print(f"[진단] 얼굴 검출 프레임: {n_det}/{len(frames)} "
              f"(검출률 {n_det/max(1,len(frames)):.1%})")
        if n_det == 0 and self._ok and self._first_err:
            print(f"[진단] deepface 는 로드됐으나 얼굴 미검출. 첫 사유: {self._first_err}")
            print("[진단] \u2192 더 밝은 곳에서 / 얼굴을 화면 가운데·가까이 / "
                  "detector_backend 를 'retinaface' 나 'mtcnn' 으로 바꿔보세요.")
        return np.stack(probs).astype(np.float32), flags_arr


# ──────────────────────────────────────────────────────────────────────────
# 2. 신뢰도 신호: 얼굴 검출률 × 확률분포 선명도
# ──────────────────────────────────────────────────────────────────────────
class FaceConfidenceEstimator:
    """
    c_face = detect_ratio * sharpness  ∈ [0,1]
      · detect_ratio : 얼굴이 검출된 프레임 비율
      · sharpness    : 검출된 프레임들의 평균 (1 - H/log(7))
                       H=감정분포 엔트로피. 한 감정에 확신↑ → sharpness↑
    """
    def __init__(self, cfg: FaceEncoderConfig):
        self.cfg = cfg

    def __call__(self, feats: np.ndarray, detected: np.ndarray) -> float:
        n = len(detected)
        if n == 0:
            return 0.0
        detect_ratio = float(detected.mean())
        if not detected.any():
            return 0.0
        p = np.clip(feats[detected], 1e-9, 1.0)         # [k,7]
        p = p / p.sum(axis=1, keepdims=True)
        H = -(p * np.log(p)).sum(axis=1)                # [k]
        sharpness = float(np.clip(1.0 - H.mean() / np.log(7), 0.0, 1.0))
        c = detect_ratio * sharpness
        if detect_ratio < self.cfg.min_detect_ratio:
            c = 0.0
        return float(np.clip(c, 0.0, 1.0))


# ──────────────────────────────────────────────────────────────────────────
# 3. GRU 인코더 + 신뢰도 헤드  (학습 가능한 부분)  — 음성 인코더와 동일 구조
# ──────────────────────────────────────────────────────────────────────────
class FaceEncoder(nn.Module):
    """
    [B, T, 7] 감정확률 시계열 ─► GRU ─► attention pooling ─► h_face[B, D]
    최종 c_face = c_signal * c_model   (c_model 미사용 시 c_signal 그대로)
    """
    def __init__(self, cfg: FaceEncoderConfig, use_model_confidence: bool = True):
        super().__init__()
        self.cfg = cfg
        self.use_model_confidence = use_model_confidence
        D = cfg.hidden_dim

        self.gru = nn.GRU(
            input_size=cfg.feat_dim,
            hidden_size=D,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        out_dim = D * (2 if cfg.bidirectional else 1)

        self.attn = nn.Linear(out_dim, 1)
        self.proj = nn.Sequential(nn.Linear(out_dim, D), nn.LayerNorm(D), nn.GELU())
        if use_model_confidence:
            self.conf_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(),
                                           nn.Linear(D // 2, 1))

    def forward(
        self,
        feats: torch.Tensor,                    # [B, T, 7]
        lengths: Optional[torch.Tensor] = None, # [B] 유효 프레임 수
        c_signal: Optional[torch.Tensor] = None # [B] 검출률/선명도 신뢰도 ∈ [0,1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = feats.shape

        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                feats, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        else:
            out, _ = self.gru(feats)            # [B, T, out_dim]

        scores = self.attn(out).squeeze(-1)     # [B, T]
        if lengths is not None:
            mask = torch.arange(T, device=feats.device)[None, :] >= lengths[:, None]
            scores = scores.masked_fill(mask, float('-inf'))
        alpha = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (out * alpha).sum(dim=1)                   # [B, out_dim]

        h_face = self.proj(pooled)              # [B, D]

        if self.use_model_confidence:
            c_model = torch.sigmoid(self.conf_head(h_face).squeeze(-1))  # [B]
        else:
            c_model = torch.ones(B, device=feats.device)
        if c_signal is None:
            c_signal = torch.ones(B, device=feats.device)
        c_face = (c_signal.clamp(0, 1) * c_model).clamp(0, 1)            # [B]

        return h_face, c_face


# ──────────────────────────────────────────────────────────────────────────
# 4. 엔드투엔드 래퍼:  frames -> (h_face, c_face)
# ──────────────────────────────────────────────────────────────────────────
class FaceModality:
    """TrueFeel 공통 인터페이스:  encode(frames) -> (h, c)"""
    def __init__(self, cfg: Optional[FaceEncoderConfig] = None,
                 device: str = "cpu", use_model_confidence: bool = True):
        self.cfg = cfg or FaceEncoderConfig()
        self.device = device
        self.extractor = DeepFaceExtractor(self.cfg)
        self.confidence = FaceConfidenceEstimator(self.cfg)
        self.encoder = FaceEncoder(self.cfg, use_model_confidence).to(device)
        print(f"[FaceModality] feat_dim={self.cfg.feat_dim} (DeepFace 7-emotion)")

    @torch.no_grad()
    def encode(self, frames: List[np.ndarray]) -> Tuple[torch.Tensor, float]:
        """
        frames: 프레임(ndarray) 리스트 (시간순)
        return: (h_face [D], c_face float)
        분석한 감정 상태는 self.last_state 에 저장(summarize_emotion 형식).
        """
        feats_np, detected = self.extractor(frames)             # [T,7], [T]
        if feats_np.shape[0] == 0:                              # 프레임이 없을 때
            feats_np = np.full((1, 7), 1 / 7, dtype=np.float32)
            detected = np.zeros(1, dtype=bool)


        c_signal = self.confidence(feats_np, detected)          # float ∈ [0,1]

        feats = torch.from_numpy(feats_np).unsqueeze(0).to(self.device)  # [1,T,7]
        lengths = torch.tensor([feats.shape[1]], device=self.device)
        c_sig = torch.tensor([c_signal], dtype=torch.float32, device=self.device)

        self.encoder.eval()
        h, c = self.encoder(feats, lengths=lengths, c_signal=c_sig)
        c_face = float(c.squeeze(0))
        # 현재 감정 상태 저장(EmotionState) — 음성 인코더와 동일 형식
        self.last_state = build_emotion_state(feats_np, detected, c_face)
        return h.squeeze(0), c_face


# ──────────────────────────────────────────────────────────────────────────
# 5. 실제 웹캠 캡처 유틸
#    pip install opencv-python
# ──────────────────────────────────────────────────────────────────────────
def capture_webcam(seconds: float, fps: int = 5,
                   cam_index: int = 0, show: bool = False) -> List[np.ndarray]:
    """
    웹캠에서 `seconds`초 동안 초당 `fps` 프레임을 캡처해 리스트로 반환.
    표정은 느리게 변하므로 fps=3~5 면 충분(연산량↓).
    """
    import cv2, time
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"웹캠(cam_index={cam_index}) 을 열 수 없습니다.")
    print(f"📷 {seconds:.0f}초 캡처 시작 (fps={fps})... 카메라를 보세요")
    frames: List[np.ndarray] = []
    interval = 1.0 / fps
    t_end = time.time() + seconds
    next_t = time.time()
    while time.time() < t_end:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if now >= next_t:
            frames.append(frame.copy())
            next_t += interval
            if show:
                cv2.imshow("TrueFeel face capture", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    cap.release()
    if show:
        cv2.destroyAllWindows()
    print(f"✅ 캡처 완료 — {len(frames)} 프레임")
    return frames


def make_demo_frames(n: int = 20, size: int = 128):
    """
    웹캠/deepface 없이 동작만 확인하는 가짜 프레임.
    deepface 폴백이 균등분포를 주므로 c_face 는 낮게(검출실패/애매) 나와야 정상.
    """
    return [ (np.random.rand(size, size, 3) * 255).astype(np.uint8) for _ in range(n) ]


# ──────────────────────────────────────────────────────────────────────────
# 6. 사용 예시
#      "cam"  : 웹캠으로 SECONDS초 캡처 후 분석
#      "demo" : 웹캠 없이 가짜 프레임으로 동작 확인
# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    MODE = "cam"          # "cam" | "demo"
    SECONDS = 10          # cam 모드 캡처 길이(초)
    FPS = 5               # 초당 프레임 수 (표정은 3~5면 충분)
    CAM_INDEX = 0         # 웹캠 인덱스 (여러 대면 1,2…)
    SHOW = False          # True 면 미리보기 창 표시(q로 종료)

    cfg = FaceEncoderConfig()
    face = FaceModality(cfg, device="cpu", use_model_confidence=True)

    if MODE == "cam":
        frames = capture_webcam(SECONDS, fps=FPS, cam_index=CAM_INDEX, show=SHOW)
        h, c = face.encode(frames)
        print(f"[캐펰] h.shape={tuple(h.shape)}  c_face={c:.3f}")
        print(f"       현재 감정 상태 → {face.last_state}")

    else:  # "demo"
        frames = make_demo_frames()
        h, c = face.encode(frames)
        print(f"[데모] h.shape={tuple(h.shape)}  c_face={c:.3f}")
        print(f"       현재 감정 상태 → {face.last_state}")
        print("※ deepface 미설치/가짜프레임이면 균등분포라 c_face 가 낮게 나오는 게 정상")
