"""
TrueFeel — Chat (Collective Signal) Emotion Encoder (skeleton)
===============================================================
Pipeline:  live chat msgs ──► Ko-SBERT 임베딩 + 감정분류 ──► GRU ──► (h_chat, c_chat)

Outputs, per the TrueFeel common interface  encode(messages) -> (h, c):
    h_chat : torch.Tensor  [B, D]      채팅 임베딩 (기본 D=128)
    c_chat : torch.Tensor  [B]         신뢰도 ∈ [0,1]  (채팅량 × 감정 일관성)

핵심 아이디어 (음성/표정 인코더와 동일한 설계 철학)
  · 최근 N초(기본 10초) 동안 들어온 채팅 메시지들을 모아
    - Ko-SBERT 로 각 메시지를 문장 임베딩(768d) 으로 바꾸고
    - 감정분류기로 7종 감정(angry..neutral) 확률을 뽑아 [M,7] 시계열로 만든다.
  · GRU + attention pooling 으로 메시지 흐름을 요약해 채팅 임베딩 h_chat 생성.
  · c_chat = 채팅량_충분도 × 감정_일관성
      - 채팅량_충분도 : 최근 구간 메시지 수가 많을수록 ↑ (집단 신호의 안정성)
      - 감정_일관성   : 메시지별 감정이 한 방향으로 쏠릴수록 ↑ (의견 분산↓)
    → 채팅이 거의 없거나(결측) 감정이 사방팔방(불일치)이면 c_chat ↓
      → 융합에서 집단 신호의 비중이 자동으로 줄어든다.

* 채팅은 '집단(collective)' 신호 — 표정·음성(개인, personal) 과 대비된다.
  이 둘의 valence 차이가 뒤에서 개인↔집단 불일치 지표 δ_t 가 된다.

의존(설치는 환경에 맞게):
    pip install torch sentence-transformers numpy
    (Ko-SBERT: 'jhgan/ko-sroberta-multitask' 등. 미설치 시 폴백 임베딩/규칙 감정 사용)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
import re
import numpy as np
import torch
import torch.nn as nn


# 감정 라벨 순서(고정) — 음성/표정 인코더와 동일
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# 각 감정의 Valence(긍정–부정)·Arousal(각성–이완) 좌표 ([-1,1]) — 세 인코더 공통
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
    한 시점의 감정 상태. 7종 감정확률 -> 대표감정 + (arousal, valence) + conf.
    출력 예:
      <EmotionState happy (a=+0.36, v=-0.14, conf=0.52) | happy:0.41, surprise:0.22, neutral:0.18>
    """
    def __init__(self, probs: dict, conf: float):
        self.probs = probs
        self.conf = float(conf)
        self.top = max(probs, key=probs.get) if probs else "neutral"
        self.valence = sum(p * EMOTION_VA[e][0] for e, p in probs.items())
        self.arousal = sum(p * EMOTION_VA[e][1] for e, p in probs.items())

    def __repr__(self):
        top3 = sorted(self.probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
        tail = ", ".join(f"{e}:{p:.2f}" for e, p in top3)
        return (f"<EmotionState {self.top} "
                f"(a={self.arousal:+.2f}, v={self.valence:+.2f}, conf={self.conf:.2f}) "
                f"| {tail}>")


# ──────────────────────────────────────────────────────────────────────────
# 0. 설정
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class ChatEncoderConfig:
    emb_dim: int = 768                 # Ko-SBERT 문장 임베딩 차원
    feat_dim: int = 7                  # 메시지별 감정확률 7종
    hidden_dim: int = 128              # GRU hidden / 출력 임베딩 D
    num_layers: int = 1
    bidirectional: bool = False
    dropout: float = 0.1
    # 신뢰도(c_chat) 관련
    window_sec: float = 10.0           # 최근 몇 초의 채팅을 한 구간으로 볼지
    full_volume: int = 15              # 이 개수 이상이면 '채팅량 충분'(=1.0)
    sbert_model: str = "jhgan/ko-sroberta-multitask"
    # 감정 어휘(폴백 규칙 분류기용) — Ko-SBERT 분류기 없을 때만 사용
    lexicon: dict = field(default_factory=lambda: {
        "happy":    ["ㅋㅋ", "ㅎㅎ", "웃긴", "개웃", "행복", "좋다", "좋아", "ㄱㅇㄷ", "최고", "사랑", "😂", "😁"],
        "surprise": ["헐", "대박", "미쳤", "어마", "와", "오?", "엥", "실화", "😮", "😲"],
        "angry":    ["화나", "짜증", "열받", "개빡", "싫", "노잼", "😡", "👎"],
        "sad":      ["슬프", "ㅠㅠ", "ㅜㅜ", "눈물", "안타", "불쌍", "😢", "😭"],
        "fear":     ["무섭", "소름", "오싹", "위험", "조심", "😱"],
        "disgust":  ["역겹", "더럽", "극혐", "비위", "🤢"],
    })


# ──────────────────────────────────────────────────────────────────────────
# 1. 특징 추출: Ko-SBERT 임베딩 + 메시지별 감정확률
# ──────────────────────────────────────────────────────────────────────────
class ChatFeatureExtractor:
    """
    메시지 리스트 -> (emb [M,768], emo [M,7])
      · emb : Ko-SBERT 문장 임베딩 (GRU 입력)
      · emo : 메시지별 7종 감정확률 (c_chat 일관성 계산 + EmotionState 용)
    sentence-transformers 미설치 시 폴백(해시 임베딩 + 어휘 규칙 감정)을 쓴다.
    """
    def __init__(self, cfg: ChatEncoderConfig):
        self.cfg = cfg
        self._sbert = None
        try:
            from sentence_transformers import SentenceTransformer
            self._sbert = SentenceTransformer(cfg.sbert_model)
            self.cfg.emb_dim = self._sbert.get_sentence_embedding_dimension()
            print(f"[ChatFeatureExtractor] Ko-SBERT 로드 성공 \u2714 (emb_dim={self.cfg.emb_dim})")
        except Exception as e:
            print(f"[ChatFeatureExtractor] \u26a0 sentence-transformers 미설치/로드실패({e}) "
                  f"\u2192 해시 임베딩 + 어휘 규칙 감정 폴백 사용. "
                  f"'pip install sentence-transformers' 권장.")

    # --- 문장 임베딩 ---
    def _embed(self, msgs: List[str]) -> np.ndarray:
        if self._sbert is not None:
            return np.asarray(self._sbert.encode(msgs), dtype=np.float32)
        # 폴백: 문자 해시 기반 임의 임베딩 (동작 확인용, 의미 없음)
        out = np.zeros((len(msgs), self.cfg.emb_dim), dtype=np.float32)
        for i, m in enumerate(msgs):
            rng = np.random.default_rng(abs(hash(m)) % (2**32))
            out[i] = rng.standard_normal(self.cfg.emb_dim).astype(np.float32)
        return out

    # --- 메시지별 감정확률 (폴백: 어휘 규칙) ---
    def _emotion(self, msg: str) -> np.ndarray:
        scores = {e: 0.0 for e in EMOTION_LABELS}
        low = msg.lower()
        for emo, kws in self.cfg.lexicon.items():
            for kw in kws:
                if kw in low:
                    scores[emo] += 1.0
        # 반복 문자(ㅋㅋㅋ, !!!, ??)는 각성↑ 보정
        if re.search(r"(ㅋ{3,}|ㅎ{3,}|!{2,})", msg):
            scores["happy"] += 0.5
        if "?" in msg and scores["surprise"] == 0:
            scores["surprise"] += 0.3
        vec = np.array([scores[e] for e in EMOTION_LABELS], dtype=np.float32)
        if vec.sum() == 0:
            vec[EMOTION_LABELS.index("neutral")] = 1.0   # 감정어 없으면 중립
        return vec / vec.sum()

    def __call__(self, msgs: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        if len(msgs) == 0:
            return (np.zeros((0, self.cfg.emb_dim), dtype=np.float32),
                    np.zeros((0, 7), dtype=np.float32))
        emb = self._embed(msgs)
        emo = np.stack([self._emotion(m) for m in msgs]).astype(np.float32)
        return emb, emo


# ──────────────────────────────────────────────────────────────────────────
# 2. 신뢰도 신호: 채팅량 충분도 × 감정 일관성
# ──────────────────────────────────────────────────────────────────────────
class ChatConfidenceEstimator:
    """
    c_chat = volume_adequacy * emotion_consistency  ∈ [0,1]
      · volume_adequacy    : min(1, 메시지수 / full_volume)  — 채팅이 많을수록 ↑
      · emotion_consistency: 1 - H(평균감정분포)/log(7) — 감정이 한쪽으로 쏠릴수록 ↑
    """
    def __init__(self, cfg: ChatEncoderConfig):
        self.cfg = cfg

    def __call__(self, emo: np.ndarray) -> Tuple[float, float, float]:
        m = len(emo)
        if m == 0:
            return 0.0, 0.0, 0.0
        volume = float(min(1.0, m / max(1, self.cfg.full_volume)))
        mean = emo.mean(axis=0)
        mean = mean / mean.sum() if mean.sum() > 0 else mean
        p = np.clip(mean, 1e-9, 1.0)
        H = -(p * np.log(p)).sum()
        consistency = float(np.clip(1.0 - H / np.log(7), 0.0, 1.0))
        c = float(np.clip(volume * consistency, 0.0, 1.0))
        return c, volume, consistency


# ──────────────────────────────────────────────────────────────────────────
# 3. GRU 인코더 + 신뢰도 헤드 — 음성/표정 인코더와 동일 구조
# ──────────────────────────────────────────────────────────────────────────
class ChatEncoder(nn.Module):
    """
    [B, M, emb_dim] 메시지 임베딩 시퀀스 ─► GRU ─► attention pooling ─► h_chat[B, D]
    최종 c_chat = c_signal * c_model
    """
    def __init__(self, cfg: ChatEncoderConfig, use_model_confidence: bool = True):
        super().__init__()
        self.cfg = cfg
        self.use_model_confidence = use_model_confidence
        D = cfg.hidden_dim

        self.gru = nn.GRU(
            input_size=cfg.emb_dim,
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
        emb: torch.Tensor,                      # [B, M, emb_dim]
        lengths: Optional[torch.Tensor] = None, # [B] 유효 메시지 수
        c_signal: Optional[torch.Tensor] = None # [B] 채팅량×일관성 ∈ [0,1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = emb.shape
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=M)
        else:
            out, _ = self.gru(emb)

        scores = self.attn(out).squeeze(-1)     # [B, M]
        if lengths is not None:
            mask = torch.arange(M, device=emb.device)[None, :] >= lengths[:, None]
            scores = scores.masked_fill(mask, float('-inf'))
        alpha = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (out * alpha).sum(dim=1)                   # [B, out_dim]

        h_chat = self.proj(pooled)              # [B, D]

        if self.use_model_confidence:
            c_model = torch.sigmoid(self.conf_head(h_chat).squeeze(-1))
        else:
            c_model = torch.ones(B, device=emb.device)
        if c_signal is None:
            c_signal = torch.ones(B, device=emb.device)
        c_chat = (c_signal.clamp(0, 1) * c_model).clamp(0, 1)

        return h_chat, c_chat


def build_emotion_state(emo: np.ndarray, conf: float) -> EmotionState:
    """메시지별 감정확률 [M,7] 의 평균 -> EmotionState."""
    if len(emo) == 0:
        mean = np.full(7, 1 / 7, dtype=np.float32)
    else:
        mean = emo.mean(axis=0)
    s = mean.sum()
    mean = mean / s if s > 0 else mean
    probs = {EMOTION_LABELS[i]: float(mean[i]) for i in range(7)}
    return EmotionState(probs, conf)


# ──────────────────────────────────────────────────────────────────────────
# 4. 엔드투엔드 래퍼:  messages -> (h_chat, c_chat)
# ──────────────────────────────────────────────────────────────────────────
class ChatModality:
    """TrueFeel 공통 인터페이스:  encode(messages) -> (h, c)"""
    def __init__(self, cfg: Optional[ChatEncoderConfig] = None,
                 device: str = "cpu", use_model_confidence: bool = True):
        self.cfg = cfg or ChatEncoderConfig()
        self.device = device
        self.extractor = ChatFeatureExtractor(self.cfg)     # emb_dim 확정
        self.confidence = ChatConfidenceEstimator(self.cfg)
        self.encoder = ChatEncoder(self.cfg, use_model_confidence).to(device)
        self.last_state: Optional[EmotionState] = None
        print(f"[ChatModality] emb_dim={self.cfg.emb_dim}, feat_dim={self.cfg.feat_dim}")

    @torch.no_grad()
    def encode(self, messages: List[str]) -> Tuple[torch.Tensor, float]:
        """
        messages: 최근 구간(window_sec)에 들어온 채팅 문자열 리스트
        return: (h_chat [D], c_chat float)
        분석한 집단 감정 상태는 self.last_state 에 저장.
        """
        emb_np, emo_np = self.extractor(messages)           # [M,emb], [M,7]
        c_signal, volume, consistency = self.confidence(emo_np)

        if emb_np.shape[0] == 0:                            # 채팅 없음
            emb_np = np.zeros((1, self.cfg.emb_dim), dtype=np.float32)
            emo_np = np.full((1, 7), 1 / 7, dtype=np.float32)

        emb = torch.from_numpy(emb_np).unsqueeze(0).to(self.device)  # [1,M,emb]
        lengths = torch.tensor([emb.shape[1]], device=self.device)
        c_sig = torch.tensor([c_signal], dtype=torch.float32, device=self.device)

        self.encoder.eval()
        h, c = self.encoder(emb, lengths=lengths, c_signal=c_sig)
        c_chat = float(c.squeeze(0))

        self.last_state = build_emotion_state(emo_np, c_chat)
        print(f"[진단] 메시지 {len(messages)}개 | 채팅량충분도={volume:.2f} "
              f"일관성={consistency:.2f} \u2192 c_signal={c_signal:.3f}")
        return h.squeeze(0), c_chat


# ──────────────────────────────────────────────────────────────────────────
# 5. 데모용 가짜 채팅
# ──────────────────────────────────────────────────────────────────────────
def demo_messages(kind: str = "hype") -> List[str]:
    if kind == "hype":          # 한 감정으로 쏠림 → 일관성↑ → c_chat↑
        return ["ㅋㅋㅋㅋ 개웃기네", "대박 미쳤다", "ㅋㅋㅋ 최고",
                "와 실화냐", "ㅋㅋㅋㅋㅋ", "개웃", "레전드네", "ㄱㅇㄷ"]
    if kind == "mixed":         # 감정 제각각 → 일관성↓ → c_chat↓
        return ["ㅋㅋ 웃긴다", "아 짜증나", "ㅠㅠ 슬프다", "헐 대박",
                "극혐이네", "무섭다", "그냥 그럼"]
    return []                   # 채팅 없음 → c_chat=0


# ──────────────────────────────────────────────────────────────────────────
# 5-b. 실시간 채팅 버퍼 + 수집기 (유튜브 / 치지직)
# ──────────────────────────────────────────────────────────────────────────
import time
import threading
from collections import deque


class ChatBuffer:
    """최근 window_sec 초의 (시각, 메시지) 만 유지하는 슬라이딩 버퍼 (스레드 안전)."""
    def __init__(self, window_sec: float = 10.0):
        self.window = window_sec
        self._dq = deque()               # (ts, text)
        self._lock = threading.Lock()
        self._total = 0                  # 누적 수신 메시지 수(진단용)

    def push(self, text: str):
        if not text:
            return
        with self._lock:
            self._dq.append((time.time(), text))
            self._total += 1

    def recent(self) -> List[str]:
        """최근 window_sec 초 메시지 리스트 반환 (오래된 건 버림)."""
        cut = time.time() - self.window
        with self._lock:
            while self._dq and self._dq[0][0] < cut:
                self._dq.popleft()
            return [t for _, t in self._dq]

    @property
    def total_received(self) -> int:
        return self._total


def collect_youtube(video_id: str, buffer: "ChatBuffer"):
    """유튜브 라이브 채팅 -> buffer.   pip install pytchat"""
    import pytchat
    chat = pytchat.create(video_id=video_id)
    print(f"[YouTube] 채팅 수집 시작 (video_id={video_id})")
    while chat.is_alive():
        for c in chat.get().sync_items():
            buffer.push(c.message)
        time.sleep(0.5)


def collect_chzzk(channel_id: str, buffer: "ChatBuffer",
                  nid_aut: str = "P4CODW75olvWAD7LUrO1HD9xFKBaDvAFhIHXZgmUlN3qb7URIwTteFCQaqVH1", 
                  nid_ses: str = "AAABjXmr4p2vBWn/thkI3kgsbQZuUM24jLnABd8iFgECAD/+VhmpP4BErJwlEj+06I2RJR1q4GUXIqqK3g89ry6R4QPPB2gvb26Bz1CMPui4yHzWzapfyWm1L7roSlyEUQTQwHOWyQ+vNuFHDBkuqucgqCTn8DK4PtBYbeqDbZ6QlI68pSGBd84nvMjPvmJkMfZ97bvu+IfjrHe1moPI+m7Il1c5cVO/HcO66yKESeyz1ytv/xoUmykDLIlPsboFQCZQHWpjQwM7XnWlEdvdP0uct9PVHW/8M32YxvjeXxJjsWgYifnH9IXirXwWKNZg4bODD8EK0+QMOkbWNwzd+mkPn9I6ON1RhZFniHXZVCRxbSAdMcCTUlQtSqalKnxejhC63X1gO60ACw4SjeR9QKSNE7YU4Z8szavekl2v/46eN6ToVAr9GoUAYPkVWs/PQxVlZ0MZr8nQNDf/Jnv664gBRTnZxePt6UtOsc2Wy9cx4dTgYVhGeTWHE3uJyFYo1tpA/s6IUiTxZsiDOd/jmt2/yac="):
    """치지직 라이브 채팅 -> buffer. (chzzkpy v2 비공식 API, 네이버 쿠키 필요)
    pip install chzzkpy
    쿠키(NID_AUT, NID_SES)는 인자로 주거나 환경변수로 설정."""
    import os
    # v2 부터 비공식 ChatClient 는 chzzkpy.unofficial.chat 으로 이동함
    from chzzkpy.unofficial.chat import ChatClient, ChatMessage

    nid_aut = nid_aut or os.environ.get("NID_AUT", "P4CODW75olvWAD7LUrO1HD9xFKBaDvAFhIHXZgmUlN3qb7URIwTteFCQaqVH1")
    nid_ses = nid_ses or os.environ.get("NID_SES", "AAABjXmr4p2vBWn/thkI3kgsbQZuUM24jLnABd8iFgECAD/+VhmpP4BErJwlEj+06I2RJR1q4GUXIqqK3g89ry6R4QPPB2gvb26Bz1CMPui4yHzWzapfyWm1L7roSlyEUQTQwHOWyQ+vNuFHDBkuqucgqCTn8DK4PtBYbeqDbZ6QlI68pSGBd84nvMjPvmJkMfZ97bvu+IfjrHe1moPI+m7Il1c5cVO/HcO66yKESeyz1ytv/xoUmykDLIlPsboFQCZQHWpjQwM7XnWlEdvdP0uct9PVHW/8M32YxvjeXxJjsWgYifnH9IXirXwWKNZg4bODD8EK0+QMOkbWNwzd+mkPn9I6ON1RhZFniHXZVCRxbSAdMcCTUlQtSqalKnxejhC63X1gO60ACw4SjeR9QKSNE7YU4Z8szavekl2v/46eN6ToVAr9GoUAYPkVWs/PQxVlZ0MZr8nQNDf/Jnv664gBRTnZxePt6UtOsc2Wy9cx4dTgYVhGeTWHE3uJyFYo1tpA/s6IUiTxZsiDOd/jmt2/yac=")
    if not (nid_aut and nid_ses):
        print("[Chzzk] ⚠ NID_AUT / NID_SES 쿠키가 비어 있습니다. "
              "환경변수로 설정하거나 PLATFORM='stdin' 으로 테스트하세요.")
        return

    client = ChatClient(channel_id)

    @client.event
    async def on_chat(message: "ChatMessage"):
        buffer.push(message.content)

    print(f"[Chzzk] 채팅 수집 시작 (channel_id={channel_id})")
    client.run(nid_aut, nid_ses)


def collect_stdin(buffer: "ChatBuffer"):
    """플랫폼 연동 없이 손으로 쳐서 테스트: 한 줄 입력 = 채팅 한 개."""
    print("[stdin] 채팅을 직접 입력하세요 (빈 줄+Enter 반복). Ctrl+C 로 종료")
    try:
        while True:
            line = input()
            if line.strip():
                buffer.push(line.strip())
    except (EOFError, KeyboardInterrupt):
        return


# ──────────────────────────────────────────────────────────────────────────
# 6. 사용 예시
#      "live" : 실시간 채팅을 ANALYZE_EVERY 초마다 최근 window_sec 구간으로 분석
#      "demo" : 가짜 채팅(hype/mixed/empty)으로 동작 확인
# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    MODE = "live"             # "live" | "demo"

    # ── live 설정 ──
    PLATFORM = "chzzk"      # "youtube" | "chzzk" | "stdin"
    STREAM_ID = "bb382c2c0cc9fa7c86ab3b037fb5799c"   # 유튜브 video_id 또는 치지직 channel_id
    ANALYZE_EVERY = 5         # 몇 초마다 한 번씩 분석할지(초)

    # ── demo 설정 ──
    DEMO_KIND = "hype"        # "hype" | "mixed" | "empty"

    cfg = ChatEncoderConfig()
    chat = ChatModality(cfg, device="cpu", use_model_confidence=True)

    if MODE == "live":
        buffer = ChatBuffer(window_sec=cfg.window_sec)

        # 수집기를 백그라운드 스레드로 (분석 루프를 막지 않도록)
        if PLATFORM == "youtube":
            target, args = collect_youtube, (STREAM_ID, buffer)
        elif PLATFORM == "chzzk":
            import os
            target = collect_chzzk
            args = (STREAM_ID, buffer,
                    os.environ.get("NID_AUT", "P4CODW75olvWAD7LUrO1HD9xFKBaDvAFhIHXZgmUlN3qb7URIwTteFCQaqVH1"),
                    os.environ.get("NID_SES", "AAABjXmr4p2vBWn/thkI3kgsbQZuUM24jLnABd8iFgECAD/+VhmpP4BErJwlEj+06I2RJR1q4GUXIqqK3g89ry6R4QPPB2gvb26Bz1CMPui4yHzWzapfyWm1L7roSlyEUQTQwHOWyQ+vNuFHDBkuqucgqCTn8DK4PtBYbeqDbZ6QlI68pSGBd84nvMjPvmJkMfZ97bvu+IfjrHe1moPI+m7Il1c5cVO/HcO66yKESeyz1ytv/xoUmykDLIlPsboFQCZQHWpjQwM7XnWlEdvdP0uct9PVHW/8M32YxvjeXxJjsWgYifnH9IXirXwWKNZg4bODD8EK0+QMOkbWNwzd+mkPn9I6ON1RhZFniHXZVCRxbSAdMcCTUlQtSqalKnxejhC63X1gO60ACw4SjeR9QKSNE7YU4Z8szavekl2v/46eN6ToVAr9GoUAYPkVWs/PQxVlZ0MZr8nQNDf/Jnv664gBRTnZxePt6UtOsc2Wy9cx4dTgYVhGeTWHE3uJyFYo1tpA/s6IUiTxZsiDOd/jmt2/yac="))
        else:  # stdin
            target, args = collect_stdin, (buffer,)
        threading.Thread(target=target, args=args, daemon=True).start()

        print(f"Ctrl+C 로 중단 — {ANALYZE_EVERY}초마다 최근 {cfg.window_sec:.0f}초 채팅 분석")
        try:
            while True:
                time.sleep(ANALYZE_EVERY)
                messages = buffer.recent()          # 최근 window_sec 구간
                if not messages:
                    print(f"[채팅] (최근 {cfg.window_sec:.0f}초 메시지 없음 → c_chat≈0) "
                          f"누적수신={buffer.total_received}")
                    continue
                h, c = chat.encode(messages)
                print(f"[채팅] 최근 {len(messages)}개(누적 {buffer.total_received}) | "
                      f"h.shape={tuple(h.shape)}  c_chat={c:.3f}")
                print(f"       현재 감정 상태 \u2192 {chat.last_state}")
        except KeyboardInterrupt:
            print("\n중단됨")

    else:  # demo
        kind = "" if DEMO_KIND == "empty" else DEMO_KIND
        messages = demo_messages(kind)
        h, c = chat.encode(messages)
        print(f"[데모:{DEMO_KIND}] h.shape={tuple(h.shape)}  c_chat={c:.3f}")
        print(f"       현재 감정 상태 \u2192 {chat.last_state}")
        print("\u203b Ko-SBERT 미설치면 해시임베딩+어휘규칙이라 값이 거칠게 나오는 게 정상")
