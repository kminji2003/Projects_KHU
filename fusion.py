"""
TrueFeel — Confidence-Weighted Multimodal Fusion Layer (skeleton)
==================================================================
세 모달 인코더의 출력을 묶어 통합 감정을 산출한다.

입력 (각 모달에서):
    h_m  : torch.Tensor [D]   임베딩            (voice / face / chat, D=128)
    c_m  : float ∈ [0,1]      신뢰도
    EmotionState              대표감정 + (arousal a, valence v) + conf

출력:
    e_t  : torch.Tensor [D]   신뢰도 가중 통합 감정 임베딩
    c_t  : float ∈ [0,1]      전체 신뢰도
    va_t : (valence, arousal) 통합 감정의 VA 좌표
    δ_t  : float ≥ 0          개인(표정·음성) ↔ 집단(채팅) 불일치 지표
    FusionResult              위를 한데 담아 보기 좋게 출력

핵심 아이디어 (TrueFeel 가설 구현)
  P1 결측·저품질 강건성:
      e_t = Σ_m  w_m · h_m,      w_m = c_m / Σ c_m   (신뢰도 정규화 가중)
      → c 가 낮은 모달은 자동으로 발언권 축소. 모달이 통째로 빠져도(결측) 동작.
  P2 개인 vs 집단 충돌:
      v_personal  = 표정·음성 valence 의 신뢰도 가중 평균 (개인 신호)
      v_collective= 채팅 valence                          (집단 신호)
      δ_t = |v_personal - v_collective|
      → "내 표정은 웃는데 채팅은 싸늘" 같은 어긋남을 수치로 포착.

의존:  pip install torch numpy
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn


# 개인(personal) 신호 vs 집단(collective) 신호 구분
PERSONAL_MODALITIES = ("voice", "face")   # 나 한 사람
COLLECTIVE_MODALITIES = ("chat",)         # 시청자 집단

# 통합 감정 분포용 공통 7감정 라벨
CANON_EMOTIONS = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"]
EMOTION_KO = {"happy": "행복😄", "sad": "슬픔😢", "angry": "화남😠",
              "surprise": "놀람😲", "fear": "두려움😨", "disgust": "혐오🤢",
              "neutral": "무표정😐"}


@dataclass
class ModalityInput:
    """한 모달의 융합 입력 묶음."""
    name: str                       # "voice" | "face" | "chat"
    h: torch.Tensor                 # [D] 임베딩
    c: float                        # 신뢰도 ∈ [0,1]
    valence: float = 0.0            # EmotionState.valence
    arousal: float = 0.0            # EmotionState.arousal
    top: str = "neutral"            # 대표 감정
    probs: dict = None              # 감정별 확률 {label: p}

    @classmethod
    def from_state(cls, name: str, h: torch.Tensor, state) -> "ModalityInput":
        """인코더의 (h, EmotionState) 로부터 바로 생성."""
        return cls(name=name, h=h, c=float(state.conf),
                   valence=float(state.valence), arousal=float(state.arousal),
                   top=state.top, probs=dict(getattr(state, "probs", {}) or {}))


@dataclass
class FusionResult:
    e_t: torch.Tensor               # [D] 통합 임베딩
    c_t: float                      # 전체 신뢰도
    valence: float                  # 통합 valence
    arousal: float                  # 통합 arousal
    delta: float                    # δ_t  개인↔집단 불일치
    weights: Dict[str, float]       # 모달별 융합 가중치
    v_personal: float               # 개인 신호 valence
    v_collective: float             # 집단 신호 valence
    conflict: bool                  # δ_t 가 임계값 초과 여부
    fused_probs: dict = None        # 통합 감정 확률분포 {label: p}
    fused_top: str = "neutral"      # 통합 대표 감정

    def __repr__(self):
        w = ", ".join(f"{k}:{v:.2f}" for k, v in self.weights.items())
        flag = "  ⚠충돌" if self.conflict else ""
        return (f"<Fusion e_t(dim={tuple(self.e_t.shape)}) "
                f"c_t={self.c_t:.2f} v={self.valence:+.2f} a={self.arousal:+.2f} "
                f"| δ={self.delta:.2f}{flag} "
                f"| 개인v={self.v_personal:+.2f} 집단v={self.v_collective:+.2f} "
                f"| w[{w}]>")

    def emotion_bar(self) -> str:
        """통합 감정 분포를 막대그래프 문자열로."""
        if not self.fused_probs:
            return "통합 감정: (분포 없음 — 각 인코더가 probs 를 제공해야 함)"
        items = sorted(self.fused_probs.items(), key=lambda kv: -kv[1])
        lines = [f"통합 감정: {EMOTION_KO.get(self.fused_top, self.fused_top)} "
                 f"({items[0][1]*100:.0f}%)   c_t={self.c_t:.2f}"]
        for name, p in items:
            lines.append(f"  {EMOTION_KO.get(name, name):<7} {p*100:5.1f}% {'█'*int(round(p*20))}")
        return "\n".join(lines)

    def va_plane(self) -> str:
        """valence(가로)·arousal(세로) 평면에 통합 감정 위치(◉)를 표시."""
        W, H = 21, 9
        cx, cy = W // 2, H // 2
        px = max(0, min(W - 1, int(round(cx + self.valence * cx))))
        py = max(0, min(H - 1, int(round(cy - self.arousal * cy))))
        rows = []
        for y in range(H):
            row = ""
            for x in range(W):
                if x == px and y == py:   row += "◉"
                elif x == cx and y == cy: row += "+"
                elif x == cx:             row += "│"
                elif y == cy:             row += "─"
                else:                     row += " "
            rows.append(row)
        return "   ↑고각성 | 좌-부정  우+긍정 | ↓저각성\n" + "\n".join(rows)


# ──────────────────────────────────────────────────────────────────────────
# 1. 신뢰도 가중 융합 (학습 파라미터 없는 기본형)
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class FusionConfig:
    dim: int = 128
    conflict_threshold: float = 0.5   # δ_t 가 이 값을 넘으면 '충돌'로 표시
    min_total_conf: float = 1e-6      # 모든 c 가 0일 때 0나눗셈 방지
    # c_t(전체 신뢰도) 계산 방식: "mean"=평균, "max"=최댓값, "noisy_or"=1-Π(1-c)
    total_conf_mode: str = "noisy_or"


class ConfidenceWeightedFusion:
    """
    학습 없이 바로 쓰는 신뢰도 가중 융합.
    (나중에 학습형으로 바꾸려면 아래 AttentionFusion 모듈로 교체)
    """
    def __init__(self, cfg: Optional[FusionConfig] = None):
        self.cfg = cfg or FusionConfig()

    def __call__(self, mods: Dict[str, ModalityInput]) -> FusionResult:
        names = list(mods.keys())
        confs = np.array([max(0.0, mods[n].c) for n in names], dtype=np.float64)
        total = confs.sum()

        # ── P1: 신뢰도 정규화 가중 ──
        if total <= self.cfg.min_total_conf:
            # 모든 모달이 결측/무신뢰 → 균등 가중(사실상 판단 보류)
            w = np.full(len(names), 1.0 / max(1, len(names)))
        else:
            w = confs / total
        weights = {n: float(w[i]) for i, n in enumerate(names)}

        # 가중 임베딩
        D = self.cfg.dim
        e_t = torch.zeros(D)
        for i, n in enumerate(names):
            e_t = e_t + w[i] * mods[n].h
        e_t = e_t.float()

        # 가중 VA 좌표
        valence = float(sum(w[i] * mods[n].valence for i, n in enumerate(names)))
        arousal = float(sum(w[i] * mods[n].arousal for i, n in enumerate(names)))

        # ── 전체 신뢰도 c_t ──
        c_t = self._total_conf(confs)

        # ── P2: 개인 vs 집단 불일치 δ_t ──
        v_personal = self._group_valence(mods, PERSONAL_MODALITIES)
        v_collective = self._group_valence(mods, COLLECTIVE_MODALITIES)
        delta = abs(v_personal - v_collective)
        conflict = delta > self.cfg.conflict_threshold

        # ── 통합 감정 분포 (신뢰도 가중 평균) ──
        fused = {e: 0.0 for e in CANON_EMOTIONS}
        for i, n in enumerate(names):
            pr = mods[n].probs or {}
            for e in CANON_EMOTIONS:
                fused[e] += w[i] * float(pr.get(e, 0.0))
        s = sum(fused.values())
        fused = {e: v / s for e, v in fused.items()} if s > 0 else fused
        fused_top = max(fused, key=fused.get) if s > 0 else "neutral"

        return FusionResult(e_t=e_t, c_t=c_t, valence=valence, arousal=arousal,
                            delta=delta, weights=weights,
                            v_personal=v_personal, v_collective=v_collective,
                            conflict=conflict,
                            fused_probs=fused, fused_top=fused_top)

    def _total_conf(self, confs: np.ndarray) -> float:
        mode = self.cfg.total_conf_mode
        if len(confs) == 0:
            return 0.0
        if mode == "max":
            return float(confs.max())
        if mode == "noisy_or":                       # 하나라도 믿을 만하면 전체도 ↑
            return float(1.0 - np.prod(1.0 - np.clip(confs, 0, 1)))
        return float(confs.mean())                   # "mean"

    def _group_valence(self, mods: Dict[str, ModalityInput],
                       group: Tuple[str, ...]) -> float:
        """그룹 내 모달들의 신뢰도 가중 valence (없으면 0=중립)."""
        items = [mods[n] for n in group if n in mods]
        if not items:
            return 0.0
        wsum = sum(max(0.0, m.c) for m in items)
        if wsum <= 0:
            return float(np.mean([m.valence for m in items]))
        return float(sum(max(0.0, m.c) * m.valence for m in items) / wsum)


# ──────────────────────────────────────────────────────────────────────────
# 2. (선택) 학습형 attention 융합 — 나중에 교체용
# ──────────────────────────────────────────────────────────────────────────
class AttentionFusion(nn.Module):
    """
    신뢰도를 bias 로 주입한 modality attention.
      score_m = Wq·h_m + λ·logit(c_m)   →  softmax  →  e_t = Σ α_m h_m
    기본형(ConfidenceWeightedFusion)과 인터페이스는 다르니, 학습 단계에서 사용.
    """
    def __init__(self, cfg: Optional[FusionConfig] = None):
        super().__init__()
        self.cfg = cfg or FusionConfig()
        D = self.cfg.dim
        self.query = nn.Linear(D, D)
        self.key = nn.Linear(D, D)
        self.conf_gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, H: torch.Tensor, C: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        H : [B, M, D]  모달 임베딩 스택
        C : [B, M]     신뢰도
        return e_t [B, D], alpha [B, M]
        """
        q = self.query(H).mean(dim=1, keepdim=True)          # [B,1,D]
        k = self.key(H)                                      # [B,M,D]
        score = (q * k).sum(-1) / (H.shape[-1] ** 0.5)       # [B,M]
        logit_c = torch.logit(C.clamp(1e-4, 1 - 1e-4))       # 신뢰도 bias
        score = score + self.conf_gain * logit_c
        alpha = torch.softmax(score, dim=1)                  # [B,M]
        e_t = (alpha.unsqueeze(-1) * H).sum(dim=1)           # [B,D]
        return e_t, alpha


# ──────────────────────────────────────────────────────────────────────────
# 3. 데모:  세 모달의 (h, c, valence) 를 넣어 e_t·c_t·δ_t 확인
# ──────────────────────────────────────────────────────────────────────────
def _fake_state(valence: float, arousal: float, conf: float, top: str):
    """인코더 없이 EmotionState 흉내 (데모용)."""
    class _S:  pass
    s = _S(); s.valence = valence; s.arousal = arousal; s.conf = conf; s.top = top
    return s


if __name__ == "__main__":
    D = 128
    fusion = ConfidenceWeightedFusion(FusionConfig(dim=D, conflict_threshold=0.5))

    def make(name, v, a, c, top):
        h = torch.randn(D)
        return ModalityInput.from_state(name, h, _fake_state(v, a, c, top))

    print("── 시나리오 A: 세 모달 모두 긍정, 신뢰도 정상 ──")
    r = fusion({
        "voice": make("voice", +0.4, +0.3, 0.60, "happy"),
        "face":  make("face",  +0.6, +0.4, 0.70, "happy"),
        "chat":  make("chat",  +0.5, +0.4, 0.50, "happy"),
    })
    print(r)

    print("\n── 시나리오 B: 표정 결측(c≈0) → 음성·채팅이 주도 (P1) ──")
    r = fusion({
        "voice": make("voice", +0.3, +0.2, 0.55, "happy"),
        "face":  make("face",  -0.1, +0.0, 0.02, "neutral"),   # 얼굴 안 잡힘
        "chat":  make("chat",  +0.4, +0.3, 0.45, "happy"),
    })
    print(r)
    print("  → face 가중치가 거의 0으로 떨어지는지 확인")

    print("\n── 시나리오 C: 개인 vs 집단 충돌 (P2) ──")
    r = fusion({
        "voice": make("voice", +0.5, +0.3, 0.60, "happy"),     # 나는 즐거움
        "face":  make("face",  +0.6, +0.4, 0.65, "happy"),     # 표정도 웃음
        "chat":  make("chat",  -0.6, +0.5, 0.55, "angry"),     # 채팅은 분노
    })
    print(r)
    print("  → δ 가 임계값(0.5)을 넘어 ⚠충돌 로 표시되는지 확인")

    print("\n── 시나리오 D: 채팅 결측 → 집단 신호 없음, 개인만 ──")
    r = fusion({
        "voice": make("voice", +0.2, +0.1, 0.50, "happy"),
        "face":  make("face",  +0.3, +0.2, 0.55, "happy"),
        "chat":  make("chat",   0.0,  0.0, 0.00, "neutral"),   # 채팅 없음
    })
    print(r)
    print("  → 집단v=0, δ 는 개인 valence 크기만큼만")
