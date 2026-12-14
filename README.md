# TrueFeel

**개인·집단 신호 충돌에 강건한 신뢰도 기반 멀티모달 감정 인식**
*Confidence-weighted multimodal emotion recognition robust to personal–collective signal conflict*

라이브 스트리밍 시청 환경에서 **사용자의 표정·음성(개인 신호)** 과 **시청자 실시간 채팅(집단 신호)** 을 함께 분석해 사용자의 감정 상태를 추정합니다.
각 모달은 입력 품질에 근거한 **신뢰도**를 함께 내고, 융합 계층은 신뢰도에 비례해 가중 결합합니다. 또한 개인과 집단의 감정 차이(δ)를 따로 계산해 **"채팅창은 신나는데 본인은 아닌" 충돌 상황**을 명시적으로 탐지합니다.

> 경희대학교 소프트웨어융합학과 · 게임콘텐츠 캡스톤디자인 (26-2)
> 팀원: 김민지, 양희민

---

## 주요 기능

- **3개 모달 인코더** — 표정(웹캠), 음성(마이크), 채팅(치지직 / YouTube)
- **통일된 출력 규격** — 모든 인코더가 `(h[128], c∈[0,1], EmotionState)` 반환
- **설명 가능한 신뢰도** — 얼굴 검출률·선명도, 발화비율·SNR, 채팅량·일관성 기반
- **신뢰도 가중 융합** — 품질이 낮은 모달의 영향을 자동으로 축소 (학습 파라미터 없음)
- **개인·집단 충돌 탐지** — `δ = |v_personal − v_collective| ≥ 0.5` 이면 충돌
- **표정·음성 동시 수집** — 두 센서가 같은 5초 구간을 관찰
- **CSV 로깅** — 사이클마다 32개 지표를 한 행씩 누적 기록

---

## 시스템 구조

```
 ╔══════════ 개인 신호 ══════════╗        ╔═════ 집단 신호 ═════╗
 ║  📷 웹캠 5s     🎙 마이크 5s   ║        ║ 💬 치지직 / YouTube ║
 ║  (스레드 병렬, 동일 구간)      ║        ║  ChatBuffer (10s)   ║
 ║       │              │         ║        ║         │           ║
 ║  face_encoder   voice_encoder  ║        ║   chat_encoder      ║
 ║  DeepFace 7감정 eGeMAPS [T,88] ║        ║   Ko-SBERT [M,768]  ║
 ║  GRU+attn       GRU+attn       ║        ║   감정확률 [M,7]    ║
 ╚═══════╪══════════════╪═════════╝        ╚═════════╪═══════════╝
         │ (h, c, State)│                            │
         └──────────────┼────────────────────────────┘
                        ▼
 ┌────────────────────────────────────────────────────────────┐
 │ fusion.py — ConfidenceWeightedFusion                        │
 │  w_i = c_i / Σc_i                                           │
 │  e_t = Σ w_i·h_i ,  v = Σ w_i·v_i ,  a = Σ w_i·a_i          │
 │  c_t = 1 − Π(1 − c_i)          (noisy-OR)                   │
 │  δ   = |v_personal − v_collective|  → δ ≥ 0.5 ⚠ 충돌        │
 └──────────────────────────┬─────────────────────────────────┘
                            ▼
          콘솔 (감정 막대 · VA 평면)  +  truefeel_log.csv
```

---

## 모달별 상세

| 모달 | 입력 | 특징 추출 | 신뢰도 `c` |
|---|---|---|---|
| 표정 | 웹캠 5초, 5fps | DeepFace 7감정 확률 `[T,7]` → GRU(128) + attention pooling | `검출률 × (1 − H/log7)` |
| 음성 | 마이크 5초, 16kHz | openSMILE eGeMAPSv02 `[T,88]` → GRU(128) + attention, 규칙 기반 `AcousticEmotion` | `발화비율 × (0.5 + 0.5·SNR품질)` |
| 채팅 | 최근 10초 메시지 | Ko-SBERT `jhgan/ko-sroberta-multitask` 임베딩 + 감정 분류 | `min(1, M/15) × (1 − H/log7)` |

감정 라벨(7종): `angry, disgust, fear, happy, sad, surprise, neutral`
대표 감정의 valence·arousal은 Russell의 원형 모델(circumplex model) 좌표를 확률 가중합해 계산합니다.

---

## 파일 구성

```
TrueFeel/
├── face_encoder.py     # 표정 인코더 (DeepFace + GRU)
├── voice_encoder.py    # 음성 인코더 (eGeMAPS + VAD/SNR + AcousticEmotion)
├── chat_encoder.py     # 채팅 인코더 (Ko-SBERT, ChatBuffer, 실시간 수집기)
├── fusion.py           # 신뢰도 가중 융합 + 충돌 탐지 + 시각화
├── run_truefeel.py     # 통합 실행 스크립트 (demo / once / live, CSV 로깅)
└── README.md
```

---

## 설치

Python 3.9 이상을 권장합니다.

```bash
git clone https://github.com/<your-id>/TrueFeel.git
cd TrueFeel
pip install torch numpy pandas opencv-python deepface werkzeug \
            opensmile webrtcvad sounddevice \
            sentence-transformers pytchat chzzkpy
```

> - `opensmile`, `webrtcvad`가 없으면 음성 인코더는 RMS/ZCR 기반 폴백으로 동작합니다.
> - `sentence-transformers`가 없으면 채팅 인코더는 해시 임베딩 + 어휘 규칙 분류로 폴백합니다.
> - DeepFace 사용 시 `werkzeug`가 누락되면 오류가 나므로 함께 설치하세요.

---

## 실행

`run_truefeel.py` 상단의 설정값을 바꾼 뒤 실행합니다.

```python
MODE = "live"            # "demo" | "once" | "live"
CHAT_PLATFORM = "chzzk"  # "youtube" | "chzzk" | "stdin"
STREAM_ID = "채널ID_또는_영상ID"
CSV_PATH = "truefeel_log.csv"
```

| 모드 | 설명 |
|---|---|
| `demo` | 장치 없이 가짜 입력으로 전체 파이프라인 1회 실행 |
| `once` | 웹캠 + 마이크 실제 수집, 채팅은 데모 데이터로 1회 |
| `live` | 실시간 채팅을 백그라운드로 수집하며 5초 주기로 반복 |

```bash
python run_truefeel.py
```

### 치지직 채팅 수집

치지직 채팅은 네이버 로그인 쿠키가 필요합니다. 코드에 직접 적지 말고 **환경변수로** 넘기세요.

```bash
export NID_AUT="..."
export NID_SES="..."
```

> ⚠️ 쿠키 값은 계정 인증 정보입니다. 절대 커밋하지 마세요.

### 인코더 단독 테스트

```bash
python voice_encoder.py --record 3   # 3초 녹음 후 음성 인코더 결과 출력
```

---

## 출력 예시

```
  [동시수집] 웹캠 5s + 마이크 5s 병렬 시작...
  [표정] c_face=0.279  <EmotionState fear (a=+0.37, v=-0.40) | fear:0.37, sad:0.33 ...>
  [채팅] c_chat=0.383  <EmotionState neutral (a=+0.07, v=+0.06) | neutral:0.89 ...>
  ⇒ 통합 감정 c_t=0.57 v=-0.14 a=+0.21 | δ=0.43 | w[voice:0.05, face:0.40, chat:0.55]
통합 감정: 무표정😐 (51%)
  무표정😐     51.4% ██████████
  두려움😨     15.9% ███
  슬픔😢      13.7% ███
```

### CSV 컬럼 (1 사이클 = 1 행)

| 그룹 | 컬럼 |
|---|---|
| 기본 | `timestamp`, `cycle` |
| 모달별 | `{voice,face,chat}_conf`, `_top`, `_valence`, `_arousal` |
| 융합 | `c_t`, `valence`, `arousal`, `delta`, `conflict`, `v_personal`, `v_collective`, `w_voice`, `w_face`, `w_chat`, `fused_top` |
| 감정 분포 | `p_happy`, `p_sad`, `p_angry`, `p_surprise`, `p_fear`, `p_disgust`, `p_neutral` |

---

## 실험 결과 요약

| 지표 | 1차 (11/16, 30사이클) | 2차 (12/01, 353사이클) |
|---|---|---|
| 평균 신뢰도 voice / face / chat | 0.003 / 0.220 / 0.088 | 0.004 / 0.133 / 0.219 |
| 평균 가중치 voice / face / chat | 0.01 / 0.65 / 0.34 | 0.01 / 0.31 / 0.68 |
| 충돌 비율 | 37% (11회) | 45% (159회) |
| 충돌 중 "개인 부정 ↔ 집단 긍정" | 11 / 11 | 150 / 159 (반대 방향 0회) |
| 평균 δ (충돌 / 비충돌) | 0.705 / 0.367 | 0.652 / 0.312 |

- 입력 품질에 따라 융합 가중치가 표정 중심(1차) ↔ 채팅 중심(2차)으로 **자동 재분배**되었습니다.
- 두 실험 모두 충돌은 거의 전부 **"본인 표정은 부정, 채팅은 긍정"** 방향으로 관찰되었습니다.

---

## 한계 및 향후 과제

- **음성 모달이 사실상 미작동** — 두 실험 모두 약 90% 이상의 사이클에서 `voice_conf = 0`. 음성 감정은 학습된 모델이 아닌 규칙 기반 추정(`AcousticEmotion`)이며, 사전학습 SER 모델(예: wav2vec2 기반)로 교체가 필요합니다.
- **GRU 임베딩 미학습** — 인코더의 GRU·attention은 학습되지 않은 상태로, 임베딩 `h`는 구조적 자리만 유지합니다.
- **표정 모델의 부정 편향 가능성** — 2차 실험에서 표정 대표 감정의 93%가 sad/angry. 충돌이 과대 집계되었을 수 있습니다.
- **정답 레이블 부재** — 감정 인식 정확도를 정량 평가하지 못했습니다.
- **감정 희석** — 가중평균으로 인해 통합 결과가 neutral로 수렴하는 경향. 충돌 시 개인 신호를 우선하는 융합 정책을 검토 중입니다.

---

## 참고문헌

1. Baltrušaitis, T., Ahuja, C., & Morency, L. P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE TPAMI*, 41(2), 423–443.
2. Eyben, F., et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Trans. Affective Computing*, 7(2), 190–202.
3. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP*, 3982–3992.
4. Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6), 1161–1178.
5. Serengil, S. I. *DeepFace: A lightweight face recognition and facial attribute analysis framework for Python.* https://github.com/serengil/deepface

---

## License

이 프로젝트의 소스 코드는 [MIT License](LICENSE)를 따릅니다.
Copyright (c) 2026 김민지, 양희민

### 외부 라이브러리 라이선스

이 저장소는 아래 라이브러리를 **포함하지 않고** 설치 의존성으로만 사용합니다. 각 라이브러리는 자체 라이선스를 따르며, 사용 시 해당 조건을 확인하세요.

| 라이브러리 | 용도 | 비고 |
|---|---|---|
| DeepFace | 표정 감정 분석 | 저장소 라이선스 확인 |
| openSMILE (`opensmile`) | eGeMAPS 음향 특징 | **상업적 이용 시 별도 라이선스 필요할 수 있음** |
| Sentence-Transformers / `jhgan/ko-sroberta-multitask` | 채팅 임베딩 | 모델 카드의 라이선스 확인 |
| PyTorch, webrtcvad, pytchat, chzzkpy 등 | 기타 | 각 저장소 확인 |

> 치지직·YouTube 채팅 수집은 각 플랫폼의 이용약관을 준수하는 범위에서 학습·연구 목적으로만 사용하세요.<!-- 사용할 라이선스를 정해 기입하세요 (예: MIT). 사용 라이브러리(DeepFace, openSMILE 등)의 라이선스 조건도 함께 확인하세요. -->
