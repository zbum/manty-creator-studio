# MantyBlur

AI 기반 영상 자동 모자이크 macOS 앱. Meta **SAM 2.1**로 사용자가 지정한 특정 인물만 추적해 모자이크/블러를 적용한다. 모든 분석은 로컬(Apple Silicon, MPS)에서 수행하며 영상·얼굴 정보를 외부로 전송하지 않는다.

현재 단계: **Phase 1 — 기술 검증** (`engine/` Python PoC) + 검증용 **테스트 앱**(`app/`, SwiftUI). 정식 앱 UI는 Phase 2에서 다듬는다.

- 아키텍처: [docs/architecture.md](docs/architecture.md)
- 단계별 계획: [docs/roadmap.md](docs/roadmap.md)
- Phase 1 검증 결과: [docs/phase1-report.md](docs/phase1-report.md)
- 라이선스 검토: [docs/licensing.md](docs/licensing.md)

## 요구 환경
- macOS, Apple Silicon (M4/M5에서 검증)
- [uv](https://docs.astral.sh/uv/), Python 3.12 (uv가 설치)
- `ffmpeg`/`ffprobe` (개발용: `brew install ffmpeg`, VideoToolbox 활성 빌드)

## 엔진 설치

```bash
cd engine
SAM2_BUILD_CUDA=0 uv sync --group dev

# SAM 2.1 체크포인트 (Meta 공식 URL)
mkdir -p ~/.cache/mantyblur/checkpoints && cd ~/.cache/mantyblur/checkpoints
for m in tiny small base_plus large; do
  curl -fLO https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_$m.pt
done
```

## 테스트 앱 (사람 지정 → 추적 → 렌더 → 결과 확인)

```bash
app/scripts/build_app.sh            # → app/build/MantyBlur.app (엔진 경로가 번들에 기록됨)
open app/build/MantyBlur.app        # 또는: open -a "$PWD/app/build/MantyBlur.app" ~/Movies/clip.MOV
```

1. **영상 열기**(또는 창에 끌어다 놓기). 첫 실행 시 분석 프레임을 만든다(4K60 168초 ≈ 30초). 캐시: `~/Library/Caches/MantyBlur/projects/`.
2. (선택) **사용 구간**: 편집에 쓸 부분만 지정하면 추적·확인 시간이 줄어든다. 시작 프레임에서 **I**, 끝 프레임에서 **O**(또는 하단 `[` `]` 버튼, ⓧ = 해제). 새 인물의 추적 범위·보정 범위·확인 필요/못 찾음/미분석 검사가 이 구간 안으로 제한되고, 출력은 원본 전체 길이를 유지하되 구간 밖에는 효과를 넣지 않는다(매트는 검정).
3. **인물 추가** → 화면에서 가릴 사람 지정
   - 노란 점선 = Apple Vision이 찾은 얼굴. 클릭하면 그 얼굴로 지정(박스 25% 확장 + 턱·이마 점).
   - 드래그 = 박스, 클릭 = 포함 점, **⌥클릭 = 제외 점**(옆 사람이 같이 잡힐 때).
   - 색칠된 미리보기 마스크가 **얼굴 전체(안경·머리 포함)** 를 덮는지 확인한 뒤 **이 마스크로 추적**(Return).
4. 타임라인: 색 = 찾음(가림, 검증됨), **노랑 = 확인 필요**(다른 사람으로 바뀌었을 수 있음), **진회색 = 못 찾음(가려지지 않음)**, 빗금 = 미분석. 노란 구간 안에서는 화면 위 막대로 **맞음 / 다른 사람 → 제외 / 보정…** 을 고른다("다음 확인 필요 구간"으로 차례로 이동).
5. 잘못 따라간 구간/놓친 구간은 그 프레임에서 인물의 **보정** → 다시 지정 → **이 구간 재분석**. 기본 범위는 현재 프레임이 속한 구간만이라 다른 구간의 정상 결과는 건드리지 않는다.
6. 출력 (확인 필요·못 찾음·미분석 구간이 사용 구간 안에 있으면 먼저 확인을 받는다. 원본 경로는 선택 불가):
   - **렌더…** → 모자이크/블러를 입힌 영상. `.mov` 권장(타임코드·GoPro 텔레메트리 유지). 원본과 같은 길이·타임코드라 편집 프로그램에서 원본 클립 대신 교체할 수 있다.
   - **매트 내보내기…** → 가릴 영역만 흑백(흰색 = 가림, 회색 = 부드러운 가장자리) ProRes 422 `.mov`. 원본과 같은 해상도·회전·프레임 수·타임코드. 다빈치에서 원본 클립의 매트로 붙이고 그 매트를 키로 쓰는 노드에 모자이크/블러를 걸면 원본을 재인코딩하지 않고 강도를 다빈치에서 조절할 수 있다. 4K 5,654프레임 ≈ 40초, 0.5 GB(실측). 원본에서는 타임코드만 가져오고 위치·GoPro 텔레메트리(GPS)는 넣지 않는다. 가변 프레임레이트(VFR) 영상은 프레임이 어긋날 수 있어 매트를 거부한다(렌더는 가능).
   - 확인 창에서 "그래도 진행"은 그 창에 보인 구간 목록만 승인한다. 이후 사용 구간이나 추적 결과가 바뀌면 엔진이 거부하고 앱이 다시 묻는다.
7. **결과 재생**: 결과 영상 재생, **원본과 비교**(같은 시점 전환), **이 지점 보정하기**(편집 화면 같은 프레임으로 이동).

엔진은 앱이 자식 프로세스로 띄우는 `engine/.venv/bin/python -m mantyblur_engine.server`(stdin/stdout JSON-lines, 네트워크 없음)이다.

## PoC 사용법

좌표는 모두 **원본 영상 픽셀** 기준.

```bash
cd engine
export TQDM_DISABLE=1
W=~/.cache/mantyblur/work/myclip

# 1) 분석용 프레임 생성 (긴 변 1024px JPEG 캐시)
.venv/bin/mantyblur-poc prepare --video ~/Movies/clip.mov --work $W

# 2) 120번째 프레임에서 얼굴 박스로 객체 1 지정 → 앞/뒤로 추적
.venv/bin/mantyblur-poc track --work $W --frame 120 --obj 1 --box 1500,120,1780,420 --model small
#    점 프롬프트: --point X,Y (양성) --neg X,Y (음성), 구간 제한: --range 0,899
#    출력의 lost_ranges = 객체를 놓친 구간 → 그 구간의 프레임에서 다시 track 실행(덮어씀)

# 3) 추적 결과 확인용 컨택트 시트
.venv/bin/mantyblur-poc sheet --work $W --out /tmp/sheet.jpg

# 4) 렌더 (기본: 마스크 기반 모자이크, HEVC VideoToolbox, 원본 오디오 copy)
.venv/bin/mantyblur-poc render --work $W --out ~/Movies/clip_blurred.mov \
    --effect mosaic --region mask --block 48 --expand 0.12 --feather 12 --codec hevc
```

## 벤치마크 (다른 Mac에서 측정할 때)

```bash
engine/scripts/bench_matrix.sh ~/Movies/clip.MOV          # 약 15분, 결과: docs/benchmarks/
QUICK=1 engine/scripts/bench_matrix.sh ~/Movies/clip.MOV  # fp16 4개 모델만
```
실행 후 `~/.cache/mantyblur/work/<영상이름>/sheet_small_fp16.jpg`로 추적 결과를 눈으로 확인한다.

## 테스트

```bash
cd engine && .venv/bin/python -m pytest -q        # 엔진 + JSON-lines 서버 프로토콜
cd app && swift test                               # 앱 로직 + 실제 엔진과의 통합 (SAM 모델 불필요)
# 실제 영상·SAM 모델로 앱 전체 흐름(얼굴 선택→미리보기→추적→렌더) + 화면 스냅샷:
MANTYBLUR_E2E_VIDEO=~/Movies/clip.MOV MANTYBLUR_E2E_FRAME=300 swift test --filter EndToEndTests
#   스냅샷: $TMPDIR/mantyblur-e2e/*.png  (환경변수 없으면 이 테스트는 skip)
```

## 진단/벤치마크 스크립트 (`engine/scripts/`)
| 스크립트 | 용도 |
|---|---|
| `bench_matrix.sh VIDEO` | 영상 하나로 모델 크기 × 정밀도 × 장치 추적 벤치마크 → `docs/benchmarks/*.jsonl`. 프롬프트는 Apple Vision으로 찾은 가장 큰 얼굴(직접 지정: `FRAME=… BOX=x0,y0,x1,y1`), `BENCH_FRAMES=300`, `QUICK=1`(fp16만) |
| `detect_faces.swift` | Apple Vision 얼굴 검출(온디바이스). `mantyblur-poc suggest`가 자동 컴파일해 사용 |
| `bench_precision.py` | fp32/fp16/bf16 속도 및 마스크 IoU 비교 |
| `bench_components.py` | 이미지 인코더/메모리 어텐션 단독 시간 |
| `bench_multi.py` | 동시 추적 객체 수에 따른 처리량 |
| `compare_masks.py` | 두 추적 결과 간 프레임별 IoU |
| `profile_track.py` | 추적 루프 cProfile |

## Changelog

### 2026-12-28 — feature/app-icon
- **앱 아이콘**: MantyCue와 같은 어두운 라운드 타일 위에 모자이크 처리된 얼굴, 노란 추적 브래킷, 빨간 점. `app/scripts/make-icon.sh`로 `app/Resources/AppIcon.icns` 재생성, `build_app.sh`가 번들에 포함(`CFBundleIconFile`).

### 2026-12-28 — feature/phase1-sam2-poc
- **Phase 1 엔진 (Python, SAM 2.1 on MPS)**: 청크 단위 양방향 추적(참조 프레임 조건부, 경계 신뢰도 필터), fp16 autocast, 모자이크/블러/타원/사각형 효과(YUV 직접 처리, 빈틈 메우기), 오디오·색 태그·타임코드·GoPro 텔레메트리 유지 렌더, 회전 영상 처리. 측정 결과는 `docs/phase1-report.md`.
- **엔진 서버**: stdin/stdout JSON-lines (`open`/`preview`/`track`/`review`/`set_range`/`render`/`export_matte`/`overlay`/`faces`/`status`…), 진행률·취소, 원자적 파일 쓰기, 네트워크 없음.
- **테스트 앱 (SwiftUI, macOS 14+)**: 얼굴 클릭/박스/점으로 사람 지정 → 미리보기 → 추적, 구간 보정, 결과 재생·원본 비교, ETA 진행 표시.
- **추적 대상 바뀜 검토**: 놓쳤다 다시 잡힘·마스크 급변 지점으로 구간을 나눠 프롬프트가 없는 구간은 "확인 필요"(노랑)로 표시, 맞음/제외/보정. 확인 안 한 구간·못 찾음·미분석 구간은 출력 전에 정확한 목록으로 확인받고 엔진이 재검증.
- **사용 구간 (I/O)**: 추적·검토·출력 검사를 편집에 쓸 부분으로 한정. 출력은 원본 전체 길이 유지.
- **매트 내보내기**: 다빈치용 흑백 ProRes 422 매트(원본과 같은 해상도·회전·프레임 수·타임코드, 타임코드 외 메타데이터·GPS 미포함). VFR 영상은 거부.
- **의존성/빌드**: `engine/` uv 프로젝트(torch, sam2, opencv, numpy≥2.0), Homebrew ffmpeg, 앱은 `app/scripts/build_app.sh`(SPM, ad-hoc 서명).
- **알려진 제한**: 마스크가 서서히 다른 대상으로 옮겨가는 경우는 감지 못 함, 매트의 HDR 색관리 영향은 다빈치에서 미검증, 패키징(엔진 번들링) 미구현. 후속 후보: SAMURAI/DAM4SAM 비교, 얼굴 노출 검사, 손 제외(주 덩어리) 옵션, 다빈치 OFX 플러그인(무료판 동작 확인 후).
