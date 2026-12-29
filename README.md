# Manty Creator Studio

여행 유튜버를 위한 macOS 제작 도구 모음 (구 MantyBlur). 모든 영상·음성 분석은 로컬(Apple Silicon, MPS)에서 수행하며 영상·얼굴·음성 정보를 외부로 전송하지 않는다.

| 도구 (⌘1–⌘5) | 상태 |
|---|---|
| **모자이크** — Meta SAM 2.1로 지정한 인물만 추적해 모자이크/블러, 렌더 또는 다빈치용 매트 | 사용 가능 |
| **오디오** — 배경음악 제거·음성 강조: 소리를 바꾼 새 영상(.mov, 영상은 그대로 복사) 또는 WAV. 고급: 음성·현장음·음악 WAV 3개 분리(BandIt) | 사용 가능 |
| **자막** — 분리한 음성을 로컬 음성 인식으로 받아써 SRT | 2단계 예정 |
| **프롬프터** — MantyCue의 Mac 기능(대본 프롬프터 + 4K 녹화) | 3단계 예정 |
| **동선 지도** — 여행 경로 애니메이션 지도 영상(MapKit, 로컬 렌더) | 4단계 예정 |

저장소·엔진 패키지 이름(`mantyblur`, `mantyblur_engine`)과 캐시 경로(`~/Library/Caches/MantyBlur`, `~/.cache/mantyblur`)는 기존 분석 결과를 그대로 쓰기 위해 아직 바꾸지 않았다.

- 도구 구성·단계 계획: [docs/creator-studio-plan.md](docs/creator-studio-plan.md)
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

# (오디오 분리용) BandIt Plus 음성/음악/효과음 분리 모델, 149 MB — 엔진이 SHA-256을 검사한다
curl -fLo bandit_plus_dnr_sdr_11.47.chpt \
  https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.3/model_bandit_plus_dnr_sdr_11.47.chpt
shasum -a 256 bandit_plus_dnr_sdr_11.47.chpt
# c48284779f7d1258a6527d3aaa18a532d45c1f506e2dcc25d5ab179a8c5e2573
```

## 앱 빌드·설치

```bash
make install        # 엔진 내장 앱을 만들어 "/Applications/Manty Creator Studio.app" 에 설치 (약 0.9 GB)
make run            # 설치된 앱 실행
make help           # 전체 타깃 (app, package, uninstall, test, clean …)
```

- `make package` / `make install`: 독립 실행형 Python + torch·SAM2·엔진 코드를 `Contents/Resources/engine/`에 넣는다(`uv.lock`과 같은 버전). 저장소가 없어도 동작한다. `INSTALL_DIR=~/Applications make install`로 설치 위치 변경.
- `make app`: 개발용. 번들에 이 저장소의 `engine/` 경로를 기록하므로 엔진 코드를 고치면 재빌드 없이 반영된다.
- 번들에 들어가지 않는 것: **ffmpeg/ffprobe**(Homebrew)와 **모델 가중치**(`~/.cache/mantyblur/checkpoints/`). `make check`가 빠진 것을 알려준다.
- Xcode: `xed app`으로 `Package.swift`를 열고 ⌘R. Debug 빌드는 소스 위치 기준으로 `engine/`을 찾는다.

1. **영상 열기**(또는 창에 끌어다 놓기). 첫 실행 시 분석 프레임을 만든다(4K60 168초 ≈ 30초). 캐시: `~/Library/Caches/MantyBlur/projects/`.
2. (선택) **사용 구간**: 편집에 쓸 부분만 지정하면 추적·확인 시간이 줄어든다. 시작 프레임에서 **I**, 끝 프레임에서 **O**(또는 하단 `[` `]` 버튼, ⓧ = 해제). 새 인물의 추적 범위·보정 범위·확인 필요/못 찾음/미분석 검사가 이 구간 안으로 제한되고, 출력은 원본 전체 길이를 유지하되 구간 밖에는 효과를 넣지 않는다(매트는 검정).
3. 타임라인 아래 **인물 추가** → 화면에서 가릴 사람 지정
   - 노란 점선 = Apple Vision이 찾은 얼굴. 클릭하면 그 얼굴로 지정(박스 25% 확장 + 턱·이마 점).
   - 드래그 = 박스, 클릭 = 포함 점, **⌥클릭 = 제외 점**(옆 사람이 같이 잡힐 때).
   - 색칠된 미리보기 마스크가 **얼굴 전체(안경·머리 포함)** 를 덮는지 확인한 뒤 **이 마스크로 추적**(Return).
4. 타임라인(뷰어 아래, 인물마다 한 트랙, 빨간 선 = 현재 위치, 클릭으로 이동): 색 = 찾음(가림, 검증됨), **노랑 = 확인 필요**(다른 사람으로 바뀌었을 수 있음), **진회색 = 못 찾음(가려지지 않음)**, 빗금 = 미분석. 노란 구간 안에서는 화면 위 막대로 **맞음 / 다른 사람 → 제외 / 보정…** 을 고른다("다음 확인 필요 구간"으로 차례로 이동).
5. 잘못 따라간 구간/놓친 구간은 그 프레임에서 인물의 **보정** → 다시 지정 → **이 구간 재분석**. 기본 범위는 현재 프레임이 속한 구간만이라 다른 구간의 정상 결과는 건드리지 않는다.
6. 출력 (확인 필요·못 찾음·미분석 구간이 사용 구간 안에 있으면 먼저 확인을 받는다. 원본 경로는 선택 불가):
   - **렌더…** → 모자이크/블러를 입힌 영상. `.mov` 권장(타임코드·GoPro 텔레메트리 유지). 원본과 같은 길이·타임코드라 편집 프로그램에서 원본 클립 대신 교체할 수 있다.
   - **매트 내보내기…** → 가릴 영역만 흑백(흰색 = 가림, 회색 = 부드러운 가장자리) ProRes 422 `.mov`. 원본과 같은 해상도·회전·프레임 수·타임코드. 다빈치에서 원본 클립의 매트로 붙이고 그 매트를 키로 쓰는 노드에 모자이크/블러를 걸면 원본을 재인코딩하지 않고 강도를 다빈치에서 조절할 수 있다. 4K 5,654프레임 ≈ 40초, 0.5 GB(실측). 원본에서는 타임코드만 가져오고 위치·GoPro 텔레메트리(GPS)는 넣지 않는다. 가변 프레임레이트(VFR) 영상은 프레임이 어긋날 수 있어 매트를 거부한다(렌더는 가능).
   - 확인 창에서 "그래도 진행"은 그 창에 보인 구간 목록만 승인한다. 이후 사용 구간이나 추적 결과가 바뀌면 엔진이 거부하고 앱이 다시 묻는다.
7. **오디오 도구**(인물 추적 불필요)는 다빈치 Fairlight처럼 위에 영상, 아래에 원본·음성·현장음·음악 트랙(파형, M 음소거, S 솔로, 페이더)이 있다. 처음 한 번 **소리 분석**(실시간의 약 4배)을 하면 결과를 `~/Library/Caches/MantyBlur/projects/_sound/`에 저장해 두고 다음부터 바로 불러온다. 스페이스로 재생하면 영상과 함께 섞은 소리가 나오고 페이더·M·S를 바꾸면 바로 들리며, "원본/바꾼 소리"로 비교한다(S는 듣기 전용). 마음에 들면 **소리 바꾼 영상 내보내기…** → 저장 위치를 고르면 `<클립>_음악제거.mov`를 만든다. 영상 스트림은 재인코딩 없이 복사하고 소리만 24-bit PCM으로 바꾸며, 길이·타임코드·GoPro 텔레메트리는 원본과 같아 다빈치에서 원본 대신 그대로 쓴다. 사용 구간이 있으면 그 구간(±0.5초)만 바꾸고 나머지는 원래 소리. 오디오 파일(m4a·wav 등)을 열었으면 결과는 WAV. 188초 4K 클립 ≈ 41초(실시간의 4.6배, M5 Pro 실측). 음량이 넘쳐 잘린 부분이 많으면 경고한다.
8. (고급) **오디오 분리 내보내기…** (인물 추적 없이도 가능) → 폴더를 고르면 `<클립>_speech.wav`(음성) · `_effects.wav`(현장음) · `_music.wav`(음악) 3개를 만든다. 로컬 AI(BandIt Plus, MPS)로 실시간의 약 4배 속도(188초 클립 ≈ 44초, M5 Pro 실측).
   - 32-bit float WAV, 원본과 같은 샘플레이트·샘플 수, **BWF 타임코드**(원본 시작 타임코드) 기록 → 다빈치에서 원본 클립과 함께 선택해 **오디오 자동 싱크 → 타임코드 기준**으로 붙인 뒤 Fairlight에서 음악 트랙을 끄고 음성·현장음 크기를 조절한다. 원본에서는 타임코드만 가져온다(GPS 등 미포함).
   - 사용 구간이 있으면 그 구간과 앞뒤 0.5초만 분리하고 나머지는 무음.
   - 음악 분리는 완벽하지 않다(정답 있는 혼합에서 음악 27~31 dB 감소, `docs/audio-separation-poc.md`). YouTube 저작권 검사 통과를 보장하지 않으며, 음악이 없는 클립에서도 현장음 일부가 음악 트랙으로 갈 수 있으니 끄기 전에 들어 볼 것.
9. **결과 재생**(뷰어 위 전환): 결과 영상 재생, **원본과 비교**(같은 시점 전환), **이 지점 보정하기**(편집 화면 같은 프레임으로 이동).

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
make test                                          # 아래 두 가지를 함께 실행
cd engine && .venv/bin/python -m pytest -q        # 엔진 + JSON-lines 서버 프로토콜
cd app && swift test                               # 앱 로직 + 실제 엔진과의 통합 (SAM 모델 불필요)
# 실제 영상·SAM 모델로 앱 전체 흐름(얼굴 선택→미리보기→추적→렌더) + 화면 스냅샷:
MANTYBLUR_E2E_VIDEO=~/Movies/clip.MOV MANTYBLUR_E2E_FRAME=300 swift test --filter EndToEndTests
#   스냅샷: $TMPDIR/mantyblur-e2e/*.png  (환경변수 없으면 이 테스트는 skip)
# 오디오 분리·소리 바꾸기(testAudioStemExport, testRemixVideo; 실제 BandIt 모델): MANTYBLUR_E2E_VIDEO + MANTYBLUR_E2E_REVIEW_PROJECTS(+ MANTYBLUR_E2E_RANGE=lo-hi)
#   swift test --filter EndToEndTests/testAudioStemExport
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

### 2026-12-29 — feature/davinci-timeline-import
- 작업 순서 UX: 툴바를 ① 촬영(프롬프터) · ② 편집 전(소리 정리) · ③ 편집 후(타임라인·모자이크·자막·동선 지도)로 묶고, 첫 화면을 단계별 진행 상태와 다빈치 넘김 안내가 있는 "작업 순서" 홈으로 변경 (⌘0 홈, ⌘1–⌘6 도구).
- 다빈치 타임라인 가져오기 (도구 메뉴 → 타임라인 가져오기…, ⇧⌘I): 다빈치에서 File > Export > Timeline으로 저장한 .otio(권장)·.fcpxml을 읽어 트랙·클립을 편집 위치 그대로 보여 줌. 클립을 모자이크/소리로 열면 편집에서 쓴 부분(디졸브 여유 포함)이 사용 구간이 됨. 마지막 타임라인은 다음 실행 때 다시 열림.
- 엔진 `import_timeline` 명령 (`timeline_import.py`): OTIO(트랜지션·갭·트림 없는 클립), FCPXML(타임코드 시작 보정, 갭·연결 클립·레인·싱크 클립·보조 스토리라인, 오디오 전용 에셋). 컴파운드·멀티캠 클립은 경고로 표시.
- 한계: 컴파운드/멀티캠 안의 클립, 실제 다빈치 21 내보내기 파일로의 검증은 아직(샘플·스펙 기준 테스트).

### 2026-12-29 — feature/creator-studio-shell
- **모자이크 화면도 편집기 배치로**: 가운데 뷰어(선택·검토/결과 재생), 오른쪽 인스펙터(영상 정보·추적 모델·효과·렌더/매트), 아래 트랜스포트와 인물별 트랙(눈금자, 가림/못 찾음/확인 필요/미분석 색, 사용 구간 음영, 빨간 재생 헤드, 클릭 탐색, 인물별 "다음 확인할 곳"·보정·삭제, 트랙 아래 "인물 추가"). 왼쪽 사이드바는 없앰.
- **오디오 편집 화면(다빈치 Fairlight 방식)**: 영상 뷰어 + 원본·음성·현장음·음악 트랙(파형, M/S, 페이더), 재생 헤드·클릭 탐색·사용 구간 음영, 스페이스 재생, 원본/바꾼 소리 비교. 엔진 `analyze_audio`가 파일 전체를 한 번 분리해 캐시(`_sound/`, 파일 경로·크기·수정 시각 기준)하고 앱이 AVAudioEngine으로 실시간 믹스(영상은 같은 호스트 시각에 맞춰 재생). 분석해 둔 파일은 내보낼 때 다시 분리하지 않고 섞기만 함.
- **소리 바꾼 영상 만들기**(오디오 도구의 기본 기능): 엔진 `remix` 명령. BandIt으로 분리한 음성·현장음·음악을 슬라이더 음량(끄기 가능)으로 다시 섞어 새 .mov에 넣음(영상·타임코드·텔레메트리 복사, 사용 구간 밖은 원래 소리, 경계 20 ms 크로스페이드, 클리핑 경고). 원본 덮어쓰기는 거부. WAV 3개 분리는 "고급"으로 이동.
- **열린 파일 하나 공유**: 모자이크·오디오·자막은 열어 둔 영상 또는 오디오 파일 하나로 작업(⌘O·끌어다 놓기·Finder에서 오디오 파일도 열림, 엔진 `probe`), 오디오 파일이면 모자이크는 "영상 파일에서만" 안내. 툴바를 [모자이크·오디오·자막]과 [프롬프터·동선 지도] 두 그룹으로 나누고 열린 파일 이름 표시. 창을 하나로 고정.
- **이름 변경**: MantyBlur → **Manty Creator Studio** (`Manty Creator Studio.app`, 번들 ID `dev.manty.creatorstudio`, Swift 모듈 `MantyCreatorStudio`).
- **통합 셸**: 창 툴바의 도구 전환(모자이크·오디오·자막·프롬프터·동선 지도, 도구 메뉴 ⌘1–⌘5). 모자이크는 기존 화면, 오디오는 별도 화면(열린 영상, 분리 내보내기, 출력 파일 설명, 다빈치 순서)으로 분리. 자막·프롬프터·동선 지도는 "아직 만들지 않은 도구"와 예정 기능만 표시. 영상을 끌어다 놓으면 클립 도구가 아닐 때 모자이크로 전환. 엔진 로그는 모든 클립 도구에서 공유.
- **알려진 제한**: 이전 이름으로 설치한 `/Applications/MantyBlur.app`은 자동으로 지우지 않음. 내부 이름·캐시 경로는 유지.

### 2026-12-29 — 패키징 (feature/audio-stem-export)
- **`Makefile`**(루트): `install`(엔진 내장 앱 → `/Applications`), `package`, `app`(개발용), `run`, `uninstall`, `check`, `test`, `clean`, `icon`.
- **엔진 내장 번들**: `app/scripts/build_app.sh --embed`가 uv의 python-build-standalone 인터프리터와 잠금 파일 버전의 패키지, 미리 컴파일한 얼굴 검출기(`bin/detect_faces`)를 `Contents/Resources/engine/`에 넣고 바이트코드를 미리 만든다(실행 중 번들에 쓰지 않음, 서명 유지). 약 0.9 GB, 빌드 약 30초(uv 캐시 사용 시).
- **앱**: 번들 안 엔진을 자동으로 찾음, Xcode 실행 시 소스 위치 기준으로 `engine/` 탐색, Xcode의 Metal API 검증 환경 변수를 엔진에 넘기지 않음(MPS attention이 SIGABRT로 죽던 문제), 엔진 로그에 시각·작업 시작·실패·엔진 종료 코드 기록 및 긴 줄 줄바꿈.
- **알려진 제한**: ad-hoc 서명만 해서 이 Mac 전용(다른 Mac 배포에는 Developer ID 서명·공증 필요), ffmpeg와 모델 가중치는 별도 설치.

### 2026-12-28 — feature/audio-stem-export
- **오디오 분리 내보내기**: 클립 소리를 음성·현장음·음악 WAV 3개로 분리(BandIt Plus DnR, 로컬 MPS, 실시간의 약 4배). 원본과 같은 샘플레이트·길이, BWF 타임코드 기록으로 다빈치 무료판에서 타임코드 싱크 후 음악 끄기·음성 강조. 사용 구간(±0.5초)만 분리, 나머지는 무음. 인물 추적 불필요.
- **엔진**: `export_audio` 명령(`out_dir`, `base`, `overwrite`, 오류 코드 `exists`/`no_audio`/`model_missing`/`range_changed`), 스트리밍 overlap-add(메모리 일정), 부분 파일은 실패·취소 시 삭제. BandIt 추론 코드를 `mantyblur_engine/bandit/`에 포함(Apache-2.0/MIT 고지 유지, torchaudio·librosa 의존 제거, 원본 구현과 출력 비트 단위 일치 확인). 체크포인트는 SHA-256 검사, `weights_only` 로드.
- **앱**: 사이드바 "오디오" 섹션, 폴더 선택, 덮어쓰기 확인, 완료 시 평균 음량·다빈치 안내, 진행률을 "실시간의 N배"로 표시.
- **알려진 제한**: 음악 잔여(27~31 dB 감소)·현장음 일부가 음악으로 분류될 수 있음, 노래(가사)·공연 현장 미평가, 노이즈 제거(DeepFilterNet 등)·음성 강조 믹스 자동 출력은 후속. 모델 가중치 학습 데이터 라이선스는 배포 전 확인 필요. 다빈치의 BWF 타임코드 싱크는 실제 다빈치에서 미검증.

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
