# 모자이크 엔진 아키텍처 (구 MantyBlur, 제안)

> 2026-12-29: 앱 이름이 **Manty Creator Studio**로 바뀌었다(Swift 모듈 `app/Sources/MantyCreatorStudio`). 이 문서의 모자이크 엔진 구조는 그대로이며, 도구 구성과 단계는 [creator-studio-plan.md](creator-studio-plan.md)를 본다.

> 상태: Phase 1 기술 검증 결과를 반영한 제안안. Phase 2 착수 시 IPC·내보내기 경로를 최종 확정한다.
> stdio JSON-lines 서버(`engine/src/mantyblur_engine/server/`)와 이를 쓰는 테스트 앱(`app/`, SPM 패키지)은 구현됨(phase1-report §6.4).
> 측정 근거는 [phase1-report.md](phase1-report.md) 참조.

## 1. 구성 개요

```
┌──────────────────────────── MantyBlur.app (SwiftUI, Phase 2) ───────────────────────────┐
│  미리보기(AVPlayer + Metal 마스크 오버레이)  타임라인/추적구간  객체 목록  효과 설정        │
│                         │ JSON-lines 명령/이벤트 (stdin/stdout)                          │
│                         ▼                                                                │
│   ┌──────────── mantyblur-engine (Python 자식 프로세스) ────────────┐                    │
│   │ server  ─ 명령 디스패치, 진행률/취소, 작업 큐(단일 GPU 워커)    │                    │
│   │ tracking ─ SAM 2.1 VideoPredictor, 청크 단위 정/역방향 추적     │                    │
│   │ masks    ─ 비트팩 마스크 저장소(블록 .npz) + 객체별 meta.json  │                    │
│   │ effects  ─ YUV 평면 직접 모자이크/블러(색 변환 없음)            │                    │
│   │ render   ─ ffmpeg 디코드 → 효과 → VideoToolbox 인코드 + 오디오 copy │                │
│   └──────────────────────────────────────────────────────────────────┘                   │
│                         │ 대용량 데이터는 IPC가 아니라 프로젝트 캐시 디렉터리 파일로 공유  │
│                         ▼                                                                │
│   ~/Library/Caches/MantyBlur/<project-id>/{frames/, masks/obj_N/, work.json}             │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

원칙
- 모든 분석은 로컬에서만 수행한다. 엔진은 네트워크 소켓을 열지 않는다(stdio 사용 이유 중 하나).
- UI 프로세스와 AI 프로세스를 분리해 추론 중에도 UI가 멈추지 않게 하고, 엔진 크래시(MPS OOM 등)가 앱을 죽이지 않게 한다.
- 대용량 데이터(분석 프레임, 마스크)는 IPC 메시지로 보내지 않고 캐시 파일 경로만 주고받는다.

## 2. 프로세스 간 통신(IPC) — 결정: stdio JSON-lines

| 후보 | 장점 | 단점 | 판단 |
|---|---|---|---|
| **stdin/stdout JSON-lines** | 구현 최소, 앱이 자식 프로세스 수명 관리(앱 종료 시 자동 정리), 포트/소켓 파일 불필요, 샌드박스 친화적 | 단일 클라이언트, 바이너리 전송 비효율 | **채택** |
| Unix Domain Socket | 다중 클라이언트·재접속 가능 | 소켓 경로/권한/정리 로직 필요 | 다중 창/데몬화가 필요해질 때 재검토 |
| XPC | macOS 네이티브 | Python 측 구현 난이도 높음 | 제외 |
| HTTP/gRPC (localhost) | 도구 풍부 | 로컬 포트 노출 → "외부 전송 없음" 원칙과 충돌 소지 | 제외 |

메시지 형식(초안): 한 줄에 JSON 하나.
```jsonc
// app → engine
{"id": 7, "cmd": "track", "params": {"obj": 2, "frame": 120, "box": [..], "range": [0, 899]}}
{"id": 8, "cmd": "cancel", "params": {"target": 7}}
// engine → app
{"id": 7, "event": "progress", "done": 240, "total": 900}
{"id": 7, "event": "result", "lost_ranges": [[310, 342]], "stats": {...}}
{"id": 7, "event": "error", "code": "mps_oom", "message": "..."}
```
**신원 확인(review)**: 엔진은 객체마다 `segments`(끊김 지점으로 나눈 구간, `anchor`/`reviewed`/`suspect`)와 `suspect_ranges`를 돌려준다. `{"cmd": "review", "params": {"obj": 1, "range": [a, b], "verdict": "ok"|"exclude"}}`로 사용자 판정을 기록하고, `render`는 suspect가 남아 있으면 `accept_suspect` 없이는 거부한다 (phase1-report §6.5).

**사용 구간·매트**: `set_range {range: [lo, hi] | null}`은 프로젝트의 `settings.json`에 사용 구간을 저장한다. 객체 보고에는 `lost_in_range`/`unanalysed_in_range`와 세그먼트별 `active`가 붙고, 출력 검사(미분석·확인 필요)는 사용 구간 안만 본다. `render`는 구간 밖 프레임을 원본 그대로 두고, `export_matte {out: *.mov}`는 렌더와 같은 영역 계산(`effects.region_alpha_full`)으로 흑백 ProRes 422 매트를 원본 전체 길이·타임코드로 쓴다(다빈치 클립 매트는 길이·타임코드가 맞아야 한다).

마스크는 `masks/obj_N/block_XXXXX.npz`(비트팩)로 기록되며, 앱은 미리보기 시 해당 파일을 직접 읽어 Metal 텍스처로 올린다(Phase 2에서 Swift 측 리더 구현).

**오디오 분리**: `export_audio {out_dir, base?, overwrite?, work_range?}`는 추적과 무관하게 클립의 첫 오디오 스트림을 BandIt Plus(DnR) 모델로 음성/현장음/음악으로 나눠 `<base>_{speech,effects,music}.wav`를 쓴다(`audio.py`). ffmpeg 디코드(44.1 kHz) → 6초 청크·50% 겹침 overlap-add(스트리밍) → 스템별 ffmpeg가 원본 샘플레이트로 되돌려 32-bit float WAV + BWF `time_reference`(원본 시작 타임코드, drop-frame 포함)로 기록한다. 사용 구간(±0.5초) 밖은 무음, 모델에는 앞뒤 3초 문맥을 더 넣는다. 기존 파일은 `overwrite` 없이는 `exists` 코드로 거부. 모델은 첫 사용 때 로드해 엔진 프로세스에 유지한다.

## 3. 데이터 흐름

1. **불러오기**: `ffprobe`로 해상도·프레임레이트(VFR 여부)·색공간·HDR·회전·오디오 확인. 프레임 수는 컨테이너 값이 아니라 실제 디코드 수를 쓴다.
2. **분석 프레임 생성**: 원본(4K)을 긴 변 1024px JPEG(`00000.jpg`…)로 1회 추출해 캐시. SAM2는 어차피 1024×1024로 리사이즈하므로 4K 원본을 분석에 쓰는 이득이 없다. 4K 200프레임 추출 0.4초, 13MB.
3. **추적**: 사용자 프롬프트(점/박스, 화면 표시 방향의 원본 좌표 → 분석 좌표로 변환) 기준 정방향·역방향을 청크(기본 240프레임, 8프레임 겹침)로 나누어 진행. 후속 청크에는 (a) 원래 프롬프트 프레임과 마스크를 기준 조건 프레임으로, (b) 이전 청크 끝의 **고신뢰(object score ≥ 4)** 마스크만 경계 조건 프레임으로 넣는다. 저신뢰 마스크 재주입은 ID 스위치를 일으킴이 측정됨(phase1-report §3.1).
4. **판정**: 프레임별 `object_score_logits > 0` 이고 마스크가 비어있지 않을 때만 "존재". 그 외 구간은 `lost_ranges`로 UI에 표시 → 사용자가 해당 프레임에서 재지정(`track`를 그 구간에 다시 호출하면 기존 결과를 덮어씀).
5. **효과 렌더**: 원본을 planar YUV(8bit `yuv420p` / 10bit `yuv420p10le`)로 디코드 → 객체 영역 ROI에만 효과 → 인코드. RGB 변환이 없으므로 효과 밖 픽셀과 HDR 코드값이 그대로 유지된다. 오디오는 `-c:a copy`. 회전 영상은 코딩 방향 그대로 처리하고 회전 태그를 유지한다. 분석·렌더 프레임 수가 다르면 렌더를 중단하고 부분 파일을 지운다(마스크가 엉뚱한 프레임에 적용되는 것 방지).

## 4. 디렉터리 구조

```
mantyblur/
├── README.md
├── docs/
│   ├── architecture.md        # 이 문서
│   ├── roadmap.md             # 단계별 계획과 결정 게이트
│   ├── phase1-report.md       # 기술 검증 결과(측정치)
│   ├── licensing.md           # 의존성 라이선스/배포 검토
│   └── benchmarks/            # 원시 측정 데이터(jsonl)
├── engine/                    # Python AI 엔진 (uv 프로젝트)
│   ├── pyproject.toml / uv.lock
│   ├── src/mantyblur_engine/
│   │   ├── device.py          # MPS 우선 장치 선택, 메모리 측정
│   │   ├── media.py           # ffprobe, 분석 프레임 추출, YUV 디코드/인코드 파이프
│   │   ├── masks.py           # 마스크 저장소, 추적 메타(lost_ranges)
│   │   ├── tracking.py        # SAM 2.1 청크 추적기(정/역방향, 재분석)
│   │   ├── effects.py         # 모자이크/블러, 확장/페더(프라이버시 규칙)
│   │   ├── render.py          # 시간축 안정화(gap fill, bbox smoothing) + 렌더
│   │   ├── poc/cli.py         # Phase 1 CLI
│   │   └── server/            # (Phase 2) JSON-lines stdio 서버
│   ├── scripts/               # 진단/벤치마크 스크립트
│   └── tests/
└── app/                       # (Phase 2) Xcode 프로젝트 MantyBlur (SwiftUI)
    ├── MantyBlur/             # Views, ViewModels, EngineClient(IPC), Preview(Metal)
    └── MantyBlurTests/
```

## 5. 내보내기 경로 — Phase 2에서 확정할 선택지

| | A. Python + ffmpeg (현재 PoC) | B. Swift AVFoundation (AVAssetReader/Writer + VideoToolbox) |
|---|---|---|
| 검증 상태 | 4K30/60 SDR, 10bit HLG에서 동작·측정 완료 | 미검증 |
| 속도 | 4K 약 55–67 fps (VideoToolbox HEVC) | 미측정 |
| VFR 타임스탬프 | 현재 raw 파이프라 **고정 프레임레이트로 재타이밍**됨(한계) | PTS를 그대로 보존 가능 |
| HDR 메타데이터 | 색 태그(primaries/transfer/matrix)는 보존 확인. Dolby Vision RPU·HDR10 mastering/CLL SEI는 **전달 안 됨** | AVFoundation이 iPhone Dolby Vision/HDR 메타데이터를 더 잘 다룰 가능성 — 실기 검증 필요 |
| 라이선스 | 배포 시 LGPL ffmpeg 별도 빌드 필요(→ licensing.md) | 시스템 프레임워크, 추가 의무 없음 |

권고: Phase 2 MVP는 검증된 A로 시작하되, 실제 iPhone(Dolby Vision HDR, VFR)/GoPro 영상으로 A의 한계가 확인되면 B로 전환한다. 마스크·효과 로직은 경로와 무관하게 재사용되도록 `effects.py`의 규칙(확장/페더/그리드 정렬)을 명세로 유지한다.
