# 라이선스 및 배포 검토 (Phase 1 시점)

> 법률 자문이 아닌 기술 검토 메모다. 무료 공개 배포 전 최종 확인이 필요하다.
> 확인 방법: 설치된 패키지 메타데이터(`importlib.metadata`), SAM2 저장소 `LICENSE*`, `ffmpeg -buildconf`.

## 1. 의존성별 라이선스

| 구성요소 | 버전(검증 환경) | 라이선스 | 배포 시 의무 |
|---|---|---|---|
| SAM 2 코드 + SAM 2.1 체크포인트 | git `2b90b9f` / `092824` 체크포인트 | Apache-2.0 | LICENSE·NOTICE 동봉, 변경 사실 표시 |
| SAM2 내 cc_torch 파생 코드 | – | BSD-3-Clause (`LICENSE_cctorch`) | 고지 동봉 (CUDA 확장 전용, macOS 빌드에선 미사용) |
| PyTorch | 2.16.0 | BSD-3 계열 (Apache-2.0 일부 포함) | 고지 동봉 |
| torchvision | 0.29.2 | BSD-3-Clause | 고지 동봉 |
| OpenCV (`opencv-python-headless`) | 5.1.0 | Apache-2.0 | 고지 동봉. **휠 안에 FFmpeg(LGPL) dylib가 번들**되어 있음(`cv2/.dylibs/libavcodec…`) → 아래 FFmpeg 항목 적용 |
| NumPy, hydra-core, omegaconf, iopath, Pillow, PyYAML, tqdm, psutil | – | BSD / MIT / MIT-CMU / MPL-2.0(tqdm 일부) | 고지 동봉. MPL-2.0은 해당 파일 수정 시 소스 공개 |
| Python 런타임(번들 시) | 3.12 | PSF-2.0 | 고지 동봉 |

SAM 2.1은 Apache-2.0이므로 무료·상업 배포 모두 가능하다. (SA-V 데이터셋은 CC BY 4.0이나 앱이 데이터셋을 배포하지 않으므로 해당 없음.)

## 2. FFmpeg — 가장 주의가 필요한 항목

현재 개발 환경의 Homebrew FFmpeg 9.1 빌드 옵션: `--enable-gpl --enable-version3 --enable-libx264 --enable-libx265 --enable-videotoolbox …`
→ 이 바이너리는 **GPLv3** 이다. 이것을 앱에 그대로 넣어 배포하면 앱 배포물 전체에 GPLv3 조건(대응 소스 제공 등)이 적용된다.

| 빌드 구성 | 결과 라이선스 | 비고 |
|---|---|---|
| 기본(옵션 없음) | LGPL-2.1+ | 권장 |
| `--enable-version3` | LGPL-3.0+ | |
| `--enable-gpl` (+ libx264/libx265 등 GPL 라이브러리) | GPL-2.0+/3.0 | 배포 시 GPL 준수 필요 |
| `--enable-nonfree` (fdk-aac 등) | **재배포 불가** | 사용 금지 |

권고 배포 구성
1. **LGPL 빌드**를 직접 만든다: `--disable-gpl --disable-nonfree --enable-videotoolbox --enable-audiotoolbox`, 공유 라이브러리(`--enable-shared`) 또는 별도 실행파일(`ffmpeg`/`ffprobe`)로 포함.
   - H.264/HEVC 인코딩은 VideoToolbox(하드웨어)만 사용 → libx264/libx265 불필요. Phase 1 측정에서도 VideoToolbox가 x265보다 약 4배 빠름.
2. LGPL 의무: FFmpeg 소스(또는 정확한 소스 위치)와 빌드 설정 제공, 라이선스 고지, 사용자가 FFmpeg 라이브러리를 교체할 수 있는 형태(동적 링크 또는 별도 실행파일) 유지.
3. OpenCV 휠이 번들한 FFmpeg dylib도 LGPL 대상이다. 엔진은 OpenCV의 비디오 I/O를 쓰지 않으므로, 배포 번들에서는 비디오 I/O 없이 빌드한 OpenCV를 쓰거나 해당 고지를 포함한다.
4. 대안: 내보내기를 AVFoundation(시스템 프레임워크)으로 옮기면 FFmpeg 의존 자체를 줄일 수 있다(architecture.md §5).

## 3. 코덱 특허

H.264/HEVC 인코딩을 macOS VideoToolbox(Apple 제공)로 수행하면 Apple의 라이선스 범위에서 처리된다. 자체 소프트웨어 인코더(x264/x265)를 번들하는 경우 특허 이슈를 별도로 검토해야 한다 → VideoToolbox 사용 권고와 일치.

## 4. Phase 4 배포 시 체크리스트
- [ ] THIRD_PARTY_NOTICES 파일 생성(위 표 전체 + 번들된 Python 패키지 전체 자동 수집)
- [ ] LGPL FFmpeg 빌드 스크립트와 소스 위치 문서화
- [ ] SAM 2.1 체크포인트를 앱에 포함할지(약 180MB small) 최초 실행 시 다운로드할지 결정 — 다운로드 시 Meta 공식 URL에서만 받고 해시 검증
- [ ] 코드 서명/공증(Notarization) 시 번들 Python 및 dylib 서명
