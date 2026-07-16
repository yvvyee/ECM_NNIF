# ECM_NNIF

ECM 14.2 기반 **NN 분수 보간 필터(NN Interpolation Filter, NNIF)** 연구용 fork. 인터 예측의 DCTIF(DCT-based Interpolation Filter)를 신경망 보간으로 대체·확장하는 실험을 관리한다.

## 목적

- 학습 기반 분수화소 보간을 ECM 인터 예측에 통합하고 부호화 효율(BD-rate)·복잡도를 측정한다.
- 현재 초점: **인더루프 RD 학습(in-loop rate-distortion training)** 과 그 전제인 **헤드룸 프로브**(부화소 ME 단계에서 블록별 NN-RD vs DCTIF-RD 비교).

## 베이스라인과 추가 사항

- 베이스라인: ECM-14.2 (upstream tag `ECM-14.2`).
- upstream 대비 추가된 것:
  - **NNME**: 신경망 기반 분수화소 ME/MC 경로. `--NNMEMode=1`(QPEL_QMAP, 단일 모델 2ch 입력→255 소수위상), `--NNMEMode=2`(GVCNN_2MDL).
  - **TrainDump** (`source/Lib/CommonLib/TrainDump.{h,cpp}`): 분수화소 luma MC 블록별 메타데이터 덤프(NSIF 학습 데이터 수집).
  - 관련 설정: `cfg/encoder_nnme_nnilif16.cfg`, `cfg/unit_fast_overrides.cfg`(단위 시험용 속도 오버라이드).

## 디렉터리 구조

```
source/      ECM C++ 인코더·디코더·공용 라이브러리 (NNME/TrainDump 포함)
cfg/         인코더·디코더·시퀀스·클래스 설정
python/      평가 스크립트 (BD-rate 계산, 클래스별 인코딩 실행)
script/      upstream 유틸 스크립트
cmake/, CMakeLists.txt, Makefile   빌드
lldb/        디버깅 설정
```

## 빌드

CMake + libtorch(CUDA)로 NNME를 포함해 빌드한다.

```bash
mkdir -p cmake-build-nnme && cd cmake-build-nnme
cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_NN_ME=ON \
         -DCMAKE_PREFIX_PATH=<libtorch 경로>
ninja EncoderApp DecoderApp
```

## NNME 실행 예

```bash
EncoderApp -c cfg/encoder_randomaccess_ecm_fast.cfg \
           -c cfg/per-class/classB_randomaccess.cfg \
           -c cfg/per-sequence/BasketballDrive.cfg \
           -c cfg/unit_fast_overrides.cfg \
           -i <input.yuv> -f 3 -q 32 \
           --UseNNME=1 --NNMEMode=1 --NNMEModelPath=<model.jit.pt> --NNMEDevice=0 \
           -b out.bin
```

## 저장소 밖의 관련 자산

- NN 학습 코드(PyTorch, conda env `eva`): `../Src/NNILIF/` (SelectiveFIR, CoeffFIR, 손실·트레이너·LUT 베이크).
- 데이터: `/home/ywlee/SSD/dataset/CTC`, `/home/ywlee/SSD/data/ecm_traindump`, `/home/ywlee/SSD/dataset/BVI-DVC`.
- 계획·연구 문서: `../.omc/plans`, `../.omc/research`.
- 진행 기록: Notion 연구일지(ECM).

## 현재 상태 (요약)

- 학습 소수화소 보간(T2)을 ME 경로에 적용한 4개 모델(NNILIF16, SelectiveFIR 예측/RD, CoeffFIR)은 3프레임 Class B 단위 시험에서 ECM 대비 순손실(~+0.8%)로 확인됨. 원인: 목적함수가 RD가 아니라 예측오차였고, 강한 ECM 앵커에서 보간 헤드룸이 작음.
- 다음 단계: 부화소 ME 단계에서 블록별 NN-RD vs DCTIF-RD를 계산·집계하는 **헤드룸 프로브**를 구현하여, 학습 투자 전에 이득 여지를 결정적으로 측정한다.

## 라이선스

upstream ECM/VTM 라이선스를 따른다(`COPYING`).
