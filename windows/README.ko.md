# 윈도우용 TT-Metalium, TT-NN, TT-LLK, TT-Train

이 가지는 [tt-metal](https://github.com/tenstorrent/tt-metal)을 **윈도우 11로 옮긴 것이고,
[tt-wind](https://github.com/SoakLab/tt-wind) 드라이버와 함께** Blackhole p100, p150 카드를 씁니다. 개인이 만드는
프로젝트이며 Tenstorrent가 만들거나 지원하지 않습니다. [English](README.md)

**[이 포크에서 바꾼 것과 동작 방식](changes.ko.md):** 포크한 뒤에 윈도우, 속도, 정확도를 위해 바꾼 것을 모두 적고 하나하나
자세히 설명했습니다.

**설치 꾸러미:** TT-NN, 카드용 컴파일러, TT-Train은 [배포 페이지](https://github.com/SoakLab/tt-metal/releases)에 있어서 빌드하지
않아도 됩니다. 함께 쓰는 윈도우용 포트가 세 개 더 있습니다. PyTorch, JAX, ONNX 모델을 고쳐 쓰지 않고 돌리는
[TT-Forge](https://github.com/SoakLab/tt-forge/blob/windows/windows/README.ko.md), 카드 점검 도구
[tt-exalens](https://github.com/SoakLab/tt-exalens), 커널을 파이썬으로 직접 쓰는 [TT-Lang](https://github.com/SoakLab/tt-lang)입니다.

| 부분 | 무엇인가 | 윈도우에서 |
|---|---|---|
| TT-Metalium (`tt_metal/`) | 카드의 코어에서 돌 프로그램을 C++로 만드는 도구 | 됩니다 |
| [TT-NN](#tt-nn) (`ttnn/`) | 행렬 곱셈과 신경망 계산 함수 모음. 파이썬과 C++에서 씁니다 | 됩니다 |
| [TT-LLK](#tt-llk) (`tt_metal/tt-llk/`) | 코어 하나의 행렬·벡터 계산 장치를 직접 움직이는 가장 아래쪽 코드 | 됩니다. 시험 모음도 돕니다 |
| [TT-Train](#tt-train) (`tt-train/`) | AI 모델 학습. 파이썬에서 씁니다 | 카드 한 장에서 됩니다 |

- [서로 맞는 버전](#서로-맞는-버전)
- [빌드](#빌드)
- [TT-NN](#tt-nn)
- [TT-LLK](#tt-llk)
- [TT-Train](#tt-train)
- [시험한 것](#시험한-것)
- [안 되는 것](#안-되는-것)
- [문제가 생겼을 때](#문제가-생겼을-때)
- [출처와 라이선스](#출처와-라이선스)

## 서로 맞는 버전

윈도우용 포트들이 서로 어떻게 이어지는지는 [무엇이 필요한가요](https://github.com/SoakLab/tt-wind/blob/p100-p150/docs/which.ko.md)에 있습니다.

각 부품은 정해진 버전끼리 맞게 만들어져 있습니다. 이 포트는 원본이 정한 짝을 그대로 지킵니다.

| 부품 | 버전 | 어디에 적혀 있나 |
|---|---|---|
| 카드 펌웨어 | 19.18에서 시험했습니다. 19.5부터는 p150a의 코어 140개 중 120개를 씁니다 | |
| 드라이버 | [tt-wind](https://github.com/SoakLab/tt-wind) 100.4.11.0. 리눅스의 tt-kmd 자리를 맡습니다 | |
| tt-metal 안에 든 tt-umd | 0.9.20. 원본 tt-metal이 정한 버전을 윈도우로 옮기고, 원본이 그 뒤에 고친 것 하나를 더했습니다([#4370](https://github.com/tenstorrent/tt-umd/pull/4370), 12월 24일: 펌웨어가 늦게 보낸 답을 버림) | `tt_metal/third_party/umd` |
| 카드용 컴파일러(sfpi) | 8.7.0 | `tt_metal/sfpi-version` |
| 파이썬 | 3.13, 64비트 | |

그 둘레의 파이썬 도구는 tt-metal 안에 든 tt-umd와 별개인 또 하나의 묶음입니다.

| 묶음 | tt-umd | tt-exalens | tt-smi |
|---|---|---|---|
| 원본(리눅스에서 TT-LLK 시험) | 0.9.17 | 0.4.3 | 6.8.2 |
| 이 포트 | [0.9.20+windows1](https://github.com/SoakLab/tt-umd/tree/p100-p150) | [0.4.6+windows1](https://github.com/SoakLab/tt-exalens) | tt-wind 설치 프로그램에 들어 있고, 앞의 둘이 필요 없습니다 |

tt-exalens 0.4.6은 정확히 tt-umd 0.9.20을 요구합니다(0.4.3이 0.9.17을 요구하는 것과 같습니다). 다르게 섞으면 맞지 않습니다.

## 빌드

**필요한 것:** 드라이버, Visual Studio 2022 Build Tools(C++ 항목), 파이썬 3.13, Git. 2단계에는 WSL의 우분투도 필요합니다.
폴더는 `C:\tt\tt-metal`처럼 드라이브 바로 아래 짧은 곳에 두세요. 윈도우는 260자가 넘는 경로를 거절하는데, 여기에는 긴 경로가 있습니다.

**파이썬은 꼭 3.13이어야 합니다.** PC에 더 새 버전이 함께 있어도 그렇습니다. 그냥 `python`이라고 치면 `PATH`에서 먼저 나오는 버전이
실행되고, 가장 새 버전일 때가 많습니다. 그래서 이 안내문은 `py -3.13`이나 전체 경로로 버전을 정해 부릅니다. 설치된 버전은 `py -0p`로
볼 수 있습니다. 파이썬 3.14와 3.15로는 확인하지 않았고, TT-LLK 시험은 쓸 수 없습니다. 꼭 필요한 fastnumbers 5.1.1에 그 버전용 윈도우
꾸러미가 없습니다.

**1. 소스 받기**

```bat
git clone --filter=blob:none -b p150-windows https://github.com/SoakLab/tt-metal.git
cd tt-metal
git submodule update --init --depth 1 tt_metal/third_party/umd tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors
```

**2. 카드용 컴파일러 만들기.** Tenstorrent는 리눅스용만 내놓습니다. [`sfpi/`](sfpi)의 스크립트가 Tenstorrent의 8.7.0 소스를
받고, [작은 패치](sfpi/windows-host.patch)를 넣고, 윈도우에서 도는 컴파일러를 만듭니다. PC에 아무것도 설치하지 않고 모두
`~/sfpi-win-8.7.0`에 둡니다. WSL에서 `windows/sfpi` 폴더로 가서 실행합니다.

```bash
bash 1_fetch.sh
bash 2_build.sh binutils
bash 2_build.sh compiler
bash 3_package.sh
mkdir -p ../../runtime && cp -r ~/sfpi-win-8.7.0/dist/sfpi ../../runtime/sfpi
```

**3. TT-NN 만들기.** 보통 명령 창에서 tt-metal 폴더로 가서 실행합니다. 첫 줄은 라이브러리들의 소스도 받습니다(Boost 91MB 포함).

```bat
windows\configure_ttnn.cmd "C:\Program Files\Python313\python.exe"
windows\build_ttnn.cmd 8
```

숫자는 동시에 컴파일할 파일 수입니다. 빌드는 낮은 우선순위로 돕니다. 끝나면 `ttnn\ttnn`에 `_ttnn.pyd`가 놓입니다.

**4. 설치 꾸러미 만들기.** 다른 곳에 설치하려고 할 때만 합니다.

```bat
py -3.13 windows\make_wheel.py C:\tt\wheels
```

**파이썬 없이 C++ 부분과 예제만** 만들려면:

```bat
windows\configure_metal.cmd "C:\Program Files\Python313\python.exe"
windows\build_metal.cmd 8 metal_example_add_2_integers_in_compute
```

## TT-NN

### 설치해서 쓰기

[배포 페이지](https://github.com/SoakLab/tt-metal/releases)의 설치 꾸러미 `ttnn`과 `ttnn-sfpi`가 있으면 아무것도 빌드하지 않아도 됩니다. 드라이버,
파이썬 3.13, 마이크로소프트의
[Visual C++ 재배포 패키지](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)(x64, 대부분의 PC에 이미 있음)가
필요합니다. 두 파일을 한 폴더에 두세요. 예: `C:\tt\wheels`

```bat
py -3.13 -m venv C:\tt\venv
C:\tt\venv\Scripts\activate
pip install --find-links C:\tt\wheels ttnn==0.86.0.dev20261228+windows3

set PYTHONUTF8=1
set TT_METAL_CACHE=C:\tt\cache
python ttnn_hello.py
```

| 꾸러미 | 들어 있는 것 |
|---|---|
| `ttnn` | TT-NN과 그 안의 TT-Metalium, 카드에서 돌 코드로 컴파일되는 소스 |
| `ttml` | [TT-Train](#tt-train). 학습할 때만 필요합니다 |
| `ttnn-sfpi` | 카드용 컴파일러. [GNU GPL](sfpi/PACKAGE.md)을 따르는 별도의 프로그램입니다. `ttnn`이 필요한 버전을 정확히 지정하고, pip이 함께 설치합니다 |

파이썬 환경의 폴더는 짧게 하세요. `site-packages`까지 88자 이하여야 합니다.

### 소스 폴더에서 바로 쓰기

```bat
py -3.13 -m venv C:\tt\venv
C:\tt\venv\Scripts\activate
pip install numpy loguru networkx graphviz pyyaml click ml_dtypes

set TT_METAL_HOME=C:\tt\tt-metal
set TT_METAL_RUNTIME_ROOT=C:\tt\tt-metal
set PYTHONPATH=C:\tt\tt-metal\ttnn;C:\tt\tt-metal\tools
set PYTHONUTF8=1
set TT_METAL_CACHE=C:\tt\cache

python C:\tt\tt-metal\windows\ttnn_hello.py
```

코어 수와 `Test Passed`가 나오면 됩니다. [`ttnn_hello.py`](ttnn_hello.py)는 짧고, 처음부터 끝까지의 순서를 보여 줍니다: 카드를 열고,
행렬 두 개를 카드에 올리고, 곱하고, 답을 읽습니다.

알아 두면 좋은 것:

- **프로그램을 처음 돌릴 때는 느립니다.** 코어에서 돌 코드를 그때 컴파일하기 때문입니다. 한 번 만든 것은 `TT_METAL_CACHE`에 남아
  다음부터 다시 씁니다. 이 폴더의 경로는 짧게 하세요.
- **한 번에 한 프로그램만 카드를 씁니다.** 두 번째 프로그램은 첫 번째가 카드를 닫을 때까지 기다립니다.
- **카드를 다시 시작한 뒤 첫 프로그램**은 카드의 이더넷을 기다리느라 40초까지 걸립니다.
- 원본의 `pyproject.toml`은 numpy 2보다 낮은 버전을 요구합니다. 파이썬 3.13 윈도우용으로는 그런 numpy가 없어서, 이 포트는
  numpy 2로 쓰고 시험했습니다.
- 윈도우에서 폴더를 알려 주지 않은 `pip install ttnn`은 안 됩니다. PyPI에는 리눅스용만 있습니다.
- PyTorch는 없어도 됩니다. 예제처럼 numpy 배열로 데이터를 만들 수 있습니다.
- 함수 이름과 인자는 원본과 같습니다. 원본의
  [설명서](https://docs.tenstorrent.com/tt-metal/latest/ttnn/index.html)를 그대로 보면 됩니다.

## TT-LLK

따로 빌드할 것은 없습니다. 카드용 프로그램을 만들 때마다 함께 컴파일됩니다. 시험 모음은 tt-metal을 거치지 않고 카드와 직접
이야기하므로 파이썬 환경을 따로 만듭니다.

```bat
py -3.13 -m venv C:\tt\venv-llk
C:\tt\venv-llk\Scripts\activate
pip install --find-links C:\tt\wheels "tt-umd==0.9.20+windows1" "tt-exalens==0.4.6+windows1"
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch numpy pandas pyarrow pytest==9.0.3 pytest-xdist==3.8.0 pytest-timeout==2.4.0 filelock loguru pydantic ml_dtypes

set CHIP_ARCH=blackhole
set RUNNER_TEMP=C:\tt\llk
set PYTHONUTF8=1
cd C:\tt\tt-metal\tt_metal\tt-llk\tests\python_tests
```

`C:\tt\wheels`는 [tt-exalens 포크](https://github.com/SoakLab/tt-exalens)에서 받은 설치 꾸러미 두 개를 둔 폴더입니다.

```bat
rem 카드 없이 컴파일만
python -m pytest --compile-producer -q -n 4 test_matmul_unpack_tilize.py

rem 카드에서 실행
python ..\..\..\..\windows\llk_tests.py -q test_matmul_unpack_tilize.py
```

**카드에서 돌릴 때는 꼭 [`llk_tests.py`](llk_tests.py)로 돌리세요.** tt-metal은 카드를 쓰는 동안 "사용 중" 잠금을 잡는데,
tt-exalens는 이 잠금을 보지 않습니다. 잠금 없이 시험을 돌리면 다른 프로그램이 계산하고 있는 코어를 꺼 버립니다. 이 스크립트가
잠금을 잡고, 카드가 쓰이는 중이면 기다렸다가, 나머지를 pytest에 넘깁니다.

잘못 만든 시험은 코어를 멈추게 할 수 있습니다. 그러면 카드를 다시 시작할 때까지 뒤의 시험도, 다른 프로그램도 계산을 못 합니다.
이 스크립트는 그런 시험을 만나면 거기서 끊고, 어느 시험인지 알려 주고, 다른 프로그램에 카드를 넘기기 전에 다시 시작합니다.

컴파일을 시작할 때마다 앞서 컴파일해 둔 것은 지워집니다. 따로 남기려면 `RUNNER_TEMP`를 다른 폴더로 바꾸세요.

## TT-Train

카드에서 AI 모델을 학습합니다. 답을 내는 계산, 틀린 정도에 따라 가중치를 고칠 방향(기울기)을 구하는 계산, 가중치를 고치는
계산(AdamW, SGD)이 모두 카드에서 돕니다. 파이썬 꾸러미 이름은 `ttml`입니다. TT-NN을 깐 환경에 같은 폴더에서 설치합니다.

```bat
pip install --find-links C:\tt\wheels ttml==0.86.0.dev20261228+windows3
python ttml_hello.py
```

[`ttml_hello.py`](ttml_hello.py)는 작은 신경망을 몇 초 동안 학습하고 `Test Passed`를 찍습니다. 함께 들어 있는 모델(`ttml.models`: GPT-2,
Llama, Qwen3, DeepSeek)과 학습 도구는 라이브러리가 더 필요합니다: `pip install "ttml[models]"`.

소스 폴더에서 바로 쓰려면 `PYTHONPATH`에 `C:\tt\tt-metal\tt-train\sources\ttml`을 더합니다. C++ 부분은 TT-NN의 파일(`_ttnn.pyd`) 안에 함께
들어 있어 따로 빌드할 것이 없습니다. 리눅스에서는 따로 된 파일입니다.

이 가지는 TT-Train 자체도 고쳤습니다. 리눅스에서도 같습니다.

- 긴 글에서도 어텐션의 정밀도가 떨어지지 않습니다. 중간 합을 32비트로 둡니다.
- 고정해 둔 가중치의 기울기는 계산하지 않습니다. LoRA(작은 덧붙임 가중치만 학습하는 방식)에서는 역방향 행렬 곱셈의 대부분이 이것입니다.
- 어텐션, 손실(cross entropy), 치우침 값의 기울기 계산이 빨라졌습니다.

## 시험한 것

PC 한 대, p150a 한 장에서 이 판(0.86)으로 확인했습니다(펌웨어 19.18, 코어 120개 가운데 계산에 110개, tt-wind 100.4.8.0과
windows2부터는 100.4.11.0, PCIe Gen4 x4, 윈도우 11). "12월 29일"이라고 적은 줄은 그날의 빌드로 돌린 것입니다. 그 뒤에 행렬 곱,
BFP4로 받는 결과, PC 메모리 안의 복사를 바꿨고, 관련된 시험은 다시 돌렸습니다. windows2에서 windows3으로는 어텐션만 바뀌었습니다.

| 부분 | 돌려 본 것 | 결과 |
|---|---|---|
| TT-NN, windows3 | 어텐션 시험 파일 18개(하나만 빼고 Tenstorrent의 것) | 380개 통과, 12개 건너뜀 |
| TT-NN, windows2 | 행렬 곱 시험 파일 25개(대부분 Tenstorrent의 것) | 2,457개 통과, 10개 실패([아래](#안-되는-것)), 원본이 예상한 대로 2개 실패, 531개 건너뜀 |
| TT-NN, windows2 | [이번에 바로잡은 것](changes.ko.md#12-tt-nn에서-바로잡은-것) 둘레의 시험 파일 11개: 뒤집은 타일, `untilize`, `reshape`, `repeat`, `embedding`, 한 토큰씩 계산하는 어텐션, 나눠 담은 텐서 | 2,857개 통과, 6개 실패([아래](#안-되는-것)), 원본이 예상한 대로 8개 실패, 21개 건너뜀 |
| TT-NN, windows2 | BFP4로 받는 결과를 반올림하는 시험 105개 | 모두 통과 |
| TT-NN, 12월 29일 | Tenstorrent의 시험 파일 106개: 합성곱, 정규화, 행렬 곱, 풀링, 줄이기, 어텐션 | 12,372개 통과, 원본이 "실패하는 것이 맞다"고 표시해 둔 193개 실패, 1,602개 건너뜀. 12개 파일에서 109개 실패, 파일 하나는 없는 꾸러미가 필요함([아래](#안-되는-것)). 옛 판(0.81)도 새로 생긴 시험 두 개를 빼고는 모두 똑같이 틀리고, 15개를 더 틀림 |
| TT-NN, 12월 29일 | 연산 119개를 PC의 FP64 답과 견주며 옛 판(0.81)과 번갈아 두 번 잼 | 가운데값 1.05배 빠름, 덜 정확해진 것 없음. 원소별 함수 2.3~5.9배, BFP8로 바꾸기 17~20배, FP32 softmax 오차 1.4e-3 → 7.7e-8 |
| TT-LLK | 시험 1,251개. Blackhole용 시험 함수 750개에서 두 개씩 | 1,141개 통과, 원본이 예상한 대로 1개 실패, 108개 건너뜀, 1개 실패(아래) |
| TT-Train | 어텐션, 마스크, 고정한 가중치, GPT-2의 시험 | 모두 통과 |
| TT-Train | 어텐션과 교차 엔트로피 손실을 FP64와 비교 | 숫자는 [바뀐 것](changes.ko.md#7-정확도를-지키는-어텐션)에 있음 |
| 가짜 카드의 TT-NN | 코어 130, 120, 110, 110개(마지막은 가운데 열이 빠짐) 격자에서 연산 12가지 | 프로그램을 모두 만들어 보냄. 가짜 카드는 계산하지 않음 |

옛 판(0.81)에서도 확인한 것: TT-Metalium 예제 프로그램 14개; 8192 x 8192까지의 행렬 곱셈을 PC의 답과 비교, 짧게 돌렸을 때
120~128 TFLOPS(HiFi4, 가장 정밀한 계산 방식); 카드 메모리 32.2GB를 채운 뒤 모두 되읽기; TT-NN으로 다시 쓴 AI 모델
multilingual-e5-base(문장을 숫자로 바꾸는 모델), 1초에 문장 3500~4100개.

확인하지 못한 것: p100, p300, 카드 여러 장, 윈도우 10, 몇 시간을 넘는 연속 계산, 글을 쓰는 언어 모델, TT-NN의 나머지 함수 하나하나.

## 안 되는 것

- 타일을 뒤집어 저장한 텐서(`ttnn.Tile((32, 32), transpose_tile=True)`)를 행렬 곱, `ttnn.untilize`, `ttnn.reshape` 말고 다른 곳에 쓰기.
  대부분의 기능이 오류로 멈춥니다. [이 포크가 아니면 틀린 값이 나옵니다](changes.ko.md#12-tt-nn에서-바로잡은-것).
- 원본에도 리눅스용만 있는 것: 성능 분석기(Tracy), PC 여러 대를 묶어 쓰기, 시뮬레이터, 일부 도구.
- 이 꾸러미만으로 PyTorch 모델을 그대로 돌리는 것. 이 위에 [윈도우용 TT-Forge](https://github.com/SoakLab/tt-forge/blob/windows/windows/README.ko.md)를
  깔면 모델을 고치지 않고 돌릴 수 있습니다. 커널을 파이썬으로 직접 쓰려면
  [윈도우용 TT-Lang](https://github.com/SoakLab/tt-lang/blob/windows/windows/README.ko.md)을 씁니다.
- 이 카드에서 틀리는 Tenstorrent의 시험. 모두 옛 판(0.81)으로도 같은 상태에서 돌려 보았습니다:
  - 옛 판에서도 똑같이 틀리는 것:
    - `test_softmax.py`: BFLOAT8_B 입력 72가지와 `test_softmax_large_kernel_block_size`. 72가지는 BF16 입력의 softmax와
      견줍니다. -1000~1000의 값을 BFP8(숫자 16개가 지수를 나눠 씀)로 담으면 줄의 56~62%에서 가장 큰 값의 자리가 바뀝니다.
      카드에 담긴 BFP8 값의 softmax와 견주면 결과가 맞습니다(PCC 0.99999).
    - `test_matmul.py` 7(12월 29일에는 8), `test_distributed_layernorm_sharded.py` 4, `test_reduction.py` 4, `test_addmm.py` 1, `test_ema.py` 1,
      `test_moe.py` 1, `test_reduction_program_cache.py` 1: 오차가 한도를 넘음.
    - `test_reduction_mean.py` 8, `test_row_major_reduce.py` 4, `test_sum.py` 2: 옛 판은 이것들과 15개를 더 틀림.
  - `test_batch_norm.py`: FP32 두 가지가 1e-6까지 허용되는 곳에서 1.9e-6 틀림. 옛 판에는 이런 시험이 없음.
  - `test_linear.py`: 숫자 하나와 32개를 곱하는 두 가지가 0.47%까지 허용되는 곳에서 0.49%와 0.52% 틀립니다.
    [합을 32비트로 하는 이 판의 변경](changes.ko.md#3-행렬-곱을-단계로-나누기)이 없으면 통과합니다. 더할 것이 거의 없을 때는 이 변경으로 오차가
    0.01%포인트 늘어납니다. 같은 크기를 다른 무작위 수 150벌로 해 보면 한도를 넘는 것이 Tenstorrent의 방식은 45벌, 이 판은 60벌입니다.
  - `test_untilize.py`: BFLOAT8_B 네 가지. 돌릴 때마다 새 무작위 숫자를 쓰고 0.025에 5%를 더한 차이까지 허용하는데, BFP8에서 4보다 큰 숫자는
    0.031까지 다를 수 있습니다. 카드가 낸 값은 PC가 낸 값과 비트까지 같습니다. `test_untilize_with_unpadding.py`: PC에 있는 빈 텐서를
    거절하는 오류의 글이 시험이 기대하는 것과 다른 두 가지. 고치지 않은 Tenstorrent의 12월 28일 판도 값과 글이 똑같습니다.
  - `test_eltwise_softmax_in_place.py`는 IPython 꾸러미가 있어야 합니다. 이 PC에는 깔지 않았습니다.
- TT-LLK 시험: `test_sfpu_ternary_approx_after_lreg_clobber`의 Float16_b, 16비트 대상 레지스터 경우가 2.2e-8을 냅니다.
  원본이 PyTorch 2.9.1로 잰 한도는 반올림 단계를 하나도 허용하지 않습니다. 이 PC는 PyTorch 2.16이고 입력은 무작위라, 그것이
  까닭이라는 것은 짐작입니다. 옛 판은 같은 기능의 옛 시험을 통과합니다.
- TT-LLK 속도 보고서의 바로가기 `perf_data/latest`는 관리자이거나 윈도우의 개발자 모드일 때만 만들 수 있습니다(옛 판에서 찾음).
  보고서 자체는 만들어집니다.

## 문제가 생겼을 때

| 보이는 것 | 할 일 |
|---|---|
| `Cannot create file`, `Failed to rename temporary file`, `C1083`, 또는 있는 파일을 없다고 함 | 경로가 260자를 넘은 것입니다. 소스 폴더와 `TT_METAL_CACHE`를 더 짧은 곳에 두세요 |
| 답은 맞는데 예상보다 훨씬 느림 | 위의 글자가 나왔는지 찾아보세요. 카드용 프로그램을 컴파일하지 못하면 TT-NN이 느린 다른 방법으로 넘어갈 때가 있습니다 |
| tt-metal을 옛 판과 새 판 사이에서 바꾼 뒤 답이 틀림 | `ttwind-info reset`을 실행하세요. 두 판은 카드 메모리로 가는 통로를 서로 다르게 닫고, 닫힌 통로는 다시 시작해야 열립니다 |
| 프로그램이 아무것도 안 하고 기다림 | 다른 프로그램이 카드를 쓰고 있습니다. `tt-smi`가 어느 프로그램인지 보여 줍니다 |
| 카드가 대답하지 않음 | `ttwind-info status`와 `ttwind-info check`로 드라이버가 보는 상태를 확인하고, `ttwind-info reset`으로 카드를 다시 시작하세요 |

## 묻거나 알리기

이 저장소의 [이슈](https://github.com/SoakLab/tt-metal/issues)에 한국어나 영어로 남겨 주세요. Tenstorrent는 이 윈도우판을 지원하지 않습니다. 실행한 명령, 오류 글 전체,
윈도우와 드라이버와 꾸러미의 버전을 함께 적어 주시면 도움이 됩니다.

## 출처와 라이선스

- tt-metal은 Tenstorrent의 것입니다. 윈도우로 옮기는 일의 대부분은 [InputNamePlz](https://github.com/InputNamePlz/tt-metal)가
  했습니다. 이 포크는 p150, 펌웨어 19.18, tt-wind 드라이버와의 연결, 그리고 이 안내문을 더했습니다.
- tt-metal과 고친 부분은 [Apache License 2.0](../LICENSE)입니다.
  [LICENSE_understanding.txt](../LICENSE_understanding.txt)도 함께 보세요.
- 2단계의 컴파일러는 GCC와 binutils이고, GNU GPL 3(GCC 실행 라이브러리 예외 포함)입니다. `sfpi/windows-host.patch`는 GCC의 파일을
  고치는 것이라 같은 라이선스를 따릅니다. 컴파일러 자체는 이 저장소에 들어 있지 않습니다.
- TT-NN의 설치 꾸러미에는 함께 묶인 라이브러리가 들어 있고, 그 라이선스는 꾸러미의 `licenses` 폴더에 있습니다. 그중 libdwarf는
  LGPL 2.1이고, 고치지 않은 원본입니다. 다른 libdwarf로 바꿔 쓰려면 이 소스로 다시 빌드하면 됩니다. `configure_ttnn.cmd`에 고친
  사본의 폴더를 `"-DCPM_libdwarf_SOURCE=<폴더>"`로 넘깁니다(따옴표까지 써야 합니다).
