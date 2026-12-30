# TT-Metalium, TT-NN, TT-LLK and TT-Train on Windows

This branch is the port of [tt-metal](https://github.com/tenstorrent/tt-metal) to **Windows 11, for the
[tt-wind](https://github.com/SoakLab/tt-wind) driver** and Blackhole p100 and p150 cards. A community project, not made or
supported by Tenstorrent. [한국어](README.ko.md)

**[What this fork changed, and how it works](changes.md):** all changes since the fork, for Windows and for speed and
precision, each explained in detail.

**Packages:** TT-NN, the compiler for the card and TT-Train are in the
[releases](https://github.com/SoakLab/tt-metal/releases), so nothing has to be built for them. Three more ports go with them:
[TT-Forge](https://github.com/SoakLab/tt-forge/tree/windows/windows), which runs models of PyTorch, JAX and ONNX without rewriting them,
[tt-exalens](https://github.com/SoakLab/tt-exalens), a debugger for the card, and
[TT-Lang](https://github.com/SoakLab/tt-lang), for writing your own kernels in Python.

| Part | What it is | On Windows |
|---|---|---|
| TT-Metalium (`tt_metal/`) | programs for the cores of the card, in C++ | works |
| [TT-NN](#tt-nn) (`ttnn/`) | matrix and neural network functions, for Python and C++ | works |
| [TT-LLK](#tt-llk) (`tt_metal/tt-llk/`) | the code that drives the matrix and vector units of one core | works, and so do its tests |
| [TT-Train](#tt-train) (`tt-train/`) | training of models, for Python | works on one card |

- [Versions that belong together](#versions-that-belong-together)
- [Build](#build)
- [TT-NN](#tt-nn)
- [TT-LLK](#tt-llk)
- [TT-Train](#tt-train)
- [What has been tested](#what-has-been-tested)
- [What does not work](#what-does-not-work)
- [When something goes wrong](#when-something-goes-wrong)
- [Where it comes from, and licences](#where-it-comes-from-and-licences)

## Versions that belong together

[Which parts you need](https://github.com/SoakLab/tt-wind/blob/p100-p150/docs/which.md) shows how all the Windows ports fit together.

The parts are made for each other in exact versions. This port keeps upstream's pairs.

| Part | Version | Where it is named |
|---|---|---|
| Card firmware | 19.18 is the tested one. 19.5 and later leave 120 of the 140 cores of a p150a in use | |
| Driver | [tt-wind](https://github.com/SoakLab/tt-wind) 100.4.11.0, in place of Linux's tt-kmd | |
| tt-umd inside tt-metal | 0.9.20, the version of upstream's tt-metal, with the Windows port and one later change of upstream ([#4370](https://github.com/tenstorrent/tt-umd/pull/4370), 24 December: late answers of the firmware are thrown away) | `tt_metal/third_party/umd` |
| Compiler for the card (sfpi) | 8.7.0 | `tt_metal/sfpi-version` |
| Python | 3.13, 64 bit | |

The Python tools around it are a second set, apart from the tt-umd that is built into tt-metal:

| Set | tt-umd | tt-exalens | tt-smi |
|---|---|---|---|
| Upstream, for the tests of TT-LLK on Linux | 0.9.17 | 0.4.3 | 6.8.2 |
| This port | [0.9.20+windows1](https://github.com/SoakLab/tt-umd/tree/p100-p150) | [0.4.6+windows1](https://github.com/SoakLab/tt-exalens) | from the setup program of tt-wind, needs neither of the two |

tt-exalens 0.4.6 asks for exactly tt-umd 0.9.20, as 0.4.3 asks for 0.9.17. Other pairs do not fit.

## Build

**Needed:** the driver, Visual Studio 2022 Build Tools with the C++ workload, Python 3.13, Git, and WSL with Ubuntu for
step 2. Put the folder near the root of a drive, for example `C:\tt\tt-metal`: Windows refuses paths of more than 260
characters, and some here are long.

**Python must be 3.13,** also when newer versions are on the PC. `python` alone starts whichever version comes first in the
`PATH`, often the newest. So this guide names the version: `py -3.13`, or the full path. `py -0p` lists what is installed.
Python 3.14 and 3.15 were not tried, and the tests of TT-LLK cannot use them: they need fastnumbers 5.1.1, which has no
Windows package for them.

**1. Get the source.**

```bat
git clone --filter=blob:none -b p150-windows https://github.com/SoakLab/tt-metal.git
cd tt-metal
git submodule update --init --depth 1 tt_metal/third_party/umd tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors
```

**2. Build the compiler for the card.** Tenstorrent has it for Linux only. The scripts in [`sfpi/`](sfpi) get Tenstorrent's
sources of release 8.7.0 with [a small patch](sfpi/windows-host.patch) and build a compiler that runs on Windows. They
install nothing: all goes into `~/sfpi-win-8.7.0`. In WSL, in the folder `windows/sfpi`:

```bash
bash 1_fetch.sh
bash 2_build.sh binutils
bash 2_build.sh compiler
bash 3_package.sh
mkdir -p ../../runtime && cp -r ~/sfpi-win-8.7.0/dist/sfpi ../../runtime/sfpi
```

**3. Build TT-NN.** In a normal command prompt, in the folder of tt-metal. The first line also gets the sources of the
libraries, among them Boost (91 MB):

```bat
windows\configure_ttnn.cmd "C:\Program Files\Python313\python.exe"
windows\build_ttnn.cmd 8
```

The number is how many files are compiled at the same time. The build runs with low priority. At the end it puts
`_ttnn.pyd` into `ttnn\ttnn`.

**4. Make the packages,** if you want to install it elsewhere:

```bat
py -3.13 windows\make_wheel.py C:\tt\wheels
```

**Only the C++ part and its examples,** without Python:

```bat
windows\configure_metal.cmd "C:\Program Files\Python313\python.exe"
windows\build_metal.cmd 8 metal_example_add_2_integers_in_compute
```

## TT-NN

### Install

With the packages `ttnn` and `ttnn-sfpi` of the [releases](https://github.com/SoakLab/tt-metal/releases), nothing has to be built. Needed are the
driver, Python 3.13 and Microsoft's
[Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) (x64), which most PCs have.
Put both files into one folder, for example `C:\tt\wheels`:

```bat
py -3.13 -m venv C:\tt\venv
C:\tt\venv\Scripts\activate
pip install --find-links C:\tt\wheels ttnn==0.86.0.dev20261228+windows3

set PYTHONUTF8=1
set TT_METAL_CACHE=C:\tt\cache
python ttnn_hello.py
```

| Package | What is in it |
|---|---|
| `ttnn` | TT-NN with TT-Metalium inside, and the sources that are compiled for the card |
| `ttml` | [TT-Train](#tt-train). Only needed for training |
| `ttnn-sfpi` | the compiler for the card, a program of its own [under the GNU GPL](sfpi/PACKAGE.md). `ttnn` asks for exactly the version it needs, and pip installs it along |

Keep the folder of the environment short, at most 88 characters up to and with `site-packages`.

### Run from the source folder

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

It should print the number of cores and `Test Passed`. [`ttnn_hello.py`](ttnn_hello.py) is short and shows the whole way:
open the card, put two matrices on it, multiply, read the result.

Good to know:

- **The first run of a program is slow.** The code for the cores is compiled the first time it is needed and kept in
  `TT_METAL_CACHE`. Keep that path short.
- **Only one program at a time.** A second one waits until the first has closed the card.
- **The first program after a reset of the card** waits up to 40 seconds for its Ethernet.
- Upstream's `pyproject.toml` asks for numpy below 2. There is no such numpy for Python 3.13 on Windows, so this port is
  used and tested with numpy 2.
- `pip install ttnn` without the folder does not work on Windows. PyPI has the package for Linux only.
- PyTorch is not needed. Tensors can be made from numpy arrays, as in the example.
- The functions have the names and arguments of upstream. Its
  [documentation](https://docs.tenstorrent.com/tt-metal/latest/ttnn/index.html) holds here too.

## TT-LLK

Nothing to build: it is compiled together with each program for the card. The tests need a Python environment of their
own, because they talk to the card without tt-metal.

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

`C:\tt\wheels` is the folder with the two wheels from the [fork of tt-exalens](https://github.com/SoakLab/tt-exalens).

```bat
rem compile only, without a card
python -m pytest --compile-producer -q -n 4 test_matmul_unpack_tilize.py

rem run on the card
python ..\..\..\..\windows\llk_tests.py -q test_matmul_unpack_tilize.py
```

**Always run them on the card with [`llk_tests.py`](llk_tests.py).** tt-exalens does not know the lock with which tt-metal
marks a card as in use. Without the lock, a test switches off a core that another program is calculating with. The
script takes the lock, waits if it has to, and passes the rest on to pytest.

A test with a mistake in it can hang the core. Then neither the tests after it nor any other program can calculate on the
card until it is restarted. The script stops at such a test, says which one it was, and restarts the card before another
program gets it.

Each new compilation deletes what an earlier one has left. To keep it, set `RUNNER_TEMP` to another folder.

## TT-Train

It trains models on the card: the forward pass, the gradients and the optimizers (AdamW, SGD) all run there. The Python package
is called `ttml`. Install it into the environment of TT-NN, from the same folder of wheels:

```bat
pip install --find-links C:\tt\wheels ttml==0.86.0.dev20261228+windows3
python ttml_hello.py
```

[`ttml_hello.py`](ttml_hello.py) trains a small network in some seconds and prints `Test Passed`. The models that come with
the package (`ttml.models`: GPT-2, Llama, Qwen3, DeepSeek) and its trainers need more libraries: `pip install "ttml[models]"`.

From the source folder, add `C:\tt\tt-metal\tt-train\sources\ttml` to `PYTHONPATH`. Its C++ part is inside the module of TT-NN
(`_ttnn.pyd`), so there is nothing more to build. On Linux it is a file of its own.

This branch also changes TT-Train itself, for Linux as well:

- Attention over long sequences keeps its precision. The running sums are kept in 32 bits.
- Gradients of frozen weights are not computed any more. With LoRA those are most of the matrix products of the backward pass.
- Attention, the cross entropy loss and the gradient of the bias take less time.

## What has been tested

On one PC with one p150a (firmware 19.18, 120 cores of which 110 calculate, tt-wind 100.4.8.0 and, since windows2,
100.4.11.0, PCIe Gen4 x4, Windows 11), with this version (0.86). The rows marked "29 December" ran with a build of that day.
After it the matrix products, results in BFP4 and the copies in the memory of the PC changed, and their tests were run again. From windows2 to windows3 only the attention changed:

| Part | What was run | Result |
|---|---|---|
| TT-NN, windows3 | 18 test files of attention, all but one of them Tenstorrent's | 380 passed, 12 skipped |
| TT-NN, windows2 | 25 test files of matrix products, most of them Tenstorrent's | 2,457 passed, 10 failed ([below](#what-does-not-work)), 2 failed as upstream expects, 531 skipped |
| TT-NN, windows2 | 11 test files around [the latest corrections](changes.md#12-corrections-in-tt-nn): transposed tiles, `untilize`, `reshape`, `repeat`, `embedding`, attention one token at a time, sharded tensors | 2,857 passed, 6 failed ([below](#what-does-not-work)), 8 failed as upstream expects, 21 skipped |
| TT-NN, windows2 | 105 tests of results in BFP4 that are rounded | all passed |
| TT-NN, 29 December | 106 test files of Tenstorrent: convolutions, normalizations, matrix products, pooling, reductions, attention | 12,372 passed, 193 failed as upstream expects, 1,602 skipped. 109 failed in 12 files, and one file needs a package that is missing ([below](#what-does-not-work)). Version 0.81 fails all of them in the same way, except two cases of a new test, and 15 more |
| TT-NN, 29 December | 119 operations, each against the PC in FP64, alternated twice with version 0.81 | median 1.05 times as fast, none less exact. Element-wise functions 2.3 to 5.9 times, conversion to BFP8 17 to 20 times, FP32 softmax exact to 7.7e-8 instead of 1.4e-3 |
| TT-LLK | 1,251 tests: two from each of 750 test functions for Blackhole | 1,141 passed, 1 failed as upstream expects, 108 skipped, 1 failed (below) |
| TT-Train | the tests of attention, masks, frozen weights and GPT-2 | all passed |
| TT-Train | attention and the cross entropy loss against FP64 | [the changes](changes.md#7-attention-that-stays-precise) give the numbers |
| TT-NN on simulated cards | 12 operations on grids of 130, 120, 110 and 110 cores (the last with a missing middle column) | all programs were made and sent; a simulated card does not calculate |

Version 0.81 also passed: 14 example programs of TT-Metalium; matrix products up to 8192 x 8192 against the PC, 120 to 128
TFLOPS in short runs (HiFi4); 32.2 GB of the card's memory filled and read back; the AI model multilingual-e5-base,
rewritten for TT-NN, 3500 to 4100 sentences a second.

Not tested: p100, p300, several cards, Windows 10, runs of more than a few hours, language models that write text, the
rest of TT-NN's functions one by one.

## What does not work

- Tensors with transposed tiles (`ttnn.Tile((32, 32), transpose_tile=True)`) in anything but matrix products, `ttnn.untilize` and
  `ttnn.reshape`: most operations stop with an error. [Without this fork they give wrong values](changes.md#12-corrections-in-tt-nn).
- What upstream has for Linux only: the profiler (Tracy), several PCs together, the simulators, some tools.
- PyTorch models as they are, with this package alone. [TT-Forge for Windows](https://github.com/SoakLab/tt-forge/tree/windows/windows)
  runs them on top of it without rewriting, and
  [TT-Lang for Windows](https://github.com/SoakLab/tt-lang/tree/windows/windows) is for writing your own kernels in Python.
- Tests of Tenstorrent that fail on this card. Each was run with version 0.81 in the same state too:
  - With version 0.81 in the same way:
    - `test_softmax.py`: 72 cases with BFLOAT8_B input, and `test_softmax_large_kernel_block_size`. The 72 compare with
      softmax of the BF16 input. With inputs from -1000 to 1000, BFP8, where 16 numbers share an exponent, moves the
      largest value of 56 to 62% of the rows. Against softmax of the BFP8 values that the card holds, the result is right
      (PCC 0.99999).
    - `test_matmul.py` 7 (8 on 29 December), `test_distributed_layernorm_sharded.py` 4, `test_reduction.py` 4, `test_addmm.py` 1,
      `test_ema.py` 1, `test_moe.py` 1, `test_reduction_program_cache.py` 1: errors above their limits.
    - `test_reduction_mean.py` 8, `test_row_major_reduce.py` 4, `test_sum.py` 2: version 0.81 fails these and 15 more.
  - `test_batch_norm.py`: two FP32 cases are 1.9e-6 off where 1e-6 is allowed. Version 0.81 has no such test.
  - `test_linear.py`: two cases that multiply one number by 32 are 0.49 and 0.52% off where 0.47% is allowed. They pass
    without [this fork's 32-bit sums](changes.md#3-matrix-products-in-steps), which cost 0.01 points of exactness where
    there is next to nothing to sum. With other random numbers of this size Tenstorrent's way is over the limit in 45 of
    150 cases, and this version in 60.
  - `test_untilize.py`: 4 cases with BFLOAT8_B. They take new random numbers each time and allow a difference of 0.025 plus 5%;
    numbers above 4 in BFP8 can be off by 0.031. The values from the card equal those of the PC bit for bit.
    `test_untilize_with_unpadding.py`: 2 cases expect other words in the error for an empty tensor on the PC. Tenstorrent's
    unmodified version of 28 December gives the same values and the same words.
  - `test_eltwise_softmax_in_place.py` needs the package IPython, which was not installed here.
- Tests of TT-LLK: `test_sfpu_ternary_approx_after_lreg_clobber` with Float16_b and a 16-bit destination gives 2.2e-8
  where its limit, measured by upstream with PyTorch 2.9.1, allows no rounding step at all. This PC has PyTorch 2.16, and
  the inputs are random; that this is the reason is a guess. Version 0.81 passes its older test.
- The shortcut `perf_data/latest` of the performance reports of TT-LLK can be made only by an administrator or in the
  developer mode of Windows (found with version 0.81). The reports themselves are written.

## When something goes wrong

| What you see | What to do |
|---|---|
| `Cannot create file`, `Failed to rename temporary file`, `C1083`, or a header that exists is not found | A path is longer than 260 characters. Use shorter folders for the source and for `TT_METAL_CACHE` |
| A function works, but is much slower than expected | Look for the messages above. TT-NN sometimes falls back to a slower way when a program for the card could not be compiled |
| Wrong results after changing between an older and a newer tt-metal | Run `ttwind-info reset`. Each closes other ways into the memory of the card, and they stay closed until a reset |
| The program waits and does nothing | Another program has the card. `tt-smi` shows which one |
| The card does not answer | `ttwind-info status` and `ttwind-info check` say what the driver sees. `ttwind-info reset` starts the card again |

## Questions and problems

Please [open an issue](https://github.com/SoakLab/tt-metal/issues) in this repository, in English or Korean. Tenstorrent does not support this port. It helps to give
the command, the whole error text and the versions of Windows, of the driver and of the packages.

## Where it comes from, and licences

- tt-metal is Tenstorrent's. Most of the port to Windows was written by
  [InputNamePlz](https://github.com/InputNamePlz/tt-metal). This fork adds the p150, firmware 19.18, the connection to the
  tt-wind driver and these pages.
- tt-metal and the changes are under the [Apache License 2.0](../LICENSE). See also
  [LICENSE_understanding.txt](../LICENSE_understanding.txt).
- The compiler of step 2 is GCC and binutils, under the GNU GPL 3 with GCC's runtime library exception.
  `sfpi/windows-host.patch` changes files of GCC and is under the same licence. The compiler is not part of this
  repository.
- The wheel of TT-NN holds the libraries that are linked into it. Their licences are in its folder `licenses`. One of them,
  libdwarf, is under the LGPL 2.1. It is unchanged. To use TT-NN with a libdwarf of your own, build from this source:
  `configure_ttnn.cmd` takes the folder of a changed copy as `"-DCPM_libdwarf_SOURCE=<folder>"`, with the quotes.
