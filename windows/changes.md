# What this fork changed, and how it works

This is the **Windows port** of tt-metal. [The guide](README.md) says how to use it. This page lists all that was changed after the fork and explains the methods, so that anybody can use, change and improve them. [한국어](changes.ko.md)

## Where it starts

| | From | What it added |
|---|---|---|
| 1 | [Tenstorrent](https://github.com/tenstorrent/tt-metal), 17 October 2026 (0.81.0.dev20261017), and again 28 December 2026 (main `4122f9e3f5`, 0.86.0.dev20261228) | TT-Metalium, TT-NN, TT-LLK, TT-Train, for Linux |
| 2 | [InputNamePlz](https://github.com/InputNamePlz/tt-metal), 74 commits up to 18 October 2026 (`7c8c884d78`) | most of the port of TT-Metalium to Windows |
| 3 | **This fork**, since 26 December 2026 | what this page describes. On 29 December 2026 it took Tenstorrent's main again (`75728b6982`); where Tenstorrent has since made the same as this fork, this fork uses Tenstorrent's, and the sections say so |

To see the difference to Tenstorrent's code yourself: `git diff 4122f9e3f5 p150-windows` (540 files).

## Overview

| Area | What is different now | Also for Linux |
|---|---|---|
| **Windows** | [TT-NN's Python module, TT-Train and the tests of TT-LLK build and run](#1-windows). Build from a fresh clone, compiler for the card as a Windows program, packages | no |
| **Windows** | [Programs end cleanly](#1-windows) when the PC slept or the card was reset, and with the debug servers on | no |
| **Driver** | [Task Manager shows load and memory of the card](#1-windows), through tt-wind | no |
| **Firmware 19.18** | [The right ports of the memory chips](#2-memory-ports-of-newer-firmware): now Tenstorrent's | yes |
| **TT-NN** | [Faster choices for matrix products](#3-matrix-products-in-steps) on grids that do not divide the matrix, and when each core has one column of tiles of the result | yes |
| **TT-NN** | [`ttnn.precise`](#4-products-in-fp32-and-fp64): products in FP32 and FP64 about as exact as those of a processor, and more exact ones in FP16 | yes, but tt-winblas is for Windows |
| **TT-NN** | [`ozaki_matmul` shares its reads and slices](#4-products-in-fp32-and-fp64): Tenstorrent's exact FP32 product, 1.3 to 3 times as fast if all sizes are 1024 or more | yes |
| **TT-NN** | [Right results for convolutions with much padding or dilation, for `ozaki_slice_weight` after a minimum, `topk` or `sort`, and for tensors next to the output of pooling; rows of 32-bit numbers picked by index](#12-corrections-in-tt-nn) | yes |
| **TT-NN** | [A program descriptor can be used again](#5-using-a-program-again) for other tensors | yes |
| **TT-Train** | [The backward pass of attention reads keys and values once for several rows](#6-attention-that-shares-its-reads) | yes |
| **TT-Train** | [Attention stays precise over long sequences](#7-attention-that-stays-precise) | yes |
| **TT-Train** | [Causal masks are recognized](#8-causal-masks), [the loss keeps what it knows](#9-a-loss-that-keeps-what-it-knows), [frozen weights cost nothing](#10-frozen-weights) (now Tenstorrent's) | yes |
| **TT-LLK** | [Tests never start a core with a half loaded program](#11-tests-of-tt-llk): now Tenstorrent's; the tests run on Windows | yes |

All times below were measured on one Blackhole p150a (firmware 19.18, 120 cores, 110 of them for calculations, PCIe 4.0 x4), except those of section 3 (firmware 18.10, 140 cores, 130 of them for calculations). The times and errors of TT-Train were taken with this branch's own build. *Built* means that it is in this branch. *Described* means that it follows from the rest and is written down so that it can be built, but nobody has measured it here. A description is no permission from others: some variations may be covered by patents that are older than this page.

## 1 Windows

**One file for TT-NN.** A static library of Windows cannot pass 4 GiB, and one with every operation of TT-NN does. So each operation is a static library of its own, and all are linked into `_ttnn.pyd`. TT-Train's module `_ttml` goes into the same file: both then have the same device manager and the same types. On Linux they stay separate.

**Build from a fresh clone.** `get_boost.py` fetches Boost and unpacks the parts that are needed. The scripts in `sfpi/` build GCC and binutils for the card as Windows programs, with a small patch. The build leaves no folder names of the PC in the files. `make_wheel.py` makes packages with all licences.

**When the device is gone.** A program that waits for a result looks only at the memory of the PC. If the PC slept in the meantime, nothing there ever changes again, and it waited for ever. Now it reads from the device itself once a second while it waits (if a time limit for operations is set, the check for that does it). That fails if the device is gone, and the program ends with a message. The next one calculates correctly.

**Threads at the end.** The debug servers are stopped while the process ends. In a DLL Windows has ended all other threads by then, and `std::async`, which needs some, fails: programs that had done everything right ended with 0xC000000D. Now the handle of the thread is waited for.

**Load and memory in Task Manager.** Programs give out the memory of the card and start its cores without the driver, so only they know how busy it is. One dispatch core counts that time anyway. A thread reads the counter twice a second and sends the share, with the allocated memory, to the driver. It only reads, and it ends by itself with drivers that are too old.

*Described*: the same through a shared memory instead of the driver; load for each core, each data link or each program; warnings when the clock is lowered; a time after which a waiting program looks at the device that depends on how long the last programs took.

## 2 Memory ports of newer firmware

*Now Tenstorrent's.* Tenstorrent's code has done what this section describes since 14 December 2026 ([#66494](https://github.com/tenstorrent/tt-metal/pull/66494)), also for cards with a memory chip switched off, and this fork uses it instead of its own of the 0.81 port.

A memory chip of the card can be reached through several ports. The firmware's own program for each memory chip uses one of them. Since 19.12 that is another one than before for four of the eight chips, and telemetry entry 72 says which, with 4 bits for each chip. Software with fixed ports then writes over it: memory chips stop answering, and results are wrong.

Now the table of the card has both sets of ports, and the telemetry decides. Chips that are switched off, and those with the same port in both sets, do not count. If the entry is missing, everything stays as before. If it names a port of neither set, or if the chips disagree, the program stops instead of guessing. This follows the change that Tenstorrent made for the same firmware.

The debug servers keep away from the cores of the memory chips on which the firmware runs its own program. Their buffers would have landed on it.

*Described*: choosing ports by load, or by the distance to each core, from what the telemetry leaves free.

## 3 Matrix products in steps

A product A B is computed in steps along the inner size: in each one a block of A and one of B is sent to the cores, and the product is added to the sums. Few wide steps cost less than many narrow ones, as long as there is room in the memory of the cores.

*Built* (`matmul_program_config.cpp`):

- **Grids that do not divide the inner size.** The automatic choice for a two-dimensional grid went back to steps of one tile if the number of core columns does not divide the inner size. With 11 or 13 columns that is so for nearly all usual sizes. Now it takes the widest divisor of the inner size, in tiles, that is not wider than the share of one core (rounded up) and fits in its memory, for matrices that lie in DRAM. It was 1.06 to 1.19 times as fast as steps of one tile (1024 to 4096 in all three sizes, BF16, HiFi4). With transposed grids the wrong number of cores was tested before.
- **One tile of N on each core.** If one matrix is sent to all cores and each of them has a single column of tiles of the result, there is little to compute in a step. If the inner size can be divided by four tiles and the matrices lie in DRAM, it now takes four tiles a step. Four tiles a step instead of two were 1.29 to 1.45 times as fast (32 to 256 x 2048 to 4096 x 2048 to 4096, BF16, HiFi4). With two or more columns they were up to 9% slower, so those keep two.
- `long_matmul`, an example program for measuring, can run on one chosen grid.

*Described*: a choice by an estimate of the time from the bandwidth of the memory, the time to start a step and the time to compute a tile, for all divisors; different widths for the first and the last steps; the same for matrices that lie in the memory of the cores; the best choice of an earlier run kept in a file; blocks that are sent while the last one is still computed.

## 4 Products in FP32 and FP64

*Built* (`ttnn/ttnn/precise.py`). `ttnn.matmul` is right to two or three digits. `ttnn.precise.matmul` is about as exact as a processor. It takes tensors of FP32, BF16, BFP8 and BFP4, changes them to FP32 tiles in DRAM, fills them up with zeros to whole tiles, and returns an FP32 tensor; or NumPy matrices of FP16, FP32 and FP64 of any size. With `to_device` matrices stay on the card, in FP64 too, as their bits.

The products come from [tt-winblas](https://github.com/SoakLab/tt-winblas). FP32 and FP64 numbers are cut into slices of 6 bits, which the matrix unit multiplies without an error, and the sums are put together exactly. FP16 is multiplied as it is, and the bit that the matrix unit ignores is multiplied separately; the error is up to about three times that of a processor. [The method in detail](https://github.com/SoakLab/tt-winblas/blob/main/docs/details.md) explains everything, with the part for TT-NN and TT-Metalium in section 15, and many variations.

*Described*: the same inside `ttnn.matmul`, `ttnn.linear`, reductions, convolutions and statistics, with the number of slices as a setting next to the math fidelity, on matrices that lie in the memory of the cores, in batches, and on a mesh of cards.

**`ozaki_matmul` that shares its reads and slices.** *Built* (`ozaki_matmul_streaming_program_factory.cpp`, `ozaki_mm_grid_reader.cpp`, `ozaki_grid_blocks.hpp`). Tenstorrent's `ttnn.experimental.ozaki_matmul` ([#68737](https://github.com/tenstorrent/tt-metal/pull/68737), 21 December 2026) multiplies FP32 matrices in slices, too. Each core read the rows of A and the columns of B of its own block of the result, and cut them into slices, for itself. With many cores the same tiles were read and cut again and again.

Now a rectangle of cores works on neighboring blocks of the result at once. The cores of a row of the grid need the same part of A, those of a column the same part of B. They take turns: each core reads and cuts the part of its own turn and sends the slices to the others, and the reads for its next turn run meanwhile. All cores cut at the same time, once in as many turns as the row or the column has cores, so the cutting is divided among them as well.

B is also cut faster. The largest number of a column, its power of two and the slices are now found in one pass in the registers of the vector unit. They went through the registers of the matrix unit three times before. The slices are the same to the last bit, also for zeros, denormals and the largest numbers.

Whichever way has the shorter estimated time is taken, from costs measured on the card. Small and narrow products keep Tenstorrent's way, and so do sets of cores that are not a rectangle.

| Time in ms, B cut each time / B cut before | Tenstorrent's | Shared |
|---|---|---|
| 1024 x 1024 x 1024 | 0.58 / 0.41 | 0.19 / 0.20 |
| 2048 x 2048 x 2048 | 1.61 / 1.25 | 0.89 / 0.83 |
| 4096 x 4096 x 4096 | 8.94 / 7.58 | 5.43 / 5.23 |
| 8192 x 8192 x 8192 | 68.7 / 58.4 | 42.8 / 41.5 |

The errors are as before, at most 5e-8 of \|A\|\|B\| for random numbers. For 41 shapes the median was 1.6 and 1.5 times as fast, and none was slower beyond the noise of the PC.

*Described*: one core of each row and column that reads for all others, or a ring in which the parts go from core to core; slices that are cut one turn ahead; slices of a weight that stay in the memory of the cores for many products; grids chosen so that they divide the matrices; several rectangles that each take a part of the inner size and add up their results; the same for slices of other widths and formats, for FP64, for transposed and symmetric matrices, and for several cards; a check of the result that multiplies the sizes of the numbers in the same turns.

## 5 Using a program again

*Built* (`ProgramDescriptor.set_common_runtime_args`). To describe a program in Python takes the PC longer than the card needs to run it. `kernels` returned copies, so a descriptor could not be used for other tensors. Now the common arguments of a kernel, such as the addresses of tensors, are replaced in place, by as many as there were, and the finished program is found again in the cache.

*Described*: the same for the arguments of single cores, for sizes that a kernel reads as arguments instead of constants, and for lists of programs that are started one after the other.

## 6 Attention that shares its reads

`scaled_dot_product_attention` has a new argument, `is_causal`. No mask still means a causal one; with `is_causal=False` every token sees all others, as image and video models need it.

Without a causal mask each row of queries Q needs all keys K and values V, and in the backward pass each row of K and V needs all of Q and of the incoming gradient dO. Kernels that work on one row of tiles at a time read all of the other side again for each row: 76 GB for 56 heads of 9216 tokens. Then the memory decides the time, not the calculation.

**Forward:** *Tenstorrent's.* Its new kernel ([#61884](https://github.com/tenstorrent/tt-metal/pull/61884), 14 December 2026) gives each core a chunk of rows of Q of several heads and reads each chunk of K and V once for all of them. The 0.81 port of this fork had its own kernel that did the same for the rows of one head. Tenstorrent's is faster, so this fork uses it:

| Forward, 56 heads of 128, 9216 tokens, no mask | 0.81 port | Tenstorrent's kernel |
|---|---|---|
| Time | 75.3 ms | 57.9 ms |

**Backward:** *Built* (`sdpa_bw_q_rows_compute_kernel.cpp`, `sdpa_bw_kv_rows_compute_kernel.cpp`). Without a causal mask Tenstorrent's kernels still read the other side once for each row; its open change [#70167](https://github.com/tenstorrent/tt-metal/pull/70167) groups rows only with a causal mask. Here the kernel for the gradient of Q shares one stream of K and V among 8 rows of Q, and the one for the gradients of K and V shares one stream of Q and dO among 8 rows of K and V. They take self-attention without a causal mask and without a gate, when all gradients are needed; everything else keeps Tenstorrent's kernels. `TTML_SDPA_BW_ROWS` sets 4, 8, 12 or 16 rows, or 1 for Tenstorrent's kernels. It is read once in a program.

| Backward, 56 heads of 128, 9216 tokens, no mask | Tenstorrent's kernels | Shared reads |
|---|---|---|
| Time | 400.7 ms | 189.2 ms |

Each pair of tiles is computed as in Tenstorrent's kernels. Against FP64 the gradients are off by 2.2e-3 from 1024 to 9216 tokens.

*Described*: one core that reads K and V and sends them to all cores of its row, its column or the whole grid; chunks that go from core to core in a ring; several heads that share values (grouped queries); K and V that stay in the memory of the cores; rows of several sequences with the same K, as with a common beginning or several answers; a number of rows from the bandwidth and the time to compute; the same for cross attention, for windows, for sparse patterns, and for keys and values that are kept from earlier steps; several cards, each with a part of K and V.

## 7 Attention that stays precise

The sums of attention are scaled anew after each chunk of K and V. A small error in each step grows with the length of the sequence. Tenstorrent's new kernels had such errors: against FP64 the output of 4096 tokens was off by 2.1% and the gradients of 9216 tokens by 3.8%.

- **Forward:** *Tenstorrent's correction*, taken as it is from its approved change [#69345](https://github.com/tenstorrent/tt-metal/pull/69345). The factor exp(scale x (old largest - new largest)) is computed with the accurate exp, the sums of the exponentials are unpacked straight to the 32-bit destination registers and added up on the vector unit, and the logsumexp fills every column of its tile. The 0.81 port of this fork had made the first two changes the same way.
- **Backward:** *Built.* P = exp(S - logsumexp) needs the logsumexp in 32 bits. Through the source registers it kept 19 bits, always rounded towards zero, and every P came out too large by about logsumexp x 2^-11. Now its buffer is unpacked to the destination registers and copied, since every column holds it (Tenstorrent's issue [#70398](https://github.com/tenstorrent/tt-metal/issues/70398)).

| Error against FP64 | Tenstorrent's kernels | Now |
|---|---|---|
| Output, 4096 tokens | 2.1% | 0.23% |
| Gradients, 1024 tokens | 0.28% | 0.22% |
| Gradients, 4096 tokens | 1.4% | 0.22% |
| Gradients, 9216 tokens | 3.8% | 0.22% |

(Heads of 128, BF16, no mask; 8 heads for the output and 1 for the gradients.) The times differ by no more than they do from one run to the next.

A related fault was found in the 0.81 port: a broadcast that was set up for one path through the unpacker and then took the other one made a core wait for ever. Tenstorrent's `unary_bcast_init` now picks the path from the format of the buffer, as the broadcast itself does, and a test finds every kernel of TT-Train that picks it by hand.

*Described*: sums in two FP32 numbers; scaling only when the largest score changes, or by powers of two, which are exact; the largest score of the whole row found first, in a pass of few bits; the products P V in FP32 with slices as in section 4.

## 8 Causal masks

*Built.* A mask with ones on and below the diagonal and zeros above, as `build_causal_mask()` makes it, is recognized when it is made from a NumPy array, and marked. Attention then takes its causal mode: blocks above the diagonal are neither read nor computed, and long and short rows are paired so that all cores have the same work. Writing a new value into the tensor takes the mark away. The results are bit for bit those of the causal mode without a mask. They differ by 0.2 to 1% from those with the mask read as a tensor. A training step of GPT-2 small (batch 8, 1024 tokens) took 211 ms instead of 272 ms.

*Described*: the same for band, block and padding masks, with the first and last block of each row in a table; for a mask that is the product of a causal and a padding one; recognizing on the card.

## 9 A loss that keeps what it knows

*Built* for the cross entropy loss:

- The forward pass finds the largest value and the sum of the exponentials of every row anyway. It writes the largest value (BF16) and 1 / sum (FP32) into two small tensors, and the backward pass reads those instead of reading all numbers twice more. The result is the same bit for bit.
- The gradient that the loss itself gets is mostly one number. If it is a single BF16 value, the kernel multiplies 1 / sum by it once for each row, and the writer takes scale x gradient off at the target, instead of a multiplication of 412 million numbers afterwards. The result is the same bit for bit if the value is 1 or a power of two; otherwise it is rounded in another order.

With 8 x 1024 tokens and 50,304 words the backward pass takes 10.0 ms instead of the 18.5 ms of Tenstorrent's kernels; the forward pass takes 5.3 ms as before. Tenstorrent has no such change yet, so this fork moved its own onto the new code.

Also *built*: the gradient of the bias of linear layers is summed with TT-NN's reduction, in 0.04 instead of 0.12 ms for 8192 x 768 (measured in the 0.81 port), with the same result bit for bit.

*Described*: the same for other losses (label smoothing, focal loss, distances between distributions, sampled words), for normalizations and for softmax layers inside a model; keeping such numbers in the memory of the cores.

## 10 Frozen weights

*Now Tenstorrent's.* Operations computed the gradients of all their inputs. When only small added matrices are trained (LoRA), the large ones are frozen, and each of their gradients is a whole matrix product that nobody uses. The 0.81 port made `linear`, `matmul`, `mul` and SwiGLU compute only what is kept. Tenstorrent did the same on 10 December 2026 ([#61837](https://github.com/tenstorrent/tt-metal/pull/61837)), for more operations, and this fork uses that.

*Described*: the same for all operations, found once for the whole graph before the first step; inputs that only a frozen gradient would need are not kept either.

## 11 Tests of TT-LLK

*Now Tenstorrent's.* The tests noted the programs of the cores as loaded before they loaded them. When one was missing, the next test started the cores with what was there; they waited for each other for ever, and no program could use the card until it was reset. The 0.81 port looked for all files before the device was touched and noted them after they were loaded. Tenstorrent's tests have since got the same guards, and this fork keeps only the paths and program names of Windows. The tests run on Windows: of 1,251 on the new version 1,141 passed, one failed as Tenstorrent expects, 108 were skipped, and one missed a limit of zero rounding steps that Tenstorrent measured with another version of PyTorch ([results](README.md#what-has-been-tested)).

## 12 Corrections in TT-NN

**Convolutions cut into slices.** *Built.* A convolution that does not fit into the memory of the cores is computed in slices of the output. With much padding or dilation, a slice can need the whole input. TT-NN took such a slice for the only one and left out a step that the others need, the rounding of its width up to whole tiles. If the width was not a multiple of 32, most of the output was wrong, without an error. The convolution with dilation 36 in DeepLabV3 is an example. Now a slice is the only one if it covers the whole output. The same holds for transposed convolutions. Upstream has the fault too; [a correction](https://github.com/tenstorrent/tt-metal/pull/70602) with the same idea is open there.

**Rows picked by index.** *Built.* `ttnn.embedding` took tables in BFLOAT16 only, so numbers of 32 bits had to be shortened to 16 first. Tables in FLOAT32, INT32 and UINT32 now work. Their rows are copied as they are and put into tiles afterwards. For BFLOAT16 nothing has changed.

**Slices for `ozaki_matmul` after other operations.** *Built.* `ttnn.experimental.ozaki_slice_weight` cuts a matrix into slices once for many products. It finds the largest value of each column with a vector instruction that sorts two numbers, whose direction is a setting of the vector unit. `ttnn.min`, `ttnn.topk` and `ttnn.sort` leave that setting turned around, and the slicing did not set it back: the product of a weight sliced after one of them was off by 1.3e-2, 2.2e-2 or 1.4e-4 instead of 6.5e-8, without an error. Now the slicing sets it back first, as every operation of TT-NN does in its own setup. Upstream has the fault too.

**What comes after the output of pooling.** *Tenstorrent's correction*, taken from its open change [#65460](https://github.com/tenstorrent/tt-metal/pull/65460) ([#65096](https://github.com/tenstorrent/tt-metal/issues/65096)). With a number of channels above 8 tiles that is not a multiple of 8 tiles, such as 384, the last block of channels of `max_pool2d`, `avg_pool2d` and `grid_sample` wrote a whole block, past the end of the output, over whatever tensor came next. In the new version a sharded grid of `grid_sample` lies there: 8 of Tenstorrent's tests of it failed on a p150a, and all 224 pass with the correction.

## All commits

`git log --oneline 7c8c884d78..p150-windows` shows them too, with those of Tenstorrent that came with the merge.

| Commit | What it does |
|---|---|
| `54cd0c715a` | conversions that MSVC asks for in the examples; the tt-umd with p100 and p150 |
| `decd3156ff` | TT-NN's Python module on Windows |
| `abbb331f1b` | matrix product: wide steps on every grid |
| `dd9ee2db13` | `long_matmul` on one chosen grid |
| `ebab27f193` | matrix product: four tiles a step if each core has one column of the result |
| `13b92bbce3` | the tt-umd from the fork that has its commit |
| `5175df0045` | load and memory for tt-wind and Task Manager |
| `a4c459aeae` | memory ports of firmware 19.12 and later |
| `decb053da8` | the check tools on Windows |
| `0b67f7a85c` | a program ends when its device is gone |
| `7712f7ba02` | the tests of TT-LLK on Windows |
| `fda91cb739` | no core starts with a half loaded program |
| `d4635f0495` | guide, build scripts, the compiler for the card, first program |
| `66f86a487a` | build from a fresh clone, packages |
| `214f8531f2` | debug servers end cleanly |
| `33137a3716` | TT-Train on Windows; `TTML_BUILD_EXAMPLES` and `TTML_DOWNLOAD_DATA` for a build without the examples and their data |
| `3bedd31287` | causal masks are recognized |
| `c689af649a` | cross entropy: the backward pass starts from what the forward pass found |
| `75de172648` | attention stays precise over long sequences; `is_causal` |
| `972c948d0a` | logsumexp in 32 bits in the backward pass |
| `2ff6f8fba8` | `TTML_SDPA_FIDELITY` |
| `46a796faa9` | attention forward: shared reads |
| `e22fb5b31f` | attention forward: sums by the packer |
| `c58b70f647` | gradient of the bias with TT-NN's reduction |
| `de46be1c21` | cross entropy: the gradient inside the kernel |
| `eda04de87e` | one way to set up the broadcast |
| `fe8c02af90` | frozen weights; attention backward: shared reads |
| `5030a489d4` | TT-Train as a package |
| `e98b7ab599` | `set_common_runtime_args` |
| `329c5bf2af` | `ttnn.precise` |
| `cfa773a0a5` | the guide says what is not published yet |
| `7d85a4d45c` | this page |
| `9677b56f20` | the guide names the published packages |
| `5ca73044ad` | convolutions in slices; `ttnn.embedding` with 32 bits |
| `75728b6982` | Tenstorrent's main of 28 December 2026 (0.86); from here on `46a796faa9`, `e22fb5b31f`, `a4c459aeae` and `fda91cb739` give way to Tenstorrent's own, and so do the frozen weights of `fe8c02af90`; `TTML_SDPA_FIDELITY` (`2ff6f8fba8`) is left out |
| `55df130702` | the host code that Tenstorrent added since October, on Windows |
| `58469bb28b`, `b23698e1b1` | the compiler for the card 8.7.0 on Windows |
| `e12201f664`, `8fef9524d0`, `9bdbbdcfdc` | TT-Metalium and TT-NN of the new version build with MSVC |
| `a791be98f1` | the tt-umd of the new version |
| `4b5f3788d1` | the tests of TT-LLK and the compiler 8.7.0 on Windows |
| `61b0f03140` | graph reports on Windows |
| `469fbda750` | `ozaki_slice_weight` after a minimum, `topk` or `sort` |
| `4052a4f86c` | attention: Tenstorrent's correction of the forward pass, the logsumexp read exactly in the backward pass; cross entropy moved onto the new code |
| `00d0fad31f` | attention backward: shared reads, moved onto the new code |
| `c7ec893d4c` | pooling does not write past its output (Tenstorrent's #65460) |
| `143bd5828a` | `ozaki_matmul`: cores share their reads and slices, faster slicing |

The kernels of attention and of the loss, the matrix product and TT-LLK are Tenstorrent's; this fork changed the parts named here. Keeping the running sums of attention instead of all scores is the idea of FlashAttention (T. Dao and others, 2022), which TT-Train already used.
