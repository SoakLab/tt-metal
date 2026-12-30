# What this fork changed, and how it works

This is the **Windows port** of tt-metal. [The guide](README.md) says how to use it. This page lists all that was changed after the fork and explains the methods, so that anybody can use, change and improve them. [한국어](changes.ko.md)

## Where it starts

| | From | What it added |
|---|---|---|
| 1 | [Tenstorrent](https://github.com/tenstorrent/tt-metal), 17 October 2026 (0.81.0.dev20261017), and again 28 December 2026 (main `4122f9e3f5`, 0.86.0.dev20261228) | TT-Metalium, TT-NN, TT-LLK, TT-Train, for Linux |
| 2 | [InputNamePlz](https://github.com/InputNamePlz/tt-metal), 74 commits up to 18 October 2026 (`7c8c884d78`) | most of the port of TT-Metalium to Windows |
| 3 | **This fork**, since 26 December 2026 | what this page describes. On 29 December 2026 it took Tenstorrent's main again (`75728b6982`); where Tenstorrent has since made the same as this fork, this fork uses Tenstorrent's, and the sections say so |

To see the difference to Tenstorrent's code yourself: `git diff 4122f9e3f5 p150-windows` (616 files).

## Overview

| Area | What is different now | Also for Linux |
|---|---|---|
| **Windows** | [TT-NN's Python module, TT-Train and the tests of TT-LLK build and run](#1-windows). Build from a fresh clone, compiler for the card as a Windows program, packages | no |
| **Windows** | [Programs end cleanly](#1-windows) when the PC slept or the card was reset, and with the debug servers on | no |
| **Windows** | [The PC copies data for the card 1.7 to 1.9 times as fast](#1-windows). Shows only where PCIe is faster than the old copy | no |
| **Windows** | [The card reads and writes a program's own memory](#1-windows), without the copy, with tt-wind 100.4.11.0 and an IOMMU. For memory that is transferred many times; off unless you ask for it | Linux has it |
| **Driver** | [Task Manager shows the load of the card](#1-windows), through tt-wind | no |
| **Firmware 19.18** | [The right ports of the memory chips](#2-memory-ports-of-newer-firmware): now Tenstorrent's | yes |
| **TT-NN** | [Faster matrix products](#3-matrix-products-in-steps): configurations chosen by their estimated time, results that leave while the next inputs arrive, activations in the same program: over 21 shapes the median is 1.16 times as fast in BF16 and 1.15 times in BFP8, the best 2.0 times, with smaller errors in BF16 | yes |
| **TT-NN** | [`ttnn.precise`](#4-products-in-fp32-and-fp64): products in FP32 and FP64 about as exact as those of a processor, and more exact ones in FP16 | yes, but tt-winblas is for Windows |
| **TT-NN** | [`ozaki_matmul` shares its reads and slices](#4-products-in-fp32-and-fp64): Tenstorrent's exact FP32 product, 1.3 to 3 times as fast if all sizes are 1024 or more | yes |
| **TT-NN** | [Right results for convolutions with much padding or dilation, for `ozaki_slice_weight` after a minimum, `topk` or `sort`, for tensors next to the output of pooling, and for five more cases; rows of 32-bit numbers picked by index](#12-corrections-in-tt-nn) | yes |
| **TT-NN** | [A program descriptor can be used again](#5-using-a-program-again) for other tensors | yes |
| **TT-NN** | [Attention over picked blocks on one card](#13-attention-over-blocks-on-one-card), for sequences of up to 218,016 tokens as in long videos; attention in LoFi no longer waits forever | yes |
| **TT-Train** | [The backward pass of attention reads keys and values once for several rows](#6-attention-that-shares-its-reads) | yes |
| **TT-Train** | [Attention stays precise over long sequences](#7-attention-that-stays-precise) | yes |
| **TT-Train** | [Causal masks are recognized](#8-causal-masks), [the loss keeps what it knows](#9-a-loss-that-keeps-what-it-knows), [frozen weights cost nothing](#10-frozen-weights) (now Tenstorrent's) | yes |
| **TT-LLK** | [Tests never start a core with a half loaded program](#11-tests-of-tt-llk): now Tenstorrent's; the tests run on Windows | yes |

All times below were measured on one Blackhole p150a (firmware 19.18, 120 cores, 110 of them for calculations, PCIe 4.0 x4), except the comparisons of steps of one, two and four tiles in section 3 (firmware 18.10, 140 cores, 130 of them for calculations). The times and errors of TT-Train were taken with this branch's own build. *Built* means that it is in this branch. *Described* means that it follows from the rest and is written down so that it can be built, but nobody has measured it here. A description is no permission from others: some variations may be covered by patents that are older than this page.

## 1 Windows

**One file for TT-NN.** A static library of Windows cannot pass 4 GiB, and one with every operation of TT-NN does. So each operation is a static library of its own, and all are linked into `_ttnn.pyd`. TT-Train's module `_ttml` goes into the same file: both then have the same device manager and the same types. On Linux they stay separate.

**Faster copies for the card.** tt-metal copies what goes to the card into a buffer that the card reads. On Linux it does so with instructions that write past the caches; MSVC does not define `__x86_64__`, so on Windows it fell back to `memcpy`. Now both do the same. Measured on a Ryzen 5 7500F with DDR5 memory, one thread, pieces of 2 KiB to 256 KiB: 10 to 12 GB/s before, 16 to 21 GB/s now. The link of the card we measure with (PCIe 4.0 x4, about 7 GB/s) is slower than either, so there the transfers take as long as before. We have not measured a faster link.

**The card reads a program's memory itself.** tt-metal can lend the memory of a tensor to the card, which then fetches the data or puts it there without a copy by the PC. On Linux this needs an IOMMU, a part of the processor that gives the card its own addresses for the memory it may use, and keeps it away from all other memory. Windows had no way to do this. Now tt-wind 100.4.11.0 asks Windows for it, tt-umd passes it on, and tt-metal can use it as on Linux: for uploads of more than 32 MB, and for downloads into memory that the program already has (`ttnn.copy_device_to_host_tensor`). `.cpu()` takes new memory for each download and always copies. It needs Windows 11 24H2 or newer and an IOMMU that is switched on in the BIOS. Without them, or if the memory cannot be lent, everything is copied.

**On Windows this is off until you ask for it.** Lending has to hold every 4 KB page in place and register it, which took about 0.5 seconds per GB here (0.12 seconds for 256 MB). The memory stays lent as long as the tensor lives, so only its first transfer pays for that. But the first one is all there is when a program loads a model: a new tensor of 64 MB went up at 2.5 GB/s instead of 7.1. Later transfers ran at the same 7 GB/s with and without lending, because that is the limit of the slot in our PC (PCIe 4.0 x4). In a faster slot (the card can do PCIe 5.0 x16) they may gain; we could not measure that. To try it, set `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES` to the number of bytes that may be lent at once, for example 4294967296, which is the default on Linux.

**Downloads into new memory.** `.cpu()` takes new memory for each tensor. Until now it wrote zeros into all of it first, with one thread, and then put the data of the card over them. On Windows the first write to new memory is slow, so this took longer than the transfer. Now nothing is written before the data, and Windows hands out the memory while the data arrives: `.cpu()` of tensors of 16 and 64 MB runs at 4.3 to 5.0 GB/s instead of 3.0 to 3.4 here. A program that downloads tensors of one size again and again does best with `ttnn.allocate_tensor_on_host` once and `ttnn.copy_device_to_host_tensor` for each.

**Measuring programs only on request.** With an IOMMU, tt-metal starts its real-time profiler by itself. It notes the start and the end of each program on the card and sends them to the PC. With it, a program needed 2.4 to 2.6 seconds to open the card, without it 0.4. The thread that fetches the records also comes late on Windows: it sleeps for up to 0.1 ms between two looks, but such a sleep takes until the next tick of the clock, 15.5 ms as measured here. We did not see calculations or transfers become slower. On Windows the profiler stays off, unless the variable `TT_METAL_REALTIME_PROFILER` is 1.

**Build from a fresh clone.** `get_boost.py` fetches Boost and unpacks the parts that are needed. The scripts in `sfpi/` build GCC and binutils for the card as Windows programs, with a small patch. The build leaves no folder names of the PC in the files. `make_wheel.py` makes packages with all licences.

**When the device is gone.** A program that waits for a result looks only at the memory of the PC. If the PC slept in the meantime, nothing there ever changes again, and it waited for ever. Now it reads from the device itself once a second while it waits (if a time limit for operations is set, the check for that does it). That fails if the device is gone, and the program ends with a message. The next one calculates correctly.

**Threads at the end.** The debug servers are stopped while the process ends. In a DLL Windows has ended all other threads by then, and `std::async`, which needs some, fails: programs that had done everything right ended with 0xC000000D. Now the handle of the thread is waited for.

**Load in Task Manager.** Programs give out the memory of the card and start its cores without the driver, so only they know how busy it is. One dispatch core counts that time anyway. A thread reads the counter twice a second and sends the share to the driver. It only reads, and it ends by itself with drivers that are too old. The memory in use reads 0 in this version: TT-Metal no longer counts it by default, because counting made some programs much slower ([#67337](https://github.com/tenstorrent/tt-metal/pull/67337)).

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

*Built* on 29 December 2026, for Blackhole:

- **A choice by the estimated time** (`config/model/`, `ttnn.CONFIG.matmul_equation_config`, on by default). Which cores get which part, how wide a step is and how the result is divided into blocks decide the speed more than the arithmetic does. Tenstorrent's code can list many such configurations and estimate the time of each from an equation and a learned model ([#62197](https://github.com/tenstorrent/tt-metal/pull/62197)). It is off there, and the model is a file that has to be downloaded. Here the equation alone chooses, without a file. Its constants were fitted to 400 measured configurations of 47 shapes on a p150a, among them one for the time around each subblock. The list also has grids whose parts are up to 7% larger than needed, because the smallest part is often a number that cannot be divided well (512 tiles over 11 columns are 47 each, a prime). The configuration that was used before stays if no other is at least 2% better by the estimate. For many pairs of small matrices at once it can give each core whole pairs, up to a result of 1024 columns; wider ones were slower that way. `ttnn.CONFIG.matmul_equation_config = False` brings Tenstorrent's choice back. It only covers matrices that are interleaved, not sharded ones. Steps are not made wider than in the configuration that was used before if the sums have 16 bits, because the error grows with the width then.
- **Sums in 32 bits.** The registers in which a product is summed hold 16 or 32 bits for each number. TT-NN took 16 bits unless the result was FP32, and each addition then loses more than BF16 itself does. The wider steps above would have made that worse. Now the sums of BF16 products have 32 bits, and so do those of BFP4 products to which a bias is added, because the product otherwise waits for the bias in BFP4. FP32 products add up their steps in the memory of the core, which is faster and as exact. All this holds where TT-NN chooses the configuration itself and no matrix is sharded; a `compute_kernel_config` of the caller always counts. If it asks for 16 bits, the steps stay as narrow as Tenstorrent makes them. In the table below the error of BF16 products was 0.7 to 1.6%, more with longer sums. Now it is 0.44% for every shape.
- **BFP8 products: the fastest way, or the exact one where it is free.** TT-NN multiplies BFP8 matrices in one pass (LoFi, which leaves out the low bits of B) and sums in 16 bits. Two other ways are now estimated for each shape. With 32-bit sums the steps can be wide, which is often faster at about the same error. With 32-bit sums and two passes (HiFi2) the error is less than half. It is taken where it is estimated to take no longer than Tenstorrent's way and at most a quarter longer than the fastest one. That is so where the cores wait for the memory, as with a few rows times a large matrix, the product that a language model computes for each new word. In the table below eight of 21 shapes have an error of 0.8% instead of 1.7 to 2.0%, and the others 1.7 to 1.9%, at most 0.14 points more than before. If B is BFP4, LoFi leaves out nothing, and 32-bit sums alone bring the error down to 0.8%; they are then taken whenever they are not estimated to be slower.
- **Activation in the same program.** With `ttnn.linear(..., activation="gelu")` the function (relu, relu6, gelu, silu, tanh or sigmoid) is applied to the sums while they are still in the registers. That saves writing the product, reading it back and writing it again.
- **One sequence for a row of tiles.** The matrix unit repeats a stored sequence of instructions. It was one for each tile, and now it is one for each row of a subblock, so the core that feeds the unit has less to do between tiles. The unit does the same steps in the same order; the results are the same to the last bit. Tenstorrent's code has the sequence ([`matmul_block_k`](https://github.com/tenstorrent/tt-metal/tree/main/tt_metal/hw/inc/api/compute)), but `ttnn.matmul` did not use it.
- **The result leaves while the next inputs arrive** (`output_writer.hpp`). One small processor of each core receives the blocks of B and writes the result. It wrote all of a block, waited until the writes had arrived, and only then asked for the next input. Now it writes a subblock wherever it would only wait. The writes take the second network of the card if the other small processor sends nothing there but signals, because on that one they go to the memory over separate rows.
- **One reader for both inputs** where every core works on its own matrices and the part of B is the larger: the first network carries both, and the second one is free for the result.

Microseconds for one product and relative error, before → now: Tenstorrent's 0.86 without these changes, and this version, called as `ttnn.matmul(a, b)` with nothing else set. BFP8 x BFP4 has a result in BFP8. Random numbers of both signs, matrices in the DRAM of the card; medians of three runs of each version by turns. Other programs were running on the PC, so times below about 40 µs vary by several µs from run to run.

| Shape (M x K x N) | BF16: time | error | BFP8: time | error | BFP8 x BFP4: time | error |
|---|---:|---:|---:|---:|---:|---:|
| 32 x 4096 x 4096 | 78 → 77 | 1.16 → 0.44% | 73 → 44 | 1.95 → 0.82% | 73 → 37 | 1.50 → 0.82% |
| 32 x 4096 x 14336 | 255 → 249 | 1.16 → 0.44% | 145 → 146 | 1.96 → 0.82% | 119 → 117 | 1.51 → 0.82% |
| 32 x 8192 x 2048 | 83 → 76 | 1.35 → 0.44% | 75 → 46 | 1.97 → 0.78% | 75 → 42 | 1.68 → 0.78% |
| 128 x 4096 x 4096 | 106 → 76 | 1.16 → 0.44% | 86 → 48 | 1.96 → 0.82% | 86 → 48 | 1.51 → 0.82% |
| 256 x 4096 x 4096 | 142 → 90 | 1.16 → 0.44% | 110 → 67 | 1.96 → 0.82% | 109 → 60 | 1.51 → 0.82% |
| 512 x 512 x 512 | 25 → 26 | 0.75 → 0.44% | 25 → 26 | 1.73 → 0.78% | 25 → 25 | 1.16 → 0.78% |
| 512 x 2048 x 2048 | 47 → 41 | 1.06 → 0.44% | 33 → 30 | 1.76 → 0.78% | 30 → 37 | 1.43 → 0.78% |
| 1024 x 1024 x 1024 | 36 → 27 | 0.82 → 0.44% | 28 → 27 | 1.76 → 1.87% | 27 → 26 | 1.26 → 0.82% |
| 1024 x 1536 x 1024 | 40 → 33 | 1.03 → 0.44% | 30 → 27 | 1.74 → 1.86% | 31 → 31 | 1.42 → 0.80% |
| 1024 x 4096 x 1024 | 70 → 64 | 1.55 → 0.44% | 48 → 42 | 1.85 → 1.87% | 48 → 42 | 1.94 → 0.82% |
| 1536 x 1536 x 1536 | 61 → 48 | 1.03 → 0.44% | 41 → 36 | 1.74 → 1.74% | 40 → 36 | 1.43 → 1.43% |
| 1536 x 3072 x 1536 | 89 → 79 | 1.54 → 0.44% | 52 → 47 | 1.82 → 1.82% | 51 → 47 | 1.88 → 1.88% |
| 2048 x 1024 x 2048 | 83 → 54 | 0.82 → 0.44% | 52 → 33 | 1.77 → 1.87% | 51 → 35 | 1.26 → 0.82% |
| 2048 x 2048 x 2048 | 115 → 88 | 1.06 → 0.44% | 67 → 51 | 1.76 → 1.87% | 71 → 51 | 1.43 → 0.78% |
| 2560 x 2560 x 2560 | 192 → 165 | 1.53 → 0.44% | 103 → 89 | 1.80 → 1.80% | 103 → 85 | 1.84 → 0.78% |
| 3072 x 3072 x 3072 | 294 → 252 | 1.54 → 0.44% | 156 → 135 | 1.82 → 1.88% | 156 → 135 | 1.88 → 0.80% |
| 4096 x 512 x 4096 | 196 → 135 | 0.75 → 0.44% | 107 → 58 | 1.72 → 1.87% | 107 → 58 | 1.16 → 0.78% |
| 4096 x 1024 x 4096 | 265 → 199 | 0.82 → 0.44% | 143 → 100 | 1.77 → 1.87% | 143 → 98 | 1.26 → 0.82% |
| 4096 x 3072 x 1024 | 157 → 148 | 1.54 → 0.44% | 102 → 103 | 1.82 → 1.88% | 101 → 102 | 1.88 → 0.80% |
| 4096 x 4096 x 128 | 202 → 207 | 1.16 → 0.44% | 118 → 107 | 1.96 → 0.82% | 117 → 103 | 1.51 → 0.82% |
| 4096 x 4096 x 4096 | 629 → 549 | 1.55 → 0.44% | 329 → 286 | 1.85 → 1.85% | 329 → 292 | 1.94 → 0.82% |

Many pairs of matrices in one call, BF16, before → now: 64 pairs of 32 x 128 x 1024 took 69 → 54 µs, 32 of 64 x 2048 x 160 took 443 → 95, 8 of 512 x 512 x 512 took 68 → 42, and 32 of 32 x 256 x 2048 took 83 → 83. The errors are the same.

*Described*: different widths for the first and the last steps; the estimate for matrices that lie in the memory of the cores; the best measured choice of an earlier run kept in a file; constants fitted by the program itself on the card it runs on; the same choice for convolutions and attention; writes that wait until a whole row of a memory page is ready.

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

**Results in BFLOAT4_B.** The part of a core that packs the results makes BFP4 by cutting the low bits off. So the results came out too small, by about 10% for positive numbers and 20% for numbers of both signs. Where partial sums are kept in BFP4 as well, they shrank at each step, in one test by half. They are now rounded to the nearest value that BFP4 has, as the PC does when it converts a tensor. *Built* for `ttnn.matmul` and `ttnn.linear` (`bmm_pack_rounding.hpp`), for operations on two tensors such as `ttnn.add`, and for operations on one tensor such as `ttnn.exp`; the function that rounds is Tenstorrent's. *Tenstorrent's correction* for `ttnn.tilize`, taken from its open change [#70247](https://github.com/tenstorrent/tt-metal/pull/70247) ([#70246](https://github.com/tenstorrent/tt-metal/issues/70246)). Other formats are not touched. Reductions, normalizations, `ttnn.clone` and the few operations with a program of their own (such as `ttnn.hardswish`) still cut off. Relative errors of `ttnn.matmul` with BF16 inputs, six shapes: 0.12 to 0.14 before and 0.03 to 0.07 now for positive numbers, 0.20 to 0.21 before and 0.11 to 0.12 now for numbers of both signs. That is what the exact product has when the PC converts it to BFP4. Rounding takes time: the product of two 4096 x 4096 matrices with a result in BFP4 takes 358 µs instead of 300, a sum of two such matrices 124 instead of 106, and `ttnn.relu` 140 instead of 92.

**What comes after the output of pooling.** *Tenstorrent's correction*, taken from its open change [#65460](https://github.com/tenstorrent/tt-metal/pull/65460) ([#65096](https://github.com/tenstorrent/tt-metal/issues/65096)). With a number of channels above 8 tiles that is not a multiple of 8 tiles, such as 384, the last block of channels of `max_pool2d`, `avg_pool2d` and `grid_sample` wrote a whole block, past the end of the output, over whatever tensor came next. In the new version a sharded grid of `grid_sample` lies there: 8 of Tenstorrent's tests of it failed on a p150a, and all 224 pass with the correction.

**Transposed tiles.** `ttnn.Tile((32, 32), transpose_tile=True)` stores every tile of a tensor transposed. It is meant for the weights of matrix products, which turn the tiles back. Other operations read such tiles as normal ones: of 24 calls tried on a p150a, 21 gave wrong values without an error, among them `ttnn.typecast`, `ttnn.concat` and `ttnn.add`. `ttnn.untilize` and `ttnn.reshape` did too ([#71931](https://github.com/tenstorrent/tt-metal/issues/71931)). So did a product whose weight has whole tiles of padding, as it goes through `ttnn.reshape`: the relative error was 1.4 and is now 0.0045, as with normal tiles. *Built*: `ttnn.untilize` and `ttnn.reshape` turn the tiles first and give right values. 19 other operations, those that were wrong and the ones that move data in the same way, now stop with an error that names the cause. *Tenstorrent's correction* [#67118](https://github.com/tenstorrent/tt-metal/pull/67118): two tensors that differ only in this do not share a program any more.

**Weights in DRAM, split by width.** *Tenstorrent's correction*, taken from its open change [#71775](https://github.com/tenstorrent/tt-metal/pull/71775). If the weight of a product was split by width over the banks of the DRAM, and each core computed its output in blocks narrower than its share, every block read the first block's columns. `ttnn.matmul` chose such blocks by itself with `core_grid`.

**Attention, one token at a time.** *Tenstorrent's correction*, taken from its open change [#71774](https://github.com/tenstorrent/tt-metal/pull/71774). `scaled_dot_product_attention_decode` gave only zeros if the mask closed two whole chunks of keys that are joined first, as with padding on the left.

**Narrow rows picked by index.** *Tenstorrent's correction*, taken from its open change [#71853](https://github.com/tenstorrent/tt-metal/pull/71853). `ttnn.embedding` gave wrong rows for tables in BFLOAT16 that are 8 or 24 numbers wide, with the table in DRAM and the indices in the memory of the cores.

**Cores without a shard.** *Tenstorrent's correction*, taken from its open change [#71788](https://github.com/tenstorrent/tt-metal/pull/71788). `ttnn.add` and other operations on two tensors waited forever if the first was split by height over fewer cores than its grid has, and the second was one column or one number. The hang was not reproduced here, only the right values afterwards.

**Attention in LoFi.** *Built.* `scaled_dot_product_attention` without a causal mask waited forever with `MathFidelity.LoFi` when the last chunk of K was narrower than the others, for example with 672 tokens and chunks of 512. The core records the instructions of a product once and repeats them. In LoFi they differ for blocks that are wider than high, and the product with V repeated those of the product with K. Now each shape of block has its own recording. Upstream has the report [#61772](https://github.com/tenstorrent/tt-metal/issues/61772) and an open change of its own, [#66552](https://github.com/tenstorrent/tt-metal/pull/66552).

## 13 Attention over blocks, on one card

`ttnn.transformer.sparse_ring_sdpa` is Tenstorrent's attention for long videos. A mask says which blocks of 64 x 64 tokens to compute. Since December 2026 the blocks that are left out can enter as one averaged key and value each; this is Sol-Attn ([arXiv 2607.24027](https://arxiv.org/abs/2607.24027)), and Tenstorrent's code that picks the blocks is in `models/tt_dit/models/transformers/minimax_h3/sol_prepass.py`. The operation was written for a ring of cards that pass K and V on.

*Built*, so that it runs on one Blackhole card:

- **A ring of one.** No fabric is opened and nothing is gathered. K and V are read from the inputs, and the two buffers for the gathered K and V may be as small as one row of tiles.
- **The plan stays in the memory of the cores.** With one card, the list of the blocks to compute did not fit into its page, and each core copied it onto its stack, which holds 4 KB. With 32,416 tokens the card stopped answering. The page now has room for the whole list, and the cores read it where it lies.
- **Up to 256 pieces of K** instead of 128. K is streamed in pieces, and a larger piece leaves less room for rows of Q, so that more passes are needed. With 128 pieces, 108,000 tokens needed pieces of 896 rows and 218,016 tokens did not fit at all.
- **Picking the blocks of long sequences in 4 or 8 parts** (`sol_prepass.py`). Its buffers fit into the memory of the cores up to 92,160 tokens; now a longer sequence is treated as if it lay on several cards. The result is the same bit for bit.

| Tokens | Usual attention: ms | error | Blocks picked: ms | error | All blocks: ms | error |
|---:|---:|---:|---:|---:|---:|---:|
| 15,072 | 32 | 2.9% | 14 | 3.4% | 35 | 3.8% |
| 32,416 | 249 | 4.5% | 52 | 3.4% | 147 | 3.5% |
| 76,128 | 1,425 | 12.3% | 319 | 3.4% | 932 | 3.4% |
| 108,000 | 3,051 | 17.2% | 682 | 3.4% | 2,058 | 3.4% |
| 218,016 | 12,967 | 22.3% | 6,006 | 3.4% | 8,754 | 3.4% |

One attention with 56 heads of 128, on a p150a with 110 cores, firmware 19.18, with K and V in BFP8, Q in BF16 and `MathFidelity.LoFi`. "Usual attention" is `ttnn.transformer.scaled_dot_product_attention`. "Blocks picked" is with the threshold tau = 1.0, which kept 13 to 15% of the blocks of this made-up data that resembles a video, and contains the time for picking them. How much is kept, and how much that changes the result, depends on the video. The error is the relative error against FP64, over the first 1,024 tokens of one head. The usual attention in BF16 with HiFi2 has 0.8 to 2.3%.

With all blocks kept, the operation is also the more exact way to compute long attention in BFP8 with LoFi. With 15,072 tokens the usual attention is as fast and more exact.

*Described*: the same for several cards that each hold a part of the heads; a mask from the step before; blocks of 128 or 256 tokens with averaged keys; pieces of K whose size follows the number of blocks that are kept.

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
| `e433d449e5` | matrix products: one instruction sequence per row of a subblock |
| `e04dfc5202` | matrix products: the output leaves while the next inputs arrive |
| `51603c96e1` | matrix products: the configuration with the shortest estimated time |
| `13dbd1e408` | matrix products: sums in 32 bits |
| `15d28ab4c1` | results in BFP4 are rounded, not cut off |
| `d56d1d8f3f` | `ttnn.tilize` to BFP4 rounds (Tenstorrent's #70247) |
| `f31de865ca` | copies for the card with streaming stores on Windows |
| `3f6cb6ef28` | the tt-umd with late answers told apart, host memory for the card, and cards that stopped answering |
| `e34bbb2d97` | the real-time profiler starts only on request |
| `3e47d8202d` | faster `.cpu()`: new memory is not filled with zeros first |
| `b999dd8452` | the Python module is linked without link time optimization |
| `82fd2efb09` | tensors are copied unless lending their memory is asked for |
| `403c9dd357` | products with a weight split by width over the DRAM (Tenstorrent's #71775) |
| `7b1ff05cbd` | attention one token at a time with two closed chunks of keys (Tenstorrent's #71774) |
| `2c3a4f6ac2` | `ttnn.embedding` of narrow rows (Tenstorrent's #71853) |
| `c4378c1034` | operations on two tensors with cores that hold no shard (Tenstorrent's #71788) |
| `d9cbe74b9c` | transposed tiles are part of what tells programs apart (Tenstorrent's #67118) |
| `6bf3131d2a` | transposed tiles: right values from `untilize` and `reshape`, errors from the rest |
| `e53ba0690e` | `sparse_ring_sdpa` on one device |
| `16e60d29e7` | `sparse_ring_sdpa`: the plan stays in the memory of the cores |
| `6954733e7a` | attention in LoFi: a recording for each shape of block |
| `1d37118b92` | `sparse_ring_sdpa` on one device: 256 pieces of K, small buffers, blocks of long sequences picked in parts; tests |

The kernels of attention and of the loss, the matrix product and TT-LLK are Tenstorrent's; this fork changed the parts named here. Keeping the running sums of attention instead of all scores is the idea of FlashAttention (T. Dao and others, 2022), which TT-Train already used.
