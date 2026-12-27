# ttnn-sfpi: the compiler for the cores of the card, on Windows

SFPI 7.88.0 is Tenstorrent's GCC for the cores of its cards. [TT-NN and TT-Metalium](https://github.com/luxlith/tt-metal/tree/p150-windows/windows)
start it when a program for the card is needed for the first time. Tenstorrent has it for Linux. These are the same sources,
built as programs for Windows. A community project, not made or supported by Tenstorrent.

It is installed together with `ttnn`, which asks for exactly this version. By itself it does nothing.

## Sources and licences

The compiler, the assembler and the linker are free software under the **GNU General Public License, version 3 or later**.
The libraries for the card are under GCC's runtime library exception and newlib's licences: programs that are compiled with
them do not come under the GPL. The headers of SFPI are under the Apache License 2.0. The texts are in the folder
`licenses` of this package's `.dist-info`.

Built from these sources, with no other changes than
[`windows-host.patch`](https://github.com/luxlith/tt-metal/blob/p150-windows/windows/sfpi/windows-host.patch):

| Part | Source |
|---|---|
| SFPI 7.88.0 | https://github.com/tenstorrent/sfpi, commit dd5830cf0eb5 |
| GCC 15.1 | https://github.com/tenstorrent/sfpi-gcc, commit 52f0ae909b18 |
| binutils 2.44 | https://github.com/tenstorrent/sfpi-binutils, commit f261c43d8363 |
| newlib | https://github.com/tenstorrent-forks/newlib-cygwin-mirror, commit 5e5e51f1dc56 |
| GMP 6.2.1, MPFR 4.1.0, MPC 1.2.1, ISL 0.24, gettext 0.22 | the archives that GCC's `contrib/download_prerequisites` names |
| libwinpthread | mingw-w64, from Ubuntu's package `mingw-w64-x86-64-dev` |

The libraries for the card are the files of Tenstorrent's own release. The
[scripts](https://github.com/luxlith/tt-metal/tree/p150-windows/windows/sfpi) that fetch the sources and build all of it are
in the same place as the patch.
