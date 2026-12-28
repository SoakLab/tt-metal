# ttnn-sfpi: the compiler for the cores of the card, on Windows

SFPI 8.7.0 is Tenstorrent's GCC for the cores of its cards. [TT-NN and TT-Metalium](https://github.com/SoakLab/tt-metal/tree/p150-windows/windows)
start it when a program for the card is needed for the first time. Tenstorrent has it for Linux. These are the same sources,
built as programs for Windows. A community project, not made or supported by Tenstorrent.

It is installed together with `ttnn`, which asks for exactly this version. By itself it does nothing.

## Sources and licences

The compiler, the assembler and the linker are free software under the **GNU General Public License, version 3 or later**.
The libraries for the card are under GCC's runtime library exception and newlib's licences: programs that are compiled with
them do not come under the GPL. The headers of SFPI are under the Apache License 2.0. The texts are in the folder
`licenses` of this package's `.dist-info`.

Built from these sources, with no other changes than
[`windows-host.patch`](https://github.com/SoakLab/tt-metal/blob/p150-windows/windows/sfpi/windows-host.patch):

| Part | Source |
|---|---|
| SFPI 8.7.0 with GCC 16.2 and binutils 2.47 | https://github.com/tenstorrent/sfpi, commit 8eed1791762a |
| newlib | https://github.com/tenstorrent-forks/newlib-cygwin-mirror, commit 8ba4275b83ec |
| GMP 6.3.0, MPFR 4.2.2, MPC 1.3.1, ISL 0.24, gettext 0.22 | the archives that GCC's `contrib/download_prerequisites` names |
| libwinpthread | mingw-w64, from Ubuntu's package `mingw-w64-x86-64-dev` |

The libraries for the card are the files of Tenstorrent's own release. The
[scripts](https://github.com/SoakLab/tt-metal/tree/p150-windows/windows/sfpi) that fetch the sources and build all of it are
in the same place as the patch.
