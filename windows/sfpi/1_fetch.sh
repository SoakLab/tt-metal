#!/usr/bin/env bash
# Gets everything for building the SFPI compiler as a Windows program.
# Nothing is installed: Ubuntu's packages are only unpacked under $W/tools.
set -euo pipefail
V=8.7.0
SHA=b140501c5a3b63bb1f34f0c3f0f563fafb1941e98a5207173c20e1de7b412222
HERE=$(cd "$(dirname "$0")" && pwd)
W=${W:-$HOME/sfpi-win-$V}
mkdir -p "$W"/{debs,tools,src,official}
cd "$W"

release() {
    [ -f sfpi.txz ] || curl -fsSL -o sfpi.txz "https://github.com/tenstorrent/sfpi/releases/download/$V/sfpi_${V}_x86_64_debian.txz"
    echo "$SHA  sfpi.txz" | sha256sum -c -
    [ -d official/sfpi ] || tar xJf sfpi.txz -C official
}
packages() {
    cd debs
    apt-get download $(apt-cache depends --recurse --no-recommends --no-suggests --no-conflicts --no-breaks \
        --no-replaces --no-enhances g++-mingw-w64-x86-64-posix flex bison m4 |
        grep -E '^(g\+\+-mingw|gcc-mingw|binutils-mingw|mingw-w64|flex|bison|m4|libfl|libisl|libmpc|libmpfr|libgmp|libsigsegv)' | sort -u) >/dev/null
    for d in *.deb; do dpkg-deb -x "$d" ../tools; done
    cd ..
}
sources() { # since 8.x binutils and gcc are folders of the sfpi repository itself
    [ -d src ] && [ ! -e src/.git ] && rmdir src
    [ -d src ] || git clone -q --depth 1 -b $V https://github.com/tenstorrent/sfpi.git src
    git -C src apply --check "$HERE/windows-host.patch" 2>/dev/null && git -C src apply "$HERE/windows-host.patch"
    git -C src diff --stat
    ( cd src/gcc && ./contrib/download_prerequisites --no-verify 2>&1 | tail -2 && ls -d gmp mpfr mpc isl gettext 2>/dev/null )
}
release & packages & sources & wait
du -sh "$W"
