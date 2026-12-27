#!/usr/bin/env bash
# Gets everything for building the SFPI compiler as a Windows program.
# Nothing is installed: Ubuntu's packages are only unpacked under $W/tools.
set -euo pipefail
V=7.88.0
SHA=6cfdc526e8985c77d4b872b0156ed8303e8d6b29a6477de886edb752df37437c
W=${W:-$HOME/sfpi-win}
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
source_of() { # name: check out exactly the commit that release $V names
    local rev url
    url=$(git -C src/sfpi config -f .gitmodules "submodule.$1.url")
    case $url in ../*) url=https://github.com/tenstorrent/${url#../} ;; git@github.com:*) url=https://github.com/${url#*:} ;; esac
    rev=$(git -C src/sfpi ls-tree HEAD "$1" | awk '{print $3}')
    [ -d "src/$1/.git" ] || git init -q "src/$1"
    git -C "src/$1" fetch -q --depth 1 "$url" "$rev"
    git -C "src/$1" checkout -q FETCH_HEAD
    echo "$1 $rev $url"
}
release & packages &
[ -d src/sfpi ] || git clone -q --depth 1 -b $V https://github.com/tenstorrent/sfpi.git src/sfpi
source_of binutils & source_of gcc
wait
( cd src/gcc && ./contrib/download_prerequisites --no-verify 2>&1 | tail -2 && ls -d gmp mpfr mpc isl gettext 2>/dev/null )
du -sh "$W"
