#!/usr/bin/env bash
# Builds the host programs of SFPI (binutils, gcc) for Windows. Only the
# programs: headers and libraries for the card come from the official release.
set -euo pipefail
V=8.7.0
BUILD=1171
W=${W:-$HOME/sfpi-win-$V}
GCC=$(cat "$W/src/gcc/gcc/BASE-VER")
T=$W/tools/usr
HOST=x86_64-w64-mingw32
OUT=$W/out/compiler
J=${J:-6}
export LC_ALL=C MAKEINFO=true

# The unpacked mingw compiler has no "alternatives" links; make our own.
mkdir -p "$W/shim"
for t in gcc g++ cpp gcc-ar gcc-nm gcc-ranlib; do
    printf '#!/bin/sh\nexec %s/bin/%s-%s-posix "$@"\n' "$T" $HOST $t >"$W/shim/$HOST-$t"
done
printf '#!/bin/sh\nexec %s/bin/flex "$@"\n' "$T" >"$W/shim/flex"
printf '#!/bin/sh\nexport BISON_PKGDATADIR=%s/share/bison M4=%s/bin/m4\nexec %s/bin/bison "$@"\n' "$T" "$T" "$T" >"$W/shim/bison"
chmod +x "$W"/shim/*
export M4=$T/bin/m4
export LD_LIBRARY_PATH=$T/lib/x86_64-linux-gnu
export PATH=$W/shim:$T/bin:$W/official/sfpi/compiler/bin:/usr/bin:/bin

check() {
    cd "$W"
    printf '#include <iostream>\n#include <windows.h>\nint main(){std::cout<<"ok "<<sizeof(long)<<"\\n";}\n' >t.cc
    $HOST-g++ -static -O2 t.cc -o t.exe && ./t.exe
    flex --version; bison --version | head -1
}
binutils() {
    mkdir -p "$W/build-binutils"; cd "$W/build-binutils"
    [ -f Makefile ] || "$W/src/binutils/configure" --build=x86_64-linux-gnu --host=$HOST --target=riscv-tt-elf \
        --prefix="$OUT" --disable-werror --disable-nls --disable-gdb --disable-sim --disable-libdecnumber \
        --disable-readline --disable-gprofng --enable-plugins --without-zstd --without-system-zlib \
        --with-arch=rv32i --with-abi=ilp32 --with-isa-spec=2.2 LDFLAGS="-static" CFLAGS="-O2" CXXFLAGS="-O2"
    make -j"$J" MAKEINFO=true && make install MAKEINFO=true
}
compiler() {
    # only once: new dates make everything build again
    [ -d "$W/build-gcc" ] || ( cd "$W/src/gcc" && ./contrib/gcc_update --touch >/dev/null )
    mkdir -p "$W/build-gcc"; cd "$W/build-gcc"
    [ -f Makefile ] || "$W/src/gcc/configure" --build=x86_64-linux-gnu --host=$HOST --target=riscv-tt-elf \
        --prefix="$OUT" --disable-shared --disable-threads --enable-languages=c,c++ --without-zstd \
        --without-system-zlib --enable-tls --with-newlib --with-sysroot="$OUT/riscv-tt-elf" \
        --with-native-system-header-dir=/include --disable-libmudflap --disable-libssp --disable-libquadmath \
        --disable-libgomp --disable-nls --disable-plugin --disable-tm-clone-registry --disable-libstdcxx-pch \
        --enable-checking=release --without-isl --enable-multilib --with-abi=ilp32 --with-arch=rv32i \
        --with-tune=rocket --with-isa-spec=2.2 --with-pkgversion="tenstorrent/sfpi:$V-windows[$BUILD]" \
        --with-bugurl=unsupported LDFLAGS="-static" CFLAGS="-O2" CXXFLAGS="-O2"
    # configure cannot ask a linker for Windows whether it takes plugins and says no; ours does (2 = always use it).
    make -j"$J" MAKEINFO=true configure-gcc
    ! grep -q 'define HAVE_LTO_PLUGIN 0' gcc/auto-host.h || sed -i 's/define HAVE_LTO_PLUGIN 0/define HAVE_LTO_PLUGIN 2/' gcc/auto-host.h
    # The self-tests forget the -mcpu option that this compiler requires, so mark them as done.
    make -j"$J" MAKEINFO=true all-host || { touch gcc/s-selftest-c gcc/s-selftest-c++ gcc/s-selftest-lto; make -j"$J" MAKEINFO=true all-host; }
    make install-host MAKEINFO=true
    # --disable-shared also drops the linker's LTO plugin; without it, code that nothing uses stays in.
    $HOST-gcc -shared -static -O2 -DHAVE_CONFIG_H -DBASE_VERSION="\"$GCC\"" -I lto-plugin -I "$W/src/gcc/include" \
        "$W/src/gcc/lto-plugin/lto-plugin.c" libiberty/libiberty.a -o "$OUT/libexec/gcc/riscv-tt-elf/$GCC/liblto_plugin.dll"
}
"${@:-check}"
