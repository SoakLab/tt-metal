#!/usr/bin/env bash
# Joins the official release (headers and libraries for the card) with the
# Windows programs from 2_build.sh. Result: $W/dist/sfpi
set -euo pipefail
V=8.7.0
W=${W:-$HOME/sfpi-win-$V}
D=$W/dist/sfpi
mkdir -p "$W/dist"
[ ! -e "$D" ] || { echo "$D exists already"; exit 1; }
cp -a "$W/official/sfpi" "$D"
# drop the Linux programs
find "$D" -type f -exec sh -c 'head -c4 "$1" | grep -q "^.ELF" && file -b "$1" | grep -q x86-64 && rm "$1"' _ {} \;
find "$D" -name '*.la' -delete
# add the Windows ones
( cd "$W/out/compiler" && find . \( -name '*.exe' -o -name '*.dll' \) ) | while read -r f; do
    mkdir -p "$D/compiler/$(dirname "$f")"
    cp "$W/out/compiler/$f" "$D/compiler/$f"
    x86_64-w64-mingw32-strip "$D/compiler/$f" 2>/dev/null || "$W/tools/usr/bin/x86_64-w64-mingw32-strip" "$D/compiler/$f"
done
# libtool ignores -static, so binutils need this one
cp "$W/tools/usr/x86_64-w64-mingw32/lib/libwinpthread-1.dll" "$D/compiler/bin/"
cp "$W/tools/usr/x86_64-w64-mingw32/lib/libwinpthread-1.dll" "$D/compiler/riscv-tt-elf/bin/"
echo "links: $(find "$D" -type l | wc -l)"
echo "names that differ only in case: $(find "$D" | tr A-Z a-z | sort | uniq -d | wc -l)"
echo "Linux programs left: $(find "$D" -type f -exec file {} + | grep -c 'x86-64.*GNU/Linux' || true)"
find "$D" -name '*.exe' | sed "s,$D/,," | sort
echo "needs these non-Windows DLLs:"
find "$D" -name '*.exe' -exec "$W/tools/usr/bin/x86_64-w64-mingw32-objdump" -p {} + | grep 'DLL Name' | sort -u
du -sh "$D"
