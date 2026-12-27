# SPDX-License-Identifier: Apache-2.0

"""Gets Boost into .cpmcache, for the configure scripts. Prints the folder for -DCPM_Boost_SOURCE.

CMake cannot unpack the archive on Windows: the tests of Boost.Wave have a folder "utf8-test-..." with signs that the
code page of Windows lacks, and CMake stops with "Invalid empty pathname". Python can. The address and the checksum are
read from third_party/CMakeLists.txt, so this follows upstream. Tests, examples and documentation are left out.
"""
import hashlib
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
text = (root / "third_party" / "CMakeLists.txt").read_text(encoding="utf-8")
found = re.search(r"NAME Boost\s.*?(https://\S+?/(boost-[\d.]+)-cmake\.tar\.xz)\s.*?SHA256=([0-9a-f]{64})", text, re.S)
if not found:
    sys.exit("third_party/CMakeLists.txt does not name the archive of Boost the way this script expects.")
url, name, checksum = found.groups()
folder = root / ".cpmcache" / name
archive = root / ".cpmcache" / url.rsplit("/", 1)[1]


def checked():
    with archive.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == checksum


def wanted(member, path):
    parts = member.name.split("/")
    if len(parts) > 3 and parts[1] == "libs" and {"test", "example", "examples", "doc"} & set(parts[2:]):
        return None
    return tarfile.data_filter(member, path)


if not (folder / "CMakeLists.txt").exists():
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists() or not checked():
        print(f"Getting {url} (91 MB)", file=sys.stderr)
        with urllib.request.urlopen(url) as source, archive.open("wb") as target:
            shutil.copyfileobj(source, target)
        if not checked():
            sys.exit(f"{archive} does not have the checksum that third_party/CMakeLists.txt names.")
    print(f"Unpacking {archive.name}", file=sys.stderr)
    unpacked = archive.parent / "boost-unpacking"
    shutil.rmtree(unpacked, ignore_errors=True)
    with tarfile.open(archive) as tar:
        tar.extractall(unpacked, filter=wanted)
    (unpacked / name).rename(folder)
    unpacked.rmdir()
print(folder.as_posix())
