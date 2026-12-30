# SPDX-License-Identifier: Apache-2.0
"""Packs TT-NN, the compiler for the card and TT-Train into wheels, so that pip can install them and keeps their versions together.

  python windows/make_wheel.py <output folder> [ttnn] [sfpi] [ttml]      run it with the Python that TT-NN was built for

ttnn            what windows/build_ttnn.cmd built, with the sources that are compiled for the card while a program runs
ttnn-sfpi       the compiler in runtime/sfpi. It goes into the folder of ttnn, and ttnn asks for exactly its version. It is a
                package of its own because it is GCC, under the GNU GPL

ttml            TT-Train: its Python part and the sources that are compiled for the card. The part in C++ is inside the module of
                ttnn, if that was built with it, so it asks for exactly this ttnn

The version is the one of upstream that this branch comes from, with "+windows" and the number of the release of this port behind it.
"""
import ast, base64, glob, hashlib, os, pathlib, re, sys, tomllib, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSION = "0.86.0.dev20261228+windows2"
SFPI = re.search(r"^sfpi_version='([\d.]+)'", (ROOT / "tt_metal/sfpi-version").read_text(), re.M).group(1) + "+windows1"
PYTHON = f"cp{sys.version_info[0]}{sys.version_info[1]}"
SOURCE = "https://github.com/SoakLab/tt-metal/tree/p150-windows"
# Of the libraries that CMake gets, these are for tests and tools and not in the extension module.
NOT_LINKED = {"GTest", "benchmark", "cxxopts"}
# Windows refuses longer paths. This leaves 88 characters for the folder of the Python environment.
LONGEST = 172


def write_wheel(out, name, version, tag, headers, readme, files):
    """Writes a wheel (PEP 427). `files` maps a path in the wheel to a file on the disk or to its bytes."""
    dist = f"{name.replace('-', '_')}-{version}"
    info = f"{dist}.dist-info"
    meta = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}", *headers]
    meta += ["Classifier: Operating System :: Microsoft :: Windows :: Windows 11", f"Project-URL: Source, {SOURCE}"]
    meta += ["Description-Content-Type: text/markdown", "", readme]
    files = dict(sorted(files.items()))
    files[f"{info}/METADATA"] = "\n".join(meta).encode()
    files[f"{info}/WHEEL"] = f"Wheel-Version: 1.0\nGenerator: make_wheel.py\nRoot-Is-Purelib: false\nTag: {tag}\n".encode()
    long = [p for p in files if len(p) > LONGEST]
    if long:
        sys.exit(f"Paths of more than {LONGEST} characters: {long[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    wheel, record = out / f"{dist}-{tag}.whl", ""
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as z:
        def add(path, data):
            z.writestr(zipfile.ZipInfo(path, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
        for path, content in files.items():
            data = content if isinstance(content, bytes) else content.read_bytes()
            record += f"{path},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')},{len(data)}\n"
            add(path, data)
        add(f"{info}/RECORD", (record + f"{info}/RECORD,,\n").encode())
    print(f"{wheel}\n  {len(files)} files, {wheel.stat().st_size / 1e6:.0f} MB, longest path {max(map(len, files))}")


def upstream_patterns():
    """The files that upstream's setup.py puts into its Linux wheel, so that the two do not drift apart."""
    found = {}
    for node in ast.walk(ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("ttnn_patterns", "ttnn_cpp_patterns", "tt_metal_patterns"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found


def matches(folder, patterns, target):
    files = {}
    for pattern in patterns:
        braces = re.search(r"\{(.*?)\}", pattern)
        for one in braces.group(1).split(",") if braces else [None]:
            real = pattern if one is None else pattern.replace(braces.group(0), one)
            for name in glob.glob(real, root_dir=ROOT / folder, recursive=True):
                path = ROOT / folder / name
                if path.is_file() and "__pycache__" not in path.parts:
                    files[f"{target}/{name.replace(os.sep, '/')}"] = path
    return files


def licences(info):
    """The licence texts of tt-metal and of the libraries that are linked into the extension module."""
    files = {f"{info}/licenses/tt-metal/{n}": ROOT / n for n in ("LICENSE", "LICENSE_understanding.txt")}
    cache = (ROOT / ".build/ttnn/CMakeCache.txt").read_text(encoding="utf-8")
    for name, folder in re.findall(r"^CPM_PACKAGE_(\S+)_SOURCE_DIR:INTERNAL=(.*)$", cache, re.M):
        if name in NOT_LINKED:
            continue
        folder = pathlib.Path(folder)
        if not folder.is_dir():  # The source tree was moved after CMake wrote this down.
            folder = ROOT / ".cpmcache" / folder.as_posix().split("/.cpmcache/")[-1]
        texts = [p for pattern in ("LICEN[SC]E*", "COPYING*", "*/LICENSE_1_0.txt", "ext/*/LICENSE", "libs/beast/LICENSE_1_0.txt")
                 for p in folder.glob(pattern) if p.is_file()]
        if name == "libdwarf":  # COPYING only says which parts are under the LGPL.
            texts += [folder / "src/lib/libdwarf" / n for n in ("LGPL.txt", "LIBDWARFCOPYRIGHT")]
        if name == "reflect":  # The text is at the top of its only header.
            texts = [folder / "reflect"]
        if not texts:
            sys.exit(f"No licence text found for {name} in {folder}")
        for text in texts:
            files[f"{info}/licenses/{name}/{text.relative_to(folder).as_posix().replace('/', '-')}"] = text
    return files


def ttnn(out):
    module = ROOT / "ttnn/ttnn/_ttnn.pyd"
    if not module.is_file():
        sys.exit("There is no ttnn\\ttnn\\_ttnn.pyd. Run windows\\build_ttnn.cmd first.")
    if str(ROOT).lower().encode() in module.read_bytes().lower():
        sys.exit("_ttnn.pyd names the folder it was built in. Build it with windows\\build_ttnn.cmd, which leaves that out.")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    patterns = upstream_patterns()
    files = {"ttnn/_ttnn.pyd": module}
    files |= matches("ttnn/ttnn", ["**/*.py", "**/*.pyi", "**/py.typed", "**/*.json"], "ttnn")
    files = {p: f for p, f in files.items() if not p.startswith("ttnn/examples/")}
    files |= matches("ttnn/tt_lib", ["**/*.py"], "tt_lib")
    files |= matches("tools/tracy", ["**/*.py"], "tracy")
    files |= matches("tt_metal/tt-llk/tools/python/tt_llk_perf", ["**/*.py"], "tt_llk_perf")
    files |= matches("runtime", ["hw/**/*"], "ttnn/runtime")
    files |= matches("ttnn", patterns["ttnn_patterns"], "ttnn")
    files |= matches("ttnn/cpp", patterns["ttnn_cpp_patterns"], "ttnn/ttnn/cpp")
    # The tests and documents of TT-LLK are not needed to run a program.
    files |= {p: f for p, f in matches("tt_metal", patterns["tt_metal_patterns"], "ttnn/tt_metal").items()
              if not p.startswith(("ttnn/tt_metal/tt-llk/tests/", "ttnn/tt_metal/tt-llk/docs/"))}
    files |= licences(f"ttnn-{VERSION}.dist-info")
    # numpy: upstream asks for a version below 2, and there is none for Python 3.13 on Windows. pandas and seaborn are for the
    # profiler, which is not ported.
    requires = [r for r in project["dependencies"] if not r.startswith(("numpy", "pandas", "seaborn"))]
    requires += ["numpy>=2.1", f"ttnn-sfpi=={SFPI}"]
    headers = [f"Summary: {project['description']} (Windows port for the tt-wind driver)", "License: Apache-2.0",
               f"Requires-Python: =={sys.version_info[0]}.{sys.version_info[1]}.*", *(f"Requires-Dist: {r}" for r in requires)]
    write_wheel(out, "ttnn", VERSION, f"{PYTHON}-{PYTHON}-win_amd64", headers, (ROOT / "windows/README.md").read_text(encoding="utf-8"), files)


def ttml(out):
    module = ROOT / "ttnn/ttnn/_ttnn.pyd"
    if not module.is_file() or b"PyInit__ttml" not in module.read_bytes():
        sys.exit("There is no ttnn\\ttnn\\_ttnn.pyd with TT-Train in it. See step 3 of windows\\README.md.")
    files = matches("tt-train/sources/ttml/ttml", ["**/*.py"], "ttml")
    files |= matches("tt-train/sources/ttml/metal", ["**/*.hpp", "**/*.h", "**/kernels/**/*.cpp"], "ttnn/tt-train/sources/ttml/metal")
    files[f"ttml-{VERSION}.dist-info/licenses/LICENSE"] = ROOT / "tt-train/LICENSE"
    extras = {"models": ["pyyaml", "safetensors", "torch", "tqdm", "transformers"], "data": ["datasets", "transformers"]}
    headers = ["Summary: TT-Train, training on Tenstorrent cards (Windows port for the tt-wind driver)", "License: Apache-2.0",
               f"Requires-Python: =={sys.version_info[0]}.{sys.version_info[1]}.*", f"Requires-Dist: ttnn=={VERSION}", "Requires-Dist: ml_dtypes"]
    for extra, names in extras.items():
        headers += [f"Provides-Extra: {extra}", *(f'Requires-Dist: {name}; extra == "{extra}"' for name in names)]
    write_wheel(out, "ttml", VERSION, "py3-none-win_amd64", headers, (ROOT / "windows/README.md").read_text(encoding="utf-8"), files)


def sfpi(out):
    folder = ROOT / "runtime/sfpi"
    if not (folder / "compiler/bin/riscv-tt-elf-g++.exe").is_file():
        sys.exit("There is no compiler in runtime\\sfpi. See step 2 of windows\\README.md.")
    files = matches("runtime", ["sfpi/**/*"], "ttnn/runtime")
    info = f"ttnn_sfpi-{SFPI}.dist-info"
    files |= {f"{info}/licenses/{p.name}": p for p in sorted((ROOT / "windows/sfpi/licences").iterdir())}
    readme = (ROOT / "windows/sfpi/PACKAGE.md").read_text(encoding="utf-8")
    headers = ["Summary: SFPI, the compiler for the cores of Tenstorrent cards, for Windows", "License: GPL-3.0-or-later WITH GCC-exception-3.1",
               "Requires-Python: >=3.10"]
    write_wheel(out, "ttnn-sfpi", SFPI, "py3-none-win_amd64", headers, readme, files)


if __name__ == "__main__":
    if len(sys.argv) < 2 or not set(sys.argv[2:]) <= {"ttnn", "sfpi", "ttml"}:
        sys.exit(__doc__)
    for part in sys.argv[2:] or ["sfpi", "ttnn"]:
        globals()[part](pathlib.Path(sys.argv[1]))
