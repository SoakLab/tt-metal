# SPDX-License-Identifier: Apache-2.0

"""The compute kernels of ttml initialize unary_bcast only through init_unary_bcast_col (or unary_bcast_init), which
picks the path unary_bcast itself takes for the CB. An init picked by hand for the other path (B2D for a CB that is
unpacked to DST, or A2D for one that is not) leaves the math thread waiting for data that never arrives, and the
kernel hangs: a Blackhole p150a timed out "waiting for physical cores to finish" with exactly that."""

import pathlib
import re

KERNELS = pathlib.Path(__file__).resolve().parents[2] / "sources" / "ttml" / "metal"
# The one place allowed to choose the path, from the CB's unpack DST format
OWNER = KERNELS / "common" / "sdpa_compute_utils_common.hpp"
HAND_PICKED = re.compile(r"llk_unpack_A_init\s*<|llk_math_eltwise_unary_datacopy_init\s*<")


def test_unary_bcast_init_is_picked_from_the_cb_format():
    offenders = []
    for path in sorted(KERNELS.rglob("*")):
        if path.suffix not in (".cpp", ".hpp", ".h") or path == OWNER:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if HAND_PICKED.search(line) and not line.lstrip().startswith("//"):
                offenders.append(f"{path.relative_to(KERNELS)}:{number}: {line.strip()}")
    assert not offenders, "use init_unary_bcast_col() instead of a hand-picked unpack init:\n" + "\n".join(offenders)


def test_the_owner_follows_the_unpack_dst_format():
    text = OWNER.read_text(encoding="utf-8")
    assert "get_operand_dst_format" in text
    assert "DataCopyType::A2D" in text and "DataCopyType::B2D" in text
