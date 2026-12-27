# SPDX-License-Identifier: Apache-2.0
"""Runs tests of TT-LLK on the card, while no other program uses it.

  cd tt_metal/tt-llk/tests/python_tests
  python ../../../../windows/llk_tests.py [arguments of pytest]

tt-metal and TT-NN hold the lock CHIP_IN_USE_<card>_PCIe as long as they have a card open. tt-exalens, with which the
tests talk to the card, does not look at it. This script takes the lock first.

A test can hang the core, and then no program can calculate on the card. The script stops at such a test and restarts
the card before it gives the lock back.
"""

import os
import shutil
import subprocess
import sys

HANG = 77


class StopAtHang:
    hung = None

    def pytest_runtest_logreport(self, report):
        text = str(report.longrepr or "")
        if "TENSIX TIMED OUT" in text or "BRISC bring-up" in text:
            self.hung = report.nodeid

    def pytest_runtest_logfinish(self):
        if self.hung:
            import pytest

            pytest.exit(f"{self.hung} hung the core. The tests after it did not run.", returncode=HANG)


def main():
    if os.environ.get("TT_LLK_CHILD"):
        import pytest

        sys.path.insert(0, os.getcwd())
        return int(pytest.main(sys.argv[1:], plugins=[StopAtHang()]))

    import tt_umd

    with tt_umd.RobustMutex("CHIP_IN_USE_0_PCIe"):
        # In a process of its own: the driver restarts a card only when no program has it open.
        code = subprocess.call([sys.executable, __file__, *sys.argv[1:]], env={**os.environ, "TT_LLK_CHILD": "1"})
        if code == HANG:
            tool = shutil.which("ttwind-info") or r"C:\Program Files\Tenstorrent\bin\ttwind-info.exe"
            subprocess.check_call([tool, "reset"])
    return code


if __name__ == "__main__":
    sys.exit(main())
