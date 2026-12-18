"""The import of am3_mojo works without a python3 on the PATH and leaves the
environment variables as they are (PyInit_am3_mojo in tools/gen_bindings.py).

Each test imports am3_mojo in a new process, because only the first import in a
process runs PyInit_am3_mojo.
"""

import os
import sys

from support.harness import stdout_of
from support.paths import MOJO_BUILD


def in_a_new_process(code, **env):
    env = dict(os.environ, PYTHONPATH=MOJO_BUILD, **env)
    # If the user set one of these, Mojo's runtime needs no python3.
    for name in ("MOJO_PYTHON", "MOJO_PYTHON_LIBRARY"):
        env.pop(name, None)
    return stdout_of([sys.executable, "-c", code], env=env)


def test_import_without_python3_on_the_path(tmp_path):
    """Mojo's runtime looks for a python3 on the PATH. A Linux that has no
    Python of its own has none there, and the import stopped the process."""
    in_a_new_process("import am3_mojo; am3_mojo.AM3()", PATH=str(tmp_path))


def test_import_leaves_the_environment_as_it_was():
    """os.environ does not show what Mojo's runtime sets, but a child process
    does."""
    in_a_new_process(
        "import subprocess\n"
        "def seen():\n"
        "    out = subprocess.check_output('/usr/bin/env', text=True)\n"
        "    return sorted(out.splitlines())\n"
        "before = seen()\n"
        "import am3_mojo\n"
        "assert seen() == before, set(seen()) ^ set(before)"
    )
