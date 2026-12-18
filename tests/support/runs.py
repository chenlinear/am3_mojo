import hashlib, json, os, sys

import numpy as np

from support.harness import stdout_of
from support.paths import (
    CACHE_SUFFIX,
    LABELS,
    REFERENCE_SUFFIX,
    SUPPORT,
    built_from_another_patch,
    module_fingerprint,
    results_dir,
)

PY = sys.executable


def _current(impl):
    """The results of a patched C++ built from another am3_fixes.patch are not
    those of the current fixes."""
    if impl == "cpp-fixed" and built_from_another_patch():
        raise RuntimeError(
            f"{LABELS[impl]} built from another patch: run `make reference`"
        )


def _run(script, env=None, capture=False, **opts):
    _current(opts.get("impl"))
    args = [
        x for k, v in opts.items() if v is not None for x in ("--" + k, str(v))
    ]
    out = stdout_of(
        [PY, os.path.join(SUPPORT, script)] + args,
        env={**os.environ, **(env or {})},
    )
    return json.loads(out.strip().splitlines()[-1]) if capture else None


def save_npz(out, **arrays):
    """A reader never sees a part of the file. A stopped run, or two runs at
    once, leave a whole file. (If the function writes the file in place, a
    stopped run leaves a part of the file, which _stale takes for current.)"""
    tmp = f"{out}.{os.getpid()}.tmp.npz"
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def run_scenario(impl, scenario, out, steps=None, every=None, env=None):
    _run(
        "run_scenario.py",
        env,
        impl=impl,
        scenario=scenario,
        out=out,
        steps=steps,
        every=every,
    )
    return np.load(out)


DEFINITIONS = [
    os.path.join(SUPPORT, f)
    for f in (
        "scenarios.py",
        "run_scenario.py",
        "reuse_runner.py",
        "codata.py",
        "paths.py",
    )
]


def _made_by(impl):
    """The callers take the fingerprint and the digest before a run. If someone
    rebuilds a module or edits a definition (or restores it with an older time)
    during the run, the output is stale."""
    h = hashlib.sha256()
    for f in DEFINITIONS:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return module_fingerprint(impl) + "\ndefinitions " + h.hexdigest()


def _record(out, made_by):
    with open(out + ".module", "w") as f:
        f.write(made_by)


def _stale(out, impl):
    """The record decides, not the modification times, so that a definition
    file touched or saved without a change keeps the cache. (The function takes
    an npz put back without its own record for current.)"""
    if not os.path.exists(out) or not os.path.exists(out + ".module"):
        return True
    with open(out + ".module") as f:
        return f.read() != _made_by(impl)


def _cache(kind, impl, name):
    """A variant build caches apart from the default builds, because the
    figures and the summary read the outputs of the default builds. A shared
    folder is not safe. A variant's run that stops between its output and its
    record can leave the variant's output under the default's record. Two
    sessions at once can do the same."""
    cpp = impl in ("cpp", "cpp-fixed")
    return os.path.join(
        results_dir(kind + CACHE_SUFFIX + REFERENCE_SUFFIX * cpp), name
    )


def cached_scenario(impl, scenario, rerun=False):
    out = _cache("runs", impl, f"{impl}_{scenario}.npz")
    _current(impl)
    if rerun or _stale(out, impl):
        made_by = _made_by(impl)
        run_scenario(impl, scenario, out)
        _record(out, made_by)
    return np.load(out)


def run_reuse(impl, setup, mode, rerun=False):
    out = _cache("reuse", impl, f"{impl}_{setup}_{mode}.npz")
    _current(impl)
    if rerun or _stale(out, impl):
        made_by = _made_by(impl)
        _run("reuse_runner.py", impl=impl, setup=setup, mode=mode, out=out)
        _record(out, made_by)
    return np.load(out)


def time_scenario(impl, scenario, repeats, env):
    return _run(
        "time_scenario.py",
        env,
        capture=True,
        impl=impl,
        scenario=scenario,
        repeats=repeats,
    )


def profile_scenario(impl, scenario, steps, env=None):
    return _run(
        "profile_scenario.py",
        env,
        capture=True,
        impl=impl,
        scenario=scenario,
        steps=steps,
    )


def setup_scenario(impl, scenario, env=None, kinds=None):
    return _run(
        "setup_scenario.py",
        env,
        capture=True,
        impl=impl,
        scenario=scenario,
        kinds=kinds,
    )


def memory_scenario(impl, scenario, env=None):
    return _run(
        "memory_scenario.py", env, capture=True, impl=impl, scenario=scenario
    )


def api_defaults(impl, out):
    _run("api_defaults.py", impl=impl, out=out)
    with open(out) as f:
        return json.load(f)


def checkpoints(npz):
    return sorted({int(k.split("/")[0]) for k in npz.files})


class Getters(dict):
    """compare() takes an npz, so this dict of arrays by getter has the `files`
    of an npz."""

    files = property(lambda self: list(self))


def config(npz, k):
    pre = f"{k}/"
    return Getters(
        {n[len(pre) :]: npz[n] for n in npz.files if n.startswith(pre)}
    )
