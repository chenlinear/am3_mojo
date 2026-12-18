# am3_mojo: build, test, compare with the original C++ AM3, benchmark.
# If .venv is missing, for example after `make clean`, make runs `uv sync`.

PY     := .venv/bin/python
MOJO   := .venv/bin/mojo
RUFF   := .venv/bin/ruff
SRC    := $(shell find src -name '*.mojo')
MODULE := build/am3_mojo.so
ASSERT_MODULE := build-asserts/am3_mojo.so
COUNT_MODULE := build-count/am3_mojo.so
GUARDALLOC := build/guardalloc.dylib
BINDINGS := src/am3_mojo_module.mojo
# This file holds the CPU of the last `make build`.
TARGET_CPU := build/target_cpu
# `mojo build --help` gives this machine's features as the default of
# --target-features. The empty value keeps them out.
CPU_FLAGS := $(if $(AM3_MOJO_TARGET_CPU),\
	--target-cpu '$(AM3_MOJO_TARGET_CPU)' --target-features '')

.PHONY: help build bindings install format reference test-unit test-reference \
        test-asserts guardalloc test build-count benchmark plots \
        literature_checks all clean FORCE
# Without this, make keeps a module that fails its import check as up to date.
.DELETE_ON_ERROR:
# The targets build on each other in the order that `all` lists them and share
# the module and results/. So they run one at a time, also under make -j.
.NOTPARALLEL:

help:
	@echo "make build              build the am3_mojo Python module (build/am3_mojo.so), for this CPU or for AM3_MOJO_TARGET_CPU"
	@echo "make build-count        the build that counts operations (build-count/), for tests/benchmark/speed_limit.py"
	@echo "make install            make 'import am3_mojo' work anywhere in the .venv"
	@echo "make format             format the Mojo (mojo format) and the Python (ruff format)"
	@echo "make reference          download and build the original C++ AM3 (reference)"
	@echo "make test-unit          am3_mojo tests (no C++ needed)"
	@echo "make test-reference     compare am3_mojo with the C++ reference"
	@echo "make test-asserts       the unit tests on a build with bounds checks (slower)"
	@echo "make guardalloc         an allocator that stops bad memory accesses of Mojo code (tools/guardalloc.c, macOS)"
	@echo "make test               all tests (reference tests are skipped if not built)"
	@echo "make benchmark          am3_mojo vs C++ AM3 timings and per-stage profiles, and the step time, set-up time and peak memory over their limits"
	@echo "make plots              comparison, kernel-reuse and added-process figures"
	@echo "make literature_checks  the checks of tests/literature_checks/ (outputs in results/literature_checks/)"
	@echo "make all                format + build + reference + test + benchmark + plots + literature_checks"
	@echo "make clean              delete the builds, the C++ reference, results/literature_checks/, .venv and the caches, also those of Mojo, pytest, pip, uv and Clang outside the project"
	@echo "results go to results/"

$(PY):
	uv sync
$(MOJO) $(RUFF): | $(PY)

build: $(MODULE)
	@$(PY) -W ignore::SyntaxWarning -m compileall -q -j 0 .venv/lib

# $(MOJO) is a prerequisite, because `uv sync` rewrites it when it installs
# another Mojo.
$(MODULE): $(SRC) $(BINDINGS) $(MOJO) $(TARGET_CPU)
	@mkdir -p build
	$(MOJO) build -D ASSERT=none $(CPU_FLAGS) --emit shared-lib -I src \
		src/am3_mojo_module.mojo -o $(MODULE)
	@$(PY) -c "import sys; sys.path.insert(0, 'build'); import am3_mojo; \
		print('built', '$(MODULE)', 'am3_mojo', am3_mojo.__version__)"

# The recipe changes this file only for another CPU. Then make builds the module
# again.
$(TARGET_CPU): FORCE
	@mkdir -p build
	@echo '$(AM3_MOJO_TARGET_CPU)' | cmp -s - $@ || \
		echo '$(AM3_MOJO_TARGET_CPU)' > $@

# Every build runs `gen_bindings.py --check`, so that the bindings always come
# from the current generator and API descriptions.
$(BINDINGS): FORCE | $(PY)
	@$(PY) tools/gen_bindings.py --check || $(PY) tools/gen_bindings.py
FORCE:

bindings: | $(PY)
	$(PY) tools/gen_bindings.py

install: build
	@$(PY) -c "import site, os; p = os.path.join(site.getsitepackages()[0], 'am3_mojo.pth'); \
		open(p, 'w').write(os.path.abspath('build') + '\n'); print('wrote', p)"

format: | $(MOJO) $(RUFF)
	$(MOJO) format -q $(shell find src tests -name '*.mojo')
	$(RUFF) format

reference: | $(PY)
	tests/reference/setup_reference.sh

test-unit: build
	$(PY) -m pytest tests/unit

test-reference: build
	$(PY) -m pytest tests/reference

$(ASSERT_MODULE): $(SRC) $(BINDINGS) $(MOJO)
	@mkdir -p build-asserts
	$(MOJO) build -D ASSERT=all --emit shared-lib -I src \
		src/am3_mojo_module.mojo -o $(ASSERT_MODULE)

test-asserts: $(ASSERT_MODULE)
	AM3_MOJO_BUILD=build-asserts AM3_MOJO_ASSERT=all $(PY) -m pytest tests/unit

# The debugging allocator of tools/guardalloc.c links the Mojo runtime of
# .venv. So make builds it again when `uv sync` installs another Mojo.
$(GUARDALLOC): tools/guardalloc.c $(MOJO)
	@[ "$$(uname)" = Darwin ] || { echo "tools/guardalloc.c runs on macOS only"; exit 1; }
	@mkdir -p build
	lib="$$($(PY) -c 'import modular; print(modular.__path__[0])')/lib" && \
	clang -O1 -g -Wall -Wextra -dynamiclib -o $(GUARDALLOC) tools/guardalloc.c \
		"$$lib/libKGENCompilerRTShared.dylib" -Wl,-rpath,"$$lib"

guardalloc: $(GUARDALLOC)

test: build
	$(PY) -m pytest tests

# tests/benchmark/speed_limit.py needs this build, which counts the operations
# of a step (src/am3_mojo/utils/count.mojo).
$(COUNT_MODULE): $(SRC) $(BINDINGS) $(MOJO)
	@mkdir -p build-count
	$(MOJO) build -D ASSERT=none -D AM3_COUNT=1 --emit shared-lib -I src \
		src/am3_mojo_module.mojo -o $(COUNT_MODULE)

build-count: $(COUNT_MODULE)

benchmark: build $(COUNT_MODULE)
	$(PY) tests/benchmark/benchmark.py
	$(PY) tests/benchmark/speed_limit.py
	$(PY) tests/benchmark/profile_stages.py --scenario blazar_simple
	$(PY) tests/benchmark/profile_stages.py --scenario leptohadronic_all

plots: build
	$(PY) tests/plots/plot_spectra.py
	$(PY) tests/plots/plot_reuse.py
	$(PY) tests/plots/plot_added_processes.py

literature_checks: | $(PY)
	$(PY) tests/literature_checks/run_literature_checks.py

all: format build reference test benchmark plots literature_checks

# A Finder window on the folder can write .DS_Store into .venv while rm deletes
# .venv ("Directory not empty"). The second rm removes what Finder wrote.
# clean also deletes the caches outside the project. The reason is that the
# compile cache of Mojo keeps each compiled version of the sources and can grow
# to tens of GB. Other projects on the computer share these caches, so their
# next builds download and compile again.
clean:
	rm -rf build build-asserts build-count results/runs* results/reuse* results/literature_checks tests/reference/work .pytest_cache .ruff_cache
	rm -rf .venv 2>/dev/null || rm -rf .venv
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf "$$HOME/.cache/modular/.mojo_cache" "$${TMPDIR:-/tmp}/pytest-of-$$USER"
	if [ "$$(uname)" = Darwin ]; then \
		c="$$(getconf DARWIN_USER_CACHE_DIR)"; rm -rf "$$HOME/Library/Caches/pip" "$${c%/}/clang/ModuleCache"; \
	else \
		c="$${XDG_CACHE_HOME:-$$HOME/.cache}"; rm -rf "$$c/pip" "$$c/clang/ModuleCache"; \
	fi
	uv cache clean
