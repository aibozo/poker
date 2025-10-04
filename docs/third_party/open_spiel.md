# OpenSpiel Integration

We vendor Google’s OpenSpiel under `third-party/open_spiel` to supply the
native best-response traversal code. The native build links against the C++
targets exported by OpenSpiel.

## Prerequisites

- `third-party/open_spiel` cloned at commit recorded in `docs/third_party/open_spiel.lock` (run `git submodule status` or check the training log).
- Ensure the native build sees the library via CMake options:
  - Set `OPEN_SPIEL_BUILD_WITH_ACPC=ON` so universal poker bindings are compiled.
  - Disable optional components we do not need to keep build time minimal (`OPEN_SPIEL_BUILD_WITH_PYTHON=OFF`, etc.).

## Build Flags

The `native` CMake project adds OpenSpiel via `add_subdirectory(third-party/open_spiel/open_spiel)` and then links `open_spiel` and `open_spiel_core`. Before invoking `make native-build`, export:

```bash
export OPEN_SPIEL_BUILD_WITH_ACPC=ON
export OPEN_SPIEL_BUILD_WITH_PYTHON=OFF
export OPEN_SPIEL_BUILD_WITH_JAX=OFF
# ... additional flags as needed
```

`OPEN_SPIEL_BUILD_WITH_ACPC=ON` is mandatory: without it, universal poker games
are not registered and the native traversal will fail to instantiate the
environment.

## Rebuild Steps

```bash
cd /home/kil/dev/poker
export OPEN_SPIEL_BUILD_WITH_ACPC=ON
export OPEN_SPIEL_BUILD_WITH_PYTHON=OFF
make native-build
make native-test
```

Any new native targets that depend on OpenSpiel should include
`${OPEN_SPIEL_INCLUDE_DIRS}` (provided via the subdirectory add) and link
against `open_spiel::open_spiel`.

