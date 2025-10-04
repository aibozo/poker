# Native MCCFR Build Scaffold

This directory holds the upcoming C++ MCCFR implementation referenced in
`docs/mccfr_native_plan.md`. The current contents provide a placeholder static
library so the build pipeline (`make native-build`) can run end-to-end while the
native bindings are under active development.

## Layout
- `mccfr/`: C++ sources (to be replaced with actual OpenSpiel/pybind wrappers).
- `include/`: Public headers exported to Python bindings.
- `tests/`: Minimal ctest targets; expand with real unit tests once native code
  lands.

## Building
Use the Makefile wrapper from the repository root:

```bash
make native-build        # configure + build Release artifacts
make native-test         # run ctest suite
make native-clean        # remove build/native
```

These targets rely on CMake ≥ 3.20 and a C++20-capable compiler. The output
library lives in `build/native/libmccfr_native.a`.

## Next Steps
The Stage 1 native lift will:
1. Replace `placeholder.cc` with actual MCCFR bindings.
2. Add pybind11 glue under `src/evaluation/native/`.
3. Expand tests to cover exploitability parity and regression harnesses.

Document completion of each stage in `docs/mccfr_native_plan.md` and update
`docs/backlog.md` accordingly.

