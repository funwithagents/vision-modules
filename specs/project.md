---
code:
  - pyproject.toml
tests:
  - tests/test_project_map.py
  - tests/test_core_imports.py
---

# Project

**Status:** Implemented

## Purpose

Structure and tooling for the Vision Modules project itself: Python version, dependency/packaging management with `uv`, repo layout conventions, and development tooling.

## Decided

- **Python version:** 3.12+ minimum.
- **Platforms: macOS arm64, Linux x86_64 and Windows x86_64, with support stated per extra.** What a platform can run is bounded by the wheels its dependencies publish:

  | | macOS arm64 | Linux x86_64 | Windows x86_64 | Linux arm64 | macOS x86_64 (Intel) |
  |---|---|---|---|---|---|
  | core (`numpy`), `opencv` | supported, CI | supported, CI | supported, CI | supported, CI | expected to work, untested |
  | `hand` | supported, CI | supported, CI | supported, CI | supported, CI | not installable |
  | `face-mediapipe` | supported, CI | supported, CI | supported, CI | not installable | not installable |

  - **Four platforms run the hand pipeline.** `numpy`, `onnxruntime`, `pillow` and `opencv-python` publish wheels for macOS arm64, Linux x86_64, Windows x86_64 and Linux arm64, and CI runs on a runner of each ([ci.md](ci.md)). Linux arm64 is a robot's own computer: a Raspberry Pi, a Jetson, a Reachy Mini Wireless. Development happens on macOS arm64. `onnxruntime`'s macOS wheel needs macOS 14 or later.
  - **The `hand` extra needs nothing but wheels.** No system package, no compiler, no second package index: `pip install "vision-modules[hand]"` is the whole install on every platform that has it. This is what lets a host that can only pip-install (a robot's app store) ship the hand pipeline.
  - **`face-mediapipe` is limited by MediaPipe.** The range it pins (0.10.35 up to, not including, 1.0) publishes neither a Linux arm64 wheel nor an Intel Mac one. So `face-mediapipe` cannot install on either, and neither can the `dev` group, which pulls every extra ([ci.md](ci.md) open question 3).
  - **Intel Macs get the core and `opencv`.** `onnxruntime` publishes no Intel Mac wheel, so `hand` cannot install there either. numpy and OpenCV do, so the stream and pipeline runtime, custom stages and snapshots are expected to work, but no CI runs there.
  - **No platform markers hide a gap.** The extras keep their dependencies unconditional. An install on an unsupported platform fails at install time with uv's or pip's "no wheel for this platform", which is the honest error. A marker would let the install succeed, and the failure would come later as an `ImportError` telling the user to install the extra they just installed.

  Code stays platform-neutral: paths go through `pathlib`, with no POSIX-only calls. On Linux, MediaPipe's native library (`face-mediapipe`) loads the system's OpenGL ES and EGL libraries (`libGLESv2.so.2`, `libEGL.so.1`). A desktop install has them; a minimal or server image does not (`apt install libgles2 libegl1`), and the README says so. These are the only system packages the library needs, and only that extra needs them.

  A hardware path can still behave differently by OS (OpenCV picks AVFoundation, V4L2 or Media Foundation for a camera), and that stays behind the live tier's explicit env var ([testing.md](testing.md)).
- **License:** Apache-2.0 (`LICENSE` and the attribution `NOTICE` at the repo root), declared in `pyproject.toml` via `license = "Apache-2.0"` and `license-files = ["LICENSE", "NOTICE"]` so built distributions carry it. Models downloaded at runtime are not part of the repo and keep their own licenses (see the README's License section).
- **Package layout:** `src/` layout — `src/vision_modules/...` — not flat, to avoid accidentally importing an uninstalled package from the repo root.
- **Dependency/venv management:** `uv`. Dev tooling lives in the `dev` dependency group (`uv sync --dev`), not in runtime `dependencies`.
- **Runtime dependencies are split by feature; the core depends on `numpy` alone.** Core `dependencies` hold only `numpy` (the `Frame` / result arrays). That is everything needed to run the stream and pipeline runtime ([stream.md](stream.md), [pipeline.md](pipeline.md)) over a feed the caller provides through a `FrameSource`, and to write custom stages. Every device, codec and model goes in an **optional extra named after the feature**, under `[project.optional-dependencies]`, so a user installs only what they enable:
  - `opencv` = `opencv-python`: opening a webcam, file or URL through `OpenCVSource` (so `StreamProvider(0)` / `StreamProvider("clip.mp4")`, [stream.md](stream.md)) and encoding snapshots ([snapshot.md](snapshot.md)). Any OpenCV wheel variant (`-headless`, `-contrib`, …) provides the same `cv2` module and works just as well. A consumer that already has one can skip the extra. The extra names `opencv-python` only as the default for everyone else.
  - `hand` = `onnxruntime>=1.27,<2` + `pillow`: the shipped hand detector ([hand.md](hand.md)) and the shipped gesture classifier ([gesture_classifier.md](gesture_classifier.md)), both ONNX models on the CPU. About 50 MB of wheels with the core's numpy, and neither needs OpenCV: `[hand]` alone runs the pipeline over a host's own frames.

  - `face-mediapipe` = `mediapipe`: the shipped face detector ([face.md](face.md)). The face family names its extras per backend (`face-<backend>`), because its backends will have unrelated dependencies (MediaPipe today, OpenCV Zoo or an ONNX model for a recogniser later) and a consumer installs only the one it runs. `mediapipe` brings its own `opencv-contrib-python`, so `[opencv,face-mediapipe]` installs two `cv2` variants side by side. This is accepted: they provide the same module.

  `uv add --optional <extra> …` / `pip install "vision-modules[opencv,hand]"`. A new feature family (faces, poses, …) gets its own extra; the `dev` group installs every extra so the full test suite and the demo can import everything.
- **The core imports no optional package at module level.** Importing `vision_modules` (or any of its modules) must succeed with only `numpy` installed. An optional package is imported inside the function or method that needs it: `onnxruntime` and `PIL` in the hand detector's and the gesture classifier's constructors, `mediapipe` in the face detector's, and `cv2` only where OpenCV is actually needed: `OpenCVSource.open()` and the snapshot writer. When one is missing, the `ImportError` names the extra (`pip install "vision-modules[opencv]"`, `[hand]`, `[face-mediapipe]`). Everything else that only needs array operations (the `mirror` flip, BGR→RGB for a model) uses numpy. The root keeps re-exporting every public name ([snapshot.md](snapshot.md), [stream.md](stream.md), …); since no import is eager, that costs a numpy-only user nothing. `tests/test_core_imports.py` pins this: in a subprocess where `cv2`, `mediapipe`, `onnxruntime` and `PIL` are blocked, it imports the package, runs a `StreamProvider` over an injected source through a `Stage`, and checks that the OpenCV-backed paths fail with the `opencv` extra's name, `OnnxHandDetector()` and `HaGRIDResNetClassifier()` with `hand`'s, and `MediaPipeFaceDetector()` with `face-mediapipe`'s.
- **Dev/example-only tooling is a `[dependency-groups]` entry, never a package extra.** A dependency that no library consumer would ever install — because it belongs to something in this repo, not to the library ([hand_demo.md](hand_demo.md)'s `gradio`, for instance) — goes in its own named group under `[dependency-groups]` (PEP 735), pulled into `dev` with `{include-group = "…"}`. This keeps `pip install "vision-modules[...]"` free of dependencies no consumer asked for, while `uv sync --dev` still installs everything needed to run the repo's own scripts and tests. The test runner is its own group, `test` (`pytest`), included by `dev`: a platform where `dev` cannot install (Linux arm64, for `face-mediapipe`) syncs `test` with the extras it does have ([ci.md](ci.md)).
- **Linting/formatting:** `ruff`.
- **Testing:** `pytest`, in two physically-separated tiers — a fast, deterministic, no-network default run (`tests/`, the only tier `testpaths` collects) and an opt-in live tier (`tests-e2e/`) that calls real external services. Full strategy is specced in [testing.md](testing.md).
- **Type checking:** `pyright` (`standard` mode), a dev dependency run via `uv run pyright`. Config lives in `[tool.pyright]` in `pyproject.toml`, targeting `src`, `tests`, `tests-e2e` and `examples` (the demo is spec-governed code and goes through the same gate), pinned to the `.venv`. `examples` is also on pyright's `extraPaths` and pytest's `pythonpath` so the fast tier can import the demo module's helpers.
- **Repo shape:**
  - `src/vision_modules/` — the package, one module per core concept.
  - `specs/` — pre-implementation design docs, one per concept (this folder).
  - `plans/` — implementation plans turning settled specs into buildable steps.
  - `tests/` at repo root, mirroring the `src/vision_modules/` module structure.
  - `tests-e2e/` at repo root, for the live tier above — not collected by the default `pytest` run.
  - `examples/` at repo root — runnable applications built on the library (not part of the package), type-checked with it.
  - `.github/workflows/` — the CI workflow ([ci.md](ci.md)).

## Open questions

None currently.
