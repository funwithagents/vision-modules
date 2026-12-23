---
code:
  - .github/workflows/ci.yml
  - pyproject.toml
tests:
---

# Continuous integration

**Status:** Updated

## Purpose

Both test tiers run on GitHub's hosted runners for every pull request and every push to `main`. This makes the verification gate in [AGENTS.md](../AGENTS.md) (lint, type check, tests) a machine's verdict on each change, not only a local command. CI runs what the tiers already run without credentials or hardware ([testing.md](testing.md)): the whole fast tier, and the live tier over the committed fixture images, with each skip read as part of the verdict. Like [testing.md](testing.md), this is a cross-cutting practice, not a runtime concept. Nothing here ships in the library; the workflow is the only file that implements it.

## Decided

### The runners

- **GitHub-hosted runners on the free tier.** The static gate and the live tier run on `ubuntu-24.04` (x86_64). The fast tier runs there and also on `macos-15` (arm64) and `windows-2025` (x86_64). The hand pipeline also runs on `ubuntu-24.04-arm` (Linux arm64), the fourth platform it supports ([project.md](project.md) "Platforms"). Intel Macs have no runner. Each image is pinned by name rather than `*-latest`, so the OS under the jobs changes only when someone bumps the pin. There is no self-hosted runner. The repo is public, so every runner is free.
- **The fast tier runs on the three platforms where everything installs.** It needs no network, camera or model ([testing.md](testing.md)), so it runs unchanged on all three runners. Each runner is where that platform's own behaviour meets a real machine: the dependency markers of the lock, file paths and atomic renames (`ensure_model`), thread and timer timing in the pipeline runtime, and the subprocess import test. Development happens on macOS, so the Linux and Windows entries are where those platforms are exercised. A failure that shows up only on one platform is a library bug to fix, not a reason to drop the platform.
- **The live tier runs on Linux.** The live tests run the real models (the hand detector and the gesture classifier on ONNX Runtime, MediaPipe's face landmarker) over fixture images, so they could run anywhere. But a macOS runner would mostly repeat the developer's own local run, on worse hardware. Linux is the platform no local run covers, and its builds are the most likely place for the numeric tolerances (face orientation, box overlaps) to drift away from Apple Silicon. See open question 1.
- **Linux arm64 runs what installs there.** The `dev` group cannot sync on Linux arm64, because `face-mediapipe` has no wheel there ([project.md](project.md) "Platforms"; open question 3). So the `arm64` job syncs the core, the `hand` and `opencv` extras and the `test` group, and runs the part of both tiers that needs nothing else: the core, stream, pipeline, hand, gesture classifier, snapshot and face tests of the fast tier, and the hand, gesture classifier and whole-chain tests of the live tier. It is the only place the models a robot runs meet an arm64 CPU before a robot does.
- **One Python version**, 3.12: the floor of `requires-python` and the version `.python-version` names. uv installs it on the runner.
- **Only the `e2e` job has system packages.** Every Python dependency comes as a wheel on every runner. On Linux, though, MediaPipe's native library loads the system's OpenGL ES and EGL libraries, which the Ubuntu runner image lacks. The `e2e` job apt-installs `libgles2` and `libegl1` before the sync, the same recipe the README gives Linux users of the face detector ([project.md](project.md) "Platforms"). The fast tier never instantiates a MediaPipe task, and the `arm64` job installs no MediaPipe, so neither needs an apt step; macOS and Windows need none at all.

### The workflow

There is one file, `.github/workflows/ci.yml`. It triggers on `pull_request`, on `push` to `main`, and on `workflow_dispatch`. Concurrency is one run per ref: a newer push cancels the older run still in flight.

| Job | What it runs |
|---|---|
| `check` | `uv sync --locked`, then `ruff check .`, `ruff format --check .` and `pyright`: the static gate, on Linux |
| `fast-tier` | `uv sync --locked`, then `pytest`, the fast tier, **once per platform**: a three-entry matrix (`ubuntu-24.04`, `macos-15`, `windows-2025`) with `fail-fast: false`, so one platform's failure leaves the others running |
| `e2e` | `libgles2` and `libegl1` apt-installed, `uv sync --locked`, the model cache restored, then `pytest tests-e2e -rs`: the live tier on Linux |
| `arm64` | on `ubuntu-24.04-arm`: `uv sync --locked --no-default-groups --group test --extra hand --extra opencv`, the model cache restored, then `pytest` over the fast-tier files named below and `pytest -rs` over the three live files named below |

The `arm64` job's files are listed in the workflow, not globbed, so a new test file joins it by an explicit edit: `tests/test_core_imports.py`, `test_stream.py`, `test_pipeline.py`, `test_hand.py`, `test_gesture_classifier.py`, `test_snapshot.py` and `test_face.py` (which runs on a fake landmarker); `tests-e2e/test_hand_live.py`, `test_gesture_classifier_live.py` and `test_hand_pipeline_live.py`. The files left out import what the job does not install: the demo (`gradio`), the face detector's live test (`mediapipe`), the project map (nothing platform-specific to learn there).

The six jobs run side by side, each on its own runner, and none waits for another. A run takes as long as its slowest job. Putting the tiers behind the static gate would only save runner time on a commit that fails lint, which costs nothing on a public repo, and it would add the gate's time to every green run. Each job installs its own environment.

- **`--locked`.** The sync fails when `uv.lock` doesn't match `pyproject.toml`, so a dependency edit can only land together with its relock.
- **The `dev` group installs whole** in `check`, `fast-tier` and `e2e`, as it does locally: every extra (`opencv`, `hand`, `face-mediapipe`) and the `demo` group ([project.md](project.md)). The fast tier imports the demo's helpers, and the live tier needs every model backend. The whole environment is a few hundred MB of wheels, installed in seconds.
- **The format check uses the same command as a local run**: `ruff format --check .`, the check form of the `ruff format .` in [AGENTS.md](../AGENTS.md) "Commands".
- **The fast tier runs as it does locally**: plain `uv run pytest`, serial, with no extra flags and no platform list. The tier takes a few seconds, so it has nothing to parallelise.
- **The live tier runs as it does locally**, serial. `-rs` prints every skip into the job log.
- **Each job has a `timeout-minutes`** well under GitHub's default, so a hung thread fails the job in minutes rather than hours.

### What the live job provides, and what it leaves out

- **Network, and a model cache.** The live tier downloads its models on first use into `~/.cache/vision-modules` (`default_model_path`): the two hand models (8 MB, from the Hugging Face Hub), the gesture classifier (45 MB, a GitHub release asset) and MediaPipe's face bundle (4 MB, from Google's storage). The `e2e` and `arm64` jobs cache that folder. The cache key is the hash of the modules that name the models (`hand.py`, `face.py`, `gesture_classifier.py`), with no prefix restore key. `ensure_model` trusts a file that already exists under its name, so a model URL or digest edited in code has to start from an empty cache and never be served the old file. A cache miss just downloads again, and each download is checked against its pinned digest ([hand.md](hand.md) "Model files and the cache"). If the download fails, the job **fails**: the live tier never skips a model it cannot fetch ([testing.md](testing.md) "Live tier: skip without credentials").
- **Fixtures, not a camera.** Every model test runs on the photos committed under `tests-e2e/fixtures/`. The runner has no camera, so the webcam test stays behind `VISION_MODULES_CAMERA` and skips.
- **Expected skips.** A skip is not a pass. On the runner, the following tests skip by design, and any other skip in the job log is an environment regression to investigate:

| Skips on the runner | Why |
|---|---|
| `test_stream_live.py::test_webcam_publishes_bgr_frames` | no camera on a runner; `VISION_MODULES_CAMERA` is unset |
| `test_hand_live.py::test_mediapipe_detector_returns_at_most_num_hands` | `two_hands.jpg` is an optional fixture, not committed (`tests-e2e/fixtures/README.md`); the test runs once that photo is added |

- **Never in CI:** a webcam, and the Gradio demo served for real (its helpers are covered by the fast tier). Every model runs on the CPU, so nothing is left out for want of a GPU.

### Secrets and protection

- **No secret is required.** No test in either tier needs a credential today. A future key-gated live test reads its key through `require_env` and skips when the repository holds no such secret, and always on a fork's pull request, which never receives one.
- **The status checks to require on `main`** are `check`, the three `fast-tier` entries, `e2e` and `arm64`. Requiring them is a repository setting on GitHub, outside the repo.

### Time budget

`check` takes about 30 s and each `fast-tier` entry 20 to 40 s, Windows the slowest (measured October 2026). `e2e` takes 30 to 45 s and `arm64` about 20 s, model downloads included (measured December 2026). All six run in parallel, so a run takes under a minute once every runner has started; a macOS runner can queue for longer than that. The timeouts (15 min for the static gate and the fast tier, 20 for `e2e` and `arm64`) leave a hung thread minutes, not hours.

## Relationship to the other specs

- **[testing.md](testing.md):** the two tiers and the skip rules CI runs on. CI is the hosted run of that strategy and adds no rule of its own about what a test does.
- **[project.md](project.md):** the supported platforms the jobs cover, the `dev` group CI installs whole and the `test` group the `arm64` job installs instead. `.github/workflows/` is part of the repo shape.
- **[AGENTS.md](../AGENTS.md):** the verification gate CI automates.

## Open questions

1. **The live tier on macOS and Windows.** Each would be one more matrix entry and free on a public repo. It is deferred until a model regression slips through on one of those platforms and not on Linux; the developer's own macOS runs cover macOS today.
2. **More than one Python version.** `requires-python` is `>=3.12` with no upper bound, and the lock resolves for 3.13 and 3.14 too. A Python axis on the fast tier would test that claim. It is deferred until a dependency or a language change makes the floor and the newest version behave differently.
3. **Both tiers whole on Linux arm64.** The `arm64` job runs a named subset because `face-mediapipe` pins a MediaPipe range with no arm64 wheel, so `dev` cannot sync there. MediaPipe publishes arm64 wheels from 1.0. Once [face.md](face.md) validates a 1.x range (its API and its numeric tolerances), the job becomes one more entry of the `fast-tier` matrix plus an arm64 `e2e`, and the file list goes away. Intel Macs get no entry: neither ONNX Runtime nor that MediaPipe range publishes a wheel for them.
