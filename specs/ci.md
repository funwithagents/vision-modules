---
code:
  - .github/workflows/ci.yml
  - pyproject.toml
tests:
---

# Continuous integration

**Status:** Implemented

## Purpose

Both test tiers run on GitHub's hosted runners for every pull request and every push to `main`. This makes the verification gate in [AGENTS.md](../AGENTS.md) (lint, type check, tests) a machine's verdict on each change, not only a local command. CI runs what the tiers already run without credentials or hardware ([testing.md](testing.md)): the whole fast tier, and the live tier over the committed fixture images, with each skip read as part of the verdict. Like [testing.md](testing.md), this is a cross-cutting practice, not a runtime concept. Nothing here ships in the library; the workflow is the only file that implements it.

## Decided

### The runners

- **GitHub-hosted runners on the free tier.** The static gate runs on `ubuntu-24.04` (x86_64). The fast tier runs on one runner per supported platform ([project.md](project.md) "Platforms"): `ubuntu-24.04` (x86_64), `ubuntu-24.04-arm` (arm64), `macos-15` (arm64) and `windows-2025` (x86_64). The live tier runs on all of them but macOS. Intel Macs have no runner. Each image is pinned by name rather than `*-latest`, so the OS under the jobs changes only when someone bumps the pin. There is no self-hosted runner. The repo is public, so every runner is free.
- **The fast tier runs on every supported platform.** It needs no network, camera or model ([testing.md](testing.md)), so it runs unchanged on all four runners. Each runner is where that platform's own behaviour meets a real machine: the dependency markers of the lock, file paths and atomic renames (`ensure_model`), thread and timer timing in the pipeline runtime, and the subprocess import test. Development happens on macOS, so the Linux and Windows entries are where those platforms are exercised. A failure that shows up only on one platform is a library bug to fix, not a reason to drop the platform.
- **The live tier runs on the platforms no local run covers: Linux x86_64, Linux arm64 and Windows.** The live tests run the real models (the hand detector and the gesture classifier on ONNX Runtime, MediaPipe's face landmarker) over fixture images. They need no device, no container, no display and no paid service, so they run on any runner. And what they check depends on the platform: ONNX Runtime and MediaPipe ship a different native build for each, which can fail to load or drift in its numbers (face orientation, box overlaps), and the fast tier, on fakes, sees none of that. arm64 is also where the models a robot runs meet its kind of CPU before a robot does. macOS is left out: it is the development machine, where the live tier runs locally ([AGENTS.md](../AGENTS.md)), and its runners are the scarce ones. See open question 1.
- **Linux arm64 runs both tiers with what installs there.** The `dev` group cannot sync on it, because `face-mediapipe` has no wheel there ([project.md](project.md) "Platforms"; open question 3). Its two entries sync the core, the `hand` and `opencv` extras and the `test` group instead, and run the same commands as the others. The fast tier needs nothing more. In the live tier, the face detector's module skips when MediaPipe is not installed (`pytest.importorskip`), which is an expected skip there and nowhere else.
- **One Python version**, 3.12: the floor of `requires-python` and the version `.python-version` names. uv installs it on the runner.
- **Only the live tier on x86_64 has system packages.** Every Python dependency comes as a wheel on every runner. MediaPipe's native library, though, loads the system's OpenGL ES and EGL libraries, which the Ubuntu runner image lacks. That entry apt-installs `libgles2` and `libegl1` before the sync, the same recipe the README gives Linux users of the face detector ([project.md](project.md) "Platforms"). The fast tier never instantiates a MediaPipe task and the arm64 entries install no MediaPipe, so nothing else needs an apt step.

### The workflow

There is one file, `.github/workflows/ci.yml`. It triggers on `pull_request`, on `push` to `main`, and on `workflow_dispatch`. Concurrency is one run per ref: a newer push cancels the older run still in flight.

| Job | What it runs |
|---|---|
| `check` | `uv sync --locked`, then `ruff check .`, `ruff format --check .` and `pyright`: the static gate, on Linux |
| `fast-tier` | `uv sync --locked`, then `pytest`, the fast tier, **once per platform**: a four-entry matrix (`ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-15`, `windows-2025`) with `fail-fast: false`, so one platform's failure leaves the others running |
| `e2e` | `uv sync --locked`, the model cache restored, then `pytest tests-e2e -rs`: the live tier, on `ubuntu-24.04` (after apt-installing `libgles2` and `libegl1`), `ubuntu-24.04-arm` and `windows-2025`, also `fail-fast: false` |

The arm64 entries add `--no-default-groups --group test --extra hand --extra opencv` to the sync. Every tier entry then runs pytest with `uv run --no-sync`, so the run uses exactly what was synced.

The eight entries run side by side, each on its own runner, and none waits for another. A run takes as long as its slowest entry. Putting the tiers behind the static gate would only save runner time on a commit that fails lint, which costs nothing on a public repo, and it would add the gate's time to every green run. Each entry installs its own environment.

- **`--locked`.** The sync fails when `uv.lock` doesn't match `pyproject.toml`, so a dependency edit can only land together with its relock.
- **The `dev` group installs whole** everywhere but on Linux arm64, as it does locally: every extra (`opencv`, `hand`, `face-mediapipe`) and the `demo` group ([project.md](project.md)). The fast tier imports the demo's helpers, and the live tier needs every model backend. The whole environment is a few hundred MB of wheels, installed in seconds.
- **The format check uses the same command as a local run**: `ruff format --check .`, the check form of the `ruff format .` in [AGENTS.md](../AGENTS.md) "Commands".
- **The fast tier runs as it does locally**: plain `uv run pytest`, serial, with no extra flags and no platform list. The tier takes a few seconds, so it has nothing to parallelise.
- **The live tier runs as it does locally**, serial. `-rs` prints every skip into the job log.
- **Each job has a `timeout-minutes`** well under GitHub's default, so a hung thread fails the job in minutes rather than hours.

### What the live job provides, and what it leaves out

- **Network, and a model cache.** The live tier downloads its models on first use into `~/.cache/vision-modules` (`default_model_path`): the two hand models (8 MB, from the Hugging Face Hub), the gesture classifier (45 MB, a GitHub release asset) and MediaPipe's face bundle (4 MB, from Google's storage). The live entries cache that folder, each its own. The cache key is the hash of the modules that name the models (`hand.py`, `face.py`, `gesture_classifier.py`), with no prefix restore key. `ensure_model` trusts a file that already exists under its name, so a model URL or digest edited in code has to start from an empty cache and never be served the old file. A cache miss just downloads again, where a failed download is tried again and a finished one is checked against its pinned digest ([hand.md](hand.md) "Model files and the cache"). If the download fails, the job **fails**: the live tier never skips a model it cannot fetch ([testing.md](testing.md) "Live tier: skip without credentials").
- **Fixtures, not a camera.** Every model test runs on the photos committed under `tests-e2e/fixtures/`. The runner has no camera, so the webcam test stays behind `VISION_MODULES_CAMERA` and skips.
- **Expected skips.** A skip is not a pass. On the runner, the following tests skip by design, and any other skip in the job log is an environment regression to investigate:

| Skips on the runner | Why |
|---|---|
| `test_stream_live.py::test_webcam_publishes_bgr_frames` | no camera on a runner; `VISION_MODULES_CAMERA` is unset |
| `test_hand_live.py::test_mediapipe_detector_returns_at_most_num_hands` | `two_hands.jpg` is an optional fixture, not committed (`tests-e2e/fixtures/README.md`); the test runs once that photo is added |
| `test_face_live.py`, the whole module, **on `ubuntu-24.04-arm` only** | MediaPipe is not installed: no Linux arm64 wheel in the range `face-mediapipe` pins |

- **Never in CI:** a webcam, and the Gradio demo served for real (its helpers are covered by the fast tier). Every model runs on the CPU, so nothing is left out for want of a GPU.

### Secrets and protection

- **No secret is required.** No test in either tier needs a credential today. A future key-gated live test reads its key through `require_env` and skips when the repository holds no such secret, and always on a fork's pull request, which never receives one.
- **The status checks to require on `main`** are `check`, the four `fast-tier` entries and the three `e2e` ones. Requiring them is a repository setting on GitHub, outside the repo.

### Time budget

`check` takes about 20 s, a `fast-tier` entry 15 to 40 s, Windows the slowest, and an `e2e` entry 20 to 45 s, model downloads included (measured December 2026). All eight run in parallel, so a run takes under a minute once every runner has started. A macOS runner can queue for much longer than that, and GitHub cancels a job it finds no runner for: that calls for a re-run, not a change. The timeouts (15 min for the static gate and the fast tier, 20 for the live tier) leave a hung thread minutes, not hours.

## Relationship to the other specs

- **[testing.md](testing.md):** the two tiers and the skip rules CI runs on. CI is the hosted run of that strategy and adds no rule of its own about what a test does.
- **[project.md](project.md):** the supported platforms the jobs cover, the `dev` group CI installs whole and the `test` group Linux arm64 installs instead. `.github/workflows/` is part of the repo shape.
- **[AGENTS.md](../AGENTS.md):** the verification gate CI automates.

## Open questions

1. **The live tier on macOS.** It would be one more matrix entry, free on a public repo. It is deferred while the developer's own runs cover macOS; revisit if a model regression slips through there, or once others contribute.
2. **More than one Python version.** `requires-python` is `>=3.12` with no upper bound, and the lock resolves for 3.13 and 3.14 too. A Python axis on the fast tier would test that claim. It is deferred until a dependency or a language change makes the floor and the newest version behave differently.
3. **The face detector on Linux arm64.** Its live tests skip there because `face-mediapipe` pins a MediaPipe range with no arm64 wheel. MediaPipe publishes arm64 wheels from 1.0. Once [face.md](face.md) validates a 1.x range (its API and its numeric tolerances), the arm64 entries sync `dev` like the others and the skip goes away. Intel Macs get no entry: neither ONNX Runtime nor that MediaPipe range publishes a wheel for them.
