# FRIDAY — Intelligent Smart Home AI Assistant

**A biometric-secured, multilingual AI assistant combining computer vision, LLM reasoning, and local automation.**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB)
![Windows 11](https://img.shields.io/badge/Target-Windows%2011-0078D4)
![OpenCV](https://img.shields.io/badge/CV-OpenCV-5C3EE8)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![uv](https://img.shields.io/badge/Dependencies-uv-6E56CF)

**Status:** Final-year engineering prototype · Core recovery implemented · Live acceptance in progress

[Quick start](#quick-start) · [Architecture](#system-architecture) · [Evaluation](#performance-and-evaluation) · [Security](#security-and-privacy) · [Roadmap](#roadmap)

## Overview

FRIDAY explores how a shared-room voice assistant can combine a local login, multilingual interaction, and accountable device actions. It separates identity verification from speech interpretation and command execution so provider output alone cannot authorize a local action. Streamlit provides the dashboard, and a standalone Voice Lab isolates recording, transcription, model responses, and speech playback before testing the integrated flow.

## Capabilities

| Capability | Status |
| --- | --- |
| Facial login, session token, camera release, logout | Implemented. The historical LBPH login workflow was exercised locally. |
| Owner password recovery | Implemented and automated checks pass. Live provisioning and login remain acceptance checks. |
| YuNet and SFace trial backend | Model integrity and synthetic inference checked. Candidate promotion requires independent testing and a recorded trial login. |
| English, Hindi, and Hinglish voice workflow | Implemented with Groq Whisper and GPT-OSS. Synthetic API checks passed. Representative recorded speech still needs acceptance testing. |
| Local SAPI and opt-in Edge neural TTS | Four Edge voices synthesized audio. Pygame decoded a mixed-language sample with silent output. Audible quality remains pending. |
| Local MP3 controls | Shared authenticated Pygame controller for the dashboard and supported voice commands. Cued voice playback and logout remain live acceptance checks. |
| Light controls | Mock responses only. ESP32 control is planned. |

## System architecture

```mermaid
flowchart LR
    User["Local browser"] --> UI["Streamlit dashboard"]
    Camera["Webcam"] --> Face["Haar and LBPH or YuNet and SFace"]
    Face --> Gate["Authorization gate"]
    Recovery["Owner recovery"] --> Gate
    UI --> Voice["FRIDAY audio worker"]
    Voice -->|"Consented speech and text"| Groq["Groq Whisper and GPT-OSS"]
    Voice -->|"Optional response text"| Edge["Edge neural speech"]
    Voice --> SAPI["Local SAPI speech"]
    UI --> Tools["Validated local tools"]
    Voice --> Tools
    Gate --> Tools
    Tools --> Player["Local Pygame player"]
    Gate --> Audit["Redacted SQLite events"]
```

The camera belongs to one worker. After facial verification, the default browser session can remain logged in with the camera released. The serialized voice worker avoids simultaneous capture and synthesis, and the dispatcher rechecks the original session token before a protected action. See [architecture details](docs/ARCHITECTURE.md) for the voice pipeline, facial verification flow, tool execution, session lifecycle, and planned orchestration.

## AI and machine learning

- **LBPH baseline.** Haar Cascade detects a face. The app crops and resizes it to grayscale, fits histograms from the enrolled identity’s training sessions, and compares the prediction distance with a validation-derived cutoff.
- **SFace trial.** YuNet locates five landmarks for alignment. Pretrained SFace extracts a normalized embedding from a fresh color frame. Enrollment builds an owner template from local samples. It does not train the pretrained neural network. Cosine similarity is compared with a validation-only cutoff, followed by an independent holdout comparison against saved LBPH.
- **Speech and language.** Groq Whisper transcribes consented 16 kHz mono audio. GPT-OSS answers conversational requests and can propose allowlisted tools. Straightforward music commands can use a deterministic local route, while inferred speech actions require explicit confirmation.

## Technology stack

| Area | Implemented |
| --- | --- |
| Language and UI | Python 3.11, Streamlit |
| Vision and ML | OpenCV contrib, NumPy, local LBPH, OpenCV Zoo YuNet and SFace |
| Generative AI | Groq SDK, GPT-OSS |
| Speech processing | SoundDevice, SciPy, Whisper |
| Speech synthesis | Windows SAPI through pyttsx3, optional Edge TTS |
| Storage and playback | SQLite, versioned local model metadata, Pygame |
| Developer tooling | uv, pytest, Ruff, Windows GitHub Actions workflow |
| Upcoming IoT | ESP32, serial control, Arduino firmware |

## Performance and evaluation

The historical LBPH holdout accepted **26 of 30 genuine samples (86.7%)** and rejected **4 of 30 (13.3%)**. This is a small, single-owner test at a saved cutoff of about 37.04, with **no measured false-acceptance rate**. The recorded median model-only inference time was about 8.64 ms. Real webcam processing includes additional work.

Both Whisper variants transcribed the same fixed synthetic English sample. Both GPT-OSS models completed six synthetic text cases. These results do not establish live microphone accuracy, audible multilingual quality, or SFace recognition performance. See [benchmarks and acceptance criteria](docs/BENCHMARKS.md) for test coverage and protocol.

The Windows release check passed **129 automated tests**, with one directory-symlink test skipped because the host restricted symlink creation.

## Security and privacy

Biometric capture, alignment, matching, and model storage stay local. Owner recovery is provisioned from a trusted local terminal using salted scrypt and persistent rate limiting. Authorization is browser-owned and checked at execution. Logout revokes the token and prevents pending work from dispatching actions.

Groq receives speech and conversation data when used. Edge TTS is an **unofficial online integration** that sends response text after separate opt-in. Session login establishes a recognized face at login time. It neither verifies the speaker nor provides validated liveness detection. The system is a local academic prototype. See the [security model](docs/SECURITY_MODEL.md) and [reporting policy](SECURITY.md).

## Quick start

From the repository root on Windows 11, install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```powershell
uv python install 3.11.15
uv sync --locked --python 3.11.15
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Copy the template only on a fresh setup. Add a Groq API key in your local `.env` for cloud transcription and chat. For optional neural speech, run `uv sync --locked --extra neural-tts`.

```powershell
uv run --locked --no-sync python -m streamlit run smart_home_ai/dashboard/voice_lab.py --server.address 127.0.0.1
uv run --locked --no-sync python -m streamlit run smart_home_ai/dashboard/friday.py --server.address 127.0.0.1
```

Run one app at a time. The Voice Lab can run without enrollment. For FRIDAY login and full setup, follow the [setup guide](docs/SETUP.md) to enroll the owner, build a model or provision recovery, and obtain pinned OpenCV Zoo weights for the optional SFace trial.

## Repository structure

```text
.github/workflows/       Windows CI
.streamlit/              Loopback Streamlit defaults
docs/                    Architecture, benchmarks, security, and setup
firmware/esp32_led/      Reserved firmware placeholder
smart_home_ai/
  assistant/             Capture, conversation, tool dispatch, and TTS
  dashboard/             FRIDAY, authentication, enrollment, training, Voice Lab
  devices/               Reserved device package
  diagnostics/           Device and provider probes, voice evaluation corpus
  media/                 Local music controller
  runtime/               Cross-process resource locking
  security/              Authorization and owner recovery
  storage/               Datasets, model bundles, and audit events
  vision/                Eligibility checks, recognition, enrollment, evaluation
tests/                   Synthetic and mocked regression tests
pyproject.toml           Declared dependencies
uv.lock                  Reproducible dependency resolution
```

## Engineering decisions

- **Pretrained embeddings** reduce the cost of identity enrollment, while separate calibration and holdout sessions establish operating evidence for this specific environment.
- **Session-based authentication** releases the camera and supports conversational continuity. Expiry, logout, and dispatch-time checks bound the trust placed in the session.
- **Isolated speech diagnostics** help distinguish poor capture from transcription errors and unavailable playback voices.
- **Groq inference and optional TTS** make cloud features replaceable while playback, biometric processing, and recovery stay local.
- **A locked environment and mocked tests** make regressions reproducible without personal fixtures or external credentials.

No screenshots are included. For a future demo, use a consented or synthetic input, crop out account and terminal information, and review frames, filenames, and scores before sharing.

## Roadmap

- Finish live acceptance for speech, playback, recovery, and face authentication.
- Evaluate more varied lighting and independent unknown-person sessions.
- Add advanced agent orchestration, web search, news, and weather.
- Implement and test ESP32 serial control, then consider gesture recognition.

See [project plan](PROJECT_PLAN.md), [milestones](TASKS.md), and [contribution guidelines](CONTRIBUTING.md).

## Acknowledgments

Built with [OpenCV](https://opencv.org/), [OpenCV Zoo](https://github.com/opencv/opencv_zoo), [Groq](https://console.groq.com/docs), [OpenAI Whisper](https://github.com/openai/whisper), [GPT-OSS](https://github.com/openai/gpt-oss), [Streamlit](https://streamlit.io/), [Pygame](https://www.pygame.org/), and [uv](https://docs.astral.sh/uv/). The pinned YuNet and SFace model directories carry MIT and Apache-2.0 notices respectively. Verify their upstream terms before redistributing the weights. Project license selection is pending.
