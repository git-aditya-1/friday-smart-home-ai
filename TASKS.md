# SmartHome AI milestones

Check off a phase only when its acceptance criteria are met. Record the command, result, and whether verification used a fake or a real device. Keep private evaluation artifacts local. Obtain approval before starting the next phase.

- [x] **Phase 1 — Environment.** Git initialized, Python 3.11.15 isolated in `.venv`, requested imports passed, and OpenCV created an LBPH recognizer. The uv lockfile, dependency compatibility, and representative ignore rules passed verification.
- [x] **Phase 2 — Architecture.** Development instructions, project plan with Mermaid, README, milestone criteria, and empty module boundaries are present. Phase 1 configuration and dependencies are preserved.
- [x] **Phase 3 — Configuration, API connectivity and device diagnostics.**
  - [x] **PASSED** — Configuration validates, simulation is active and the Groq credential is configured. The Groq model listing returned HTTP 200, both configured models were listed, and the LLM returned exact `OK` with HTTP 200 in 0.51 seconds.
  - [x] **PASSED** — On this Windows laptop, Haar Cascade loaded and 20 webcam frames arrived at 640×480 and about 17.9 FPS. The default Realtek input supports 16 kHz mono, Windows SAPI listed David and Zira with David as default, and the Pygame mixer loaded `music1.mp3`.
  - [x] **PASSED** — PySerial enumerated eight Bluetooth serial ports (COM3–COM10) without opening any. Arduino CLI and IDE were not found in the checked locations.
  - [x] **PASSED** — On Python 3.11.15, pytest passed all 19 tests and Ruff, `uv lock --check`, and `uv pip check` passed. Git ignores the existing `.env` and MP3 and representative dataset and biometric model paths.
  - [x] **USER CONFIRMED** — Live webcam preview and bounding boxes, microphone recording, Groq Whisper transcription, audible local speech, and audible MP3 playback all worked.
  - [ ] **DEFERRED** — Verify physical ESP32 and LED after hardware is available. This is outside Phase 3 acceptance.
- [x] **Phase 4 — Facial dataset collection.**
  - [x] Implement local member registration, consent-gated capture, private split storage, resumption, and integrity checks.
  - [x] Verify with synthetic images, fake cameras, and a Streamlit app test. Pytest reported 46 passed and 1 skipped because Windows denied test symlink creation. Ruff, `uv lock --check`, and `uv pip check` passed. The dataset paths are ignored, and no private dataset files are tracked.
  - [x] Owner completed manual enrollment and stopped the server. Read-only verification found one member, 149 training, 20 validation, and 30 testing crops, with one session per split and no tracked private dataset files.
  - [ ] **DEFERRED** — Consented unknown-person validation and test samples are optional for this phase.
- [x] **Phase 5 — LBPH model laboratory.**
  - [x] Audit the private dataset without modifying it. Verified 199 grayscale crops with no missing, unreadable, unindexed, or exact cross-split duplicate images, no session overlap, and no pairs flagged by the near-duplicate screen.
  - [x] Implement train-only fitting, validation-only threshold selection, test isolation, atomic model bundle publication, and a fail-closed crop predictor.
  - [x] Verify with synthetic fixtures: 66 tests passed and one Windows directory-link test was skipped. Ruff, `uv lock --check`, and `uv pip check` passed. Dataset and model artifact paths are ignored and untracked.
  - [x] Owner initiated training and confirmed bundle reload. The private model metadata and metrics contain the real results, including 26 of 30 genuine test crops accepted and four rejected. The threshold remains provisional.
  - [ ] **DEFERRED** — Unknown-person evaluation and security threshold calibration require suitable consented samples.
- [x] **Phase 6 — Real-time facial authentication.** Core recognition and authorization workflow manually verified. Remaining timeout and restart checks carry forward to final integration.
  - [x] Reloaded the private Phase 5 bundle read-only. Verified 76 passing tests and one Windows symlink skip, passing Ruff and uv checks, and ignored, untracked biometric and security database paths.
  - [x] Owner confirmed live registered recognition, rejection of one unregistered volunteer, protected mock actions and security logs including multiple-face revocation. Individually unverified timeout and restart scenarios remain pending for final integration. No statistical FAR estimate is available.
- [ ] **Phase 7 — Intelligent voice assistant.** Confirm enrollment identity drives the greeting, recording stops on silence, timeout or revocation, and late responses cannot dispatch commands. Verify Groq models, offline speech, playback and mic exclusion, deterministic text fallback, and manual operation during provider errors.
  - [x] Owner confirmed one facial verification, camera release, one greeting, continuity out of frame, retained context, and logout.
  - [ ] Verify a fresh greeting and empty history after logging in again.
  - [x] Phase 7.1 automated verification. Pytest passed 93 tests with one Windows symlink skip. The mocked camera test verified release at login and browser ownership. A mocked Groq response from a revoked login could not dispatch a tool after a new login.
  - [ ] Manually verify integrated FRIDAY, Microsoft Zira, microphone consent, cloud transcription, conversation, mock dispatch, cancellation and resource release.
  - [x] Automated regression suite: 89 passed, one Windows symlink test skipped. Ruff, lockfile and dependency checks passed. Startup, cancellation, microphone boundaries and tool dispatch were exercised with synthetic inputs and mocked devices or providers.
- [ ] **Phase 8 — Local music and multilingual FRIDAY.** Verify audible playback, protected controls, safe recording while music plays, logout, and English, Hindi and Hinglish conversation. Report Hindi transcription, text and female speech separately.
  - [x] Automated verification passed 105 tests with one Windows symlink skip. Ruff, lockfile, and dependency checks passed.
  - [x] Pygame initialized and loaded the existing MP3 without playback. SAPI listed David and Zira, with no Hindi female voice visible.
  - [ ] Confirm actual audible dashboard playback and live multilingual transcription and conversation. Hindi female speech requires a compatible SAPI voice.
  - [ ] **8.1** Confirm complete utterances, compare both Whisper transcripts on identical consented audio, exercise English/Hindi/Hinglish music commands, check controller confirmations, and verify logout cancellation.
    - [x] 113 tests passed and one Windows symlink test skipped. Ruff and uv checks passed. Groq listed both Whisper models and both GPT-OSS models answered synthetic prompts at 2,048 tokens. Pygame loaded the private MP3 without playback. SAPI enumerated David and Zira only.
  - [ ] **8.2** Evaluate and manually verify multilingual female speech after approval.
  - [ ] **8.3** Verify sourced browser research and structured weather without exposing local control tools.
  - [ ] **8.4** Verify varied-lighting recognition, fresh holdout metrics, and locally provisioned recovery.
- [ ] **Phase 9 — ESP32 simulation, serial controller and Arduino firmware.** Verify serial acknowledgments and errors with a fake transport. Verify the physical LED when hardware is available.
  - [ ] Before starting Phase 9, reproduce the registered-face denial with the per-frame diagnostics. Existing logs identify a face rejection but do not distinguish crop quality from a distance above the saved threshold.
- [ ] **Phase 10 — Final unified dashboard.** Integrate enrollment, training, authentication, assistant and controls.
- [ ] **Phase 11 — Integration testing and documentation.** Verify full Windows workflow, timeout and restart behavior, resource release, and publish final documentation.

## Core recovery

- [ ] **Part 1.** Complete live acceptance before Part 2 or hardware integration.
  - [x] Source-only checkpoint verified. Device enumeration surfaced Realtek input and only English SAPI voices.
  - [x] Added isolated voice lab, session-only 30-utterance scoring, direct chat comparison, SAPI provider interface, local recovery, and an offline facial benchmark harness.
  - [x] Both Whisper endpoints returned the same correct synthetic English transcript. Both GPT-OSS models completed six direct text cases.
  - [x] Pytest passed 124 tests, with one Windows symlink test skipped. The MP3 loaded without playback and uv confirmed dependency and lockfile compatibility.
  - [ ] Verify complete owner recordings and compare English, Hindi, and Hinglish on the 30 utterances. Verify audible multilingual output, integrated spoken controls and logout.
  - [ ] Owner provisions and verifies local recovery. Collect consented fresh frames for the independent facial comparison.
  - [x] Installed optional Edge TTS and generated English and Hindi audio for four live catalog voices. Verified the official YuNet and SFace model hashes and exercised OpenCV alignment and a normalized embedding with synthetic input.
  - [x] 129 tests passed and one Windows symlink test skipped. Ruff, lockfile and dependency checks passed. Both mixed-language MP3 segments decoded through Pygame using silent output.
  - [ ] Audition the Edge voices. Collect independent consented color sessions, compare LBPH and SFace, and verify the SFace trial before enabling it by default. Confirm live password recovery and the return to the saved LBPH cutoff.
- [ ] **Part 2.** Begin advanced orchestration after Part 1 acceptance.

## Repository release

- [x] Documented the implemented system, measured results, limitations, and portable setup. Added a Windows workflow with no real devices or external API credentials required.
- [x] Local release checks passed with 129 tests, one host-dependent symlink skip, Ruff, dependency and lock checks, and 48 imports. The first run exposed a three-second Streamlit AppTest timeout. The test now allows 15 seconds.
- [ ] Public visibility requires a separate final review and explicit approval.
