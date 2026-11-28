# SmartHome AI project plan

## Scope

Build a pre-submission MVP on one Windows 11 laptop, initially with one registered owner. Demonstrate local facial authentication, voice and dashboard controls, simulated LED state, local music, and auditable command outcomes. ESP32 and LED hardware are currently unavailable. Keep gesture control, wireless MQTT, embeddings, and experimental liveness for later work. The system is an experimental prototype and must not control real door locks, mains loads, or safety-critical equipment.

## Architecture

```mermaid
flowchart LR
    Camera[Local webcam] --> Vision[Camera and vision worker]
    Vision --> Auth[Authentication state]
    Vision --> Snapshot[Thread-safe snapshots]
    Auth --> Snapshot
    Snapshot --> UI[Streamlit dashboard and fragments]
    UI -->|Enroll or request training| Vision
    Vision <-->|Local samples, models and labels| Artifacts[(Private artifacts)]
    Auth -->|Enable or cancel capture| Voice[Voice worker]
    Mic[Microphone] --> Voice
    Voice -->|Audio and transcript text| Groq[Groq STT and chat]
    Groq -->|Transcript or proposed tool call| Voice
    Voice -->|Offline speech| Speaker[Windows audio output]
    UI -->|Manual action| Controller[Validated command controller]
    Voice -->|Proposed action| Controller
    Auth -->|Session check at dispatch| Controller
    Controller -->|Default hardware mode| Sim[Simulation controller]
    Controller <-->|Request and matched acknowledgment| ESP[USB serial ESP32 and LED]
    Controller --> Player[Local Pygame player]
    Auth --> Audit[(Redacted SQLite audit)]
    Controller --> Audit
    Controller --> Snapshot
    Voice --> Snapshot
    Audit --> UI
```

- Keep one process-local runtime across Streamlit reruns with idempotent startup and explicit shutdown. Fragments poll immutable snapshots and submit requests. Background threads never call Streamlit APIs. Bind the MVP to localhost and enforce one active operator session so a second browser session cannot inherit camera authorization.
- Use independent camera and voice workers, bounded queues, cancellation events, and short locks. The camera worker alone owns the webcam, including enrollment. Pause recognition and revoke the command session during enrollment or model replacement. Serialize serial and playback operations. Release camera, audio, serial and mixer resources and close database connections at shutdown.
- Represent authentication as a session ID with identity and a monotonic expiry. Check it at enqueue and again at the serialized dispatch boundary. Revoke and increment the session generation on identity change, departure, ambiguity, expiry, or camera failure. Drop stale queued requests and suppress stale voice responses. An already transmitted hardware command cannot be recalled. Record its actual outcome and mark state unknown if acknowledgment is missing.
- Configure camera index, capture limits, model and data locations, authentication thresholds and timing, Groq model IDs and timeouts, serial COM port and baud rate, firmware GPIO, music root, and SQLite path separately from service logic.

## MVP requirements and data flow

### Enrollment, training and authentication

Collect consent and display names through a local registration view with automatic webcam capture. Detect faces with a Haar cascade, reject invalid captures, convert to grayscale, crop, resize, and normalize consistently at training and inference. Start with the owner's images and support training LBPH with one identity. Keep training, validation, and test capture sessions separate. Save the model and label mapping together under ignored paths and allow retraining when members are added without changing application code. Use distance-based unknown rejection. Treat 65 as provisional until calibrated on validation sessions. Consented unknown validation and test captures may remain pending, and the corresponding metrics remain unverified until measured.

Evaluate the frozen model once on held-out sessions. With only genuine owner crops, report genuine acceptance, false rejection, and model-only latency. Leave impostor and multiclass metrics unavailable. Phase 6 will require consistent recognition across consecutive single-face frames to unlock. Lock on unknown or multiple faces, expiry, departure, invalid artifacts, or camera failure.

Phase 4 implements a separately launched enrollment page, with no model training. It starts one worker only after the local operator confirms consent. The worker uses a cross-process camera lock shared with the webcam diagnostic and a browser heartbeat. Store verified grayscale PNGs under `dataset/<split>/<member_id>/` and private registry and session metadata in `dataset/members.sqlite3`. Recovery validates the indexed files and resumes from the verified count. A crash may leave an unindexed PNG for manual review. Defaults are 100 training, 20 validation, and 30 testing images. Record each start as a new session and collect each split in a separate sitting. Keep future unknown volunteers in their own validation or test namespace, excluded from enrollment training.

Phase 5 reads indexed crops and session timestamps without rewriting the dataset. Check crop format and dimensions, registry consistency, session overlap, pixel hashes and near-duplicate similarity. Fit OpenCV LBPH on verified training crops only. OpenCV compares local binary pattern histograms over a spatial grid. Use raw validation distances to select a genuine-only provisional cutoff, then freeze it before scoring the independent test crops. Persist the verified version, stable member-ID mapping, preprocessing contract, threshold policy, and measurements privately.

Phase 6 can use `ModelStore.load(...).predictor.predict(crop)` after the shared `preprocess_face` pipeline. Supply names by stable ID from the current local registry. Honor the saved threshold and reject missing or inconsistent models, unknown labels, bad inputs, and inference errors. Later, use separate consented unknown validation and test cohorts with distinct identities where practical. Use genuine and impostor validation scores to choose an operating point, then report unknown acceptance and true rejection on the untouched test cohort. ROC, AUC, and equal error rate require both score distributions and do not replace testing at the chosen operating point.

Phase 7.1 defaults to browser-owned session login. After stable facial verification the worker releases the camera and supervises the browser lease. FRIDAY keeps history and one greeting per login token. Logout invalidates outstanding work. The following face-absence and freshness behavior applies to optional continuous mode.

The live monitor uses the shared camera lock, an explicit browser lease, and one background worker. It reuses enrollment crop quality checks and the saved predictor, then checks ordered observations at a thread-safe authorization gate. Face absence suspends authorization immediately while the session is retained briefly for expiration tracking. Returning requires fresh verification and a new token. Poll immutable snapshots for assistant lifecycle changes, recheck queued tokens at dispatch, and write transitions to local SQLite.

### Voice and command execution

After unlock, greet the authenticated member and ask how to help. Use SoundDevice for bounded recording with silence detection and a maximum duration. Use Groq Whisper Large V3 Turbo for transcription and GPT-OSS 20B through Groq for conversation and proposed tool calls, subject to availability when implemented. Use pyttsx3 for offline speech. Suspend mic capture during speech and music playback. Let the operator use dashboard controls to pause music and restore voice capture.

Cancel microphone capture on revocation and discard results from old sessions. Requests already sent to Groq may still complete. Use a deterministic parser for supported text commands when chat is unavailable. If transcription is unavailable, keep manual dashboard controls usable. Pass manual, parsed, and model-proposed actions through the same typed allowlist and controller. Reject unexpected names, fields, paths, and invalid values. Never expose arbitrary execution.

### ESP32 and music

Define a common device controller interface with simulation and serial implementations. Default to `HARDWARE_MODE=simulation`. The simulator reports its own LED state explicitly as simulated and opens no serial port. Later implement PySerial and Arduino firmware over USB at 115200 baud by default. Enable physical operation only with `HARDWARE_MODE=serial` and the correct `ESP_PORT`. Define framed `LED_ON`, `LED_OFF`, and `STATUS` requests and matched acknowledgments including resulting LED state. Keep baud, GPIO, and timeout configurable. Handle disconnects and timeouts, show unknown physical state when unconfirmed, and query status after reconnecting. Physical ESP32 and LED verification is deferred.

Use Pygame for downloaded local MP3 play, stop, pause, resume, next and volume. Start with `music/music1.mp3` and discover additional local tracks. Constrain canonical paths to the configured music root, reject path escapes including links, and validate volume. Keep local playback independent of cloud availability. YouTube, Spotify, and online music APIs are outside scope.

### Dashboard, storage and privacy

Display the camera at left and assistant activity and conversation at right. Show access granted or denied, member name, assistant locked/listening/processing/speaking, ESP32 connection, confirmed LED state, music state, and manual controls. Include registration, training and evaluation, and recent security and command history views. Gate private detail and enrollment or training behind explicit local operator access, with a deliberate setup path for first enrollment.

Use SQLite for event timestamps, action types, and outcome codes. Use parameterized writes and keep raw audio, frames, API keys, private paths, names and transcripts out of persistent logs. Keep voice history transient and clear it on revocation. Store samples and models in ignored local directories, separate identities from filenames, and give participants a way to withdraw and remove their samples and associated artifacts. Disclose Groq transfers before recording. LBPH is vulnerable to presentation attacks and face recognition does not verify who is speaking.

## Technology and layout

Use Python 3.11 and uv on Windows 11, Streamlit for UI, OpenCV contrib and NumPy for vision, Pillow for image display, scikit-learn/pandas/Matplotlib for evaluation, Groq/SoundDevice/SciPy/pyttsx3 for voice, PySerial with Arduino ESP32 firmware for devices, Pygame for playback, SQLite from the standard library for audit, and python-dotenv for local environment configuration. Use pytest and Ruff for development.

| Directory | Responsibility |
| --- | --- |
| `smart_home_ai/dashboard/` | Future Streamlit entry point, fragments and views |
| `smart_home_ai/runtime/` | Worker lifecycle, snapshots and command dispatch |
| `smart_home_ai/vision/` | Camera ownership, enrollment, training and recognition |
| `smart_home_ai/security/` | Authentication policy and session tracking |
| `smart_home_ai/assistant/` | Recording, transcription, conversation and speech |
| `smart_home_ai/devices/` | Serial protocol and ESP32 adapter |
| `smart_home_ai/media/` | Music library and playback |
| `smart_home_ai/storage/` | SQLite audit and local persistence |
| `firmware/esp32_led/`, `tests/` | Reserved firmware and verification directories |

Load shared settings explicitly from `smart_home_ai/config.py`. Use `smart_home_ai/diagnostics/` to verify connectivity and devices independently of application code. See the [setup guide](docs/SETUP.md#voice-lab-and-diagnostics) for commands and confirmation requirements. Use ignored `datasets/`, `trained_models/`, `recordings/`, and `music/` directories as needed and an ignored SQLite filename for the audit database.

## Delivery phases

1. Set up and verify the locked environment.
2. Define architecture, documentation and package boundaries.
3. Set up centralized configuration and verify Groq and local devices through standalone diagnostics.
4. Collect the consenting owner's facial samples in separate sessions.
5. Implement LBPH training, validation, independent evaluation, and a reusable crop predictor.
6. Integrate the predictor into real-time facial authentication with fail-closed session handling.
7. Add authenticated voice and provider fallbacks.

   FRIDAY uses a single bounded command queue and one serial assistant worker for Zira speech, in-memory voice capture, Groq Whisper transcription and GPT-OSS conversation. Check the original face-session token across provider calls and immediately before every allowlisted mock tool. Cloud wake recognition requires explicit microphone and speech-upload consent. Store conversation in session memory and redact persistent audit events.
8. Integrate guarded local MP3 playback and multilingual FRIDAY. Keep the existing session and shared tool gate, cap output during speech, and suspend automatic recording while music plays by default.
9. Implement ESP32 simulation, serial control, and Arduino firmware.
10. Integrate the final Streamlit dashboard.
11. Run end-to-end integration testing on Windows and finalize documentation.

## FRIDAY 2.0 reliability gates

- **8.1 Capture and local tools.** Compare the two Whisper models on the same explicitly consented in-memory utterance. Verify English, Hindi and Hinglish, complete sentence capture, correct shared-controller playback results, and logout during pending work.
- **8.2 Female multilingual speech.** Define a provider interface feeding the existing serialized speech worker. Compare Windows SAPI (offline, fastest setup, Hindi voice availability varies), a local neural engine (private and offline, model download and machine performance to assess), and Azure Speech (official neural female voices, network latency, text transfer and usage costs). Use the same English, Hindi, and code-switched scripts. Measure first-audio latency and assess pronunciation and voice consistency by ear. Request approval before downloading models or adding paid credentials.
- **8.3 Live information.** Route web and weather separately from local operations. Evaluate Groq `browser_search` in a request without control tools. Groq documents GPT-OSS support alongside local tools and a structured-output incompatibility. Confirm the intended endpoint and citation behavior with a nonprivate smoke test. Use Open-Meteo for weather and geocoding, local timezone handling for date and time, and a bounded parser for calculations. Require source URLs and retrieval times, and publication dates when available. Treat web content as untrusted and prevent it from authorizing actions.
- **8.4 Facial reliability and local recovery.** Compare same-camera capture distances under varied lighting, preserve the published predecessor, and train a candidate only after approval. Select the cutoff using separate consented validation sessions including unknown people and verify once on fresh independent holdouts. Provision recovery credentials through a trusted local owner command, use a salted adaptive password hash and rate limits, and keep the dashboard free of unauthenticated enrollment and reset paths. Compare future embeddings against LBPH under the same evaluation protocol.

Phase 9 follows FRIDAY reliability verification and explicit approval.

## Two-part recovery

Part 1 starts with a source-only local checkpoint and separates microphone capture, transcription, direct text comparison, and TTS in a standalone lab. The integrated app reuses the recorder and serializes microphone and speech with the same local device lease. Voice and UI music actions continue through the single authenticated player. Owner recovery enters the existing browser-owned session after a CLI-provisioned credential verifies. SQLite coordinates rate limits across browser sessions and process restarts. Keep the LBPH baseline active while comparing YuNet-aligned SFace against fresh, independently collected frames.

Part 2 covers broader agent orchestration. Start only after Part 1 passes owner-observed recording completeness, multilingual transcription and speech, playback controls, recovery login, biometric evaluation, and logout cancellation. Hardware work remains gated.

Edge TTS is an optional extra with per-session consent. The serialized voice worker routes English and Hindi segments to compatible voices and plays in-memory audio through the shared mixer. The pinned OpenCV Zoo backend can be tried only after labeled calibration and independent testing publish an eligible candidate. The configured default can promote that candidate only after a recorded live login. The LBPH bundle remains the rollback baseline.
