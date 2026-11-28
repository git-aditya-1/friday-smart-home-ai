# Architecture

[Back to the README](../README.md)

The browser renders state and submits requests. A process-local runtime owns the camera, voice worker, player, and authorization gate. Long-running work stays off the Streamlit execution thread. Cross-process leases prevent supported diagnostics and capture workers from claiming the same device concurrently.

## Voice interaction

~~~mermaid
flowchart LR
    Consent["Session and microphone consent"] --> Record["Record and meter PCM"]
    Record --> Prepare["Convert to mono 16 kHz"]
    Prepare --> Whisper["Groq transcription"]
    Whisper --> Route["Manual, wake or automatic route"]
    Route --> Transcript["Transcript and typed correction"]
    Route --> Local["Exact music command sequence"]
    Route --> Chat["GPT-OSS conversation"]
    Chat -->|"Inferred speech action"| Confirm["Request explicit confirmation"]
    Local --> Dispatch["Authorized dispatcher"]
    Chat --> Answer["Written answer"]
    Dispatch --> Answer
    Answer --> Output["SAPI or opt-in Edge playback"]
~~~

Capture, inference, and speech results are scoped to the originating session. Automatic capture is suspended during music by default. Push-to-talk temporarily silences playback, and speech ducks the music. The standalone Voice Lab starts no authentication or automation worker.

## Facial authentication

~~~mermaid
flowchart TD
    Camera["One camera lease"] --> Backend{"Selected backend"}
    Backend --> Haar["Haar face detection and grayscale crop"]
    Haar --> LBPH["LBPH distance against saved cutoff"]
    Backend --> YuNet["YuNet face and landmark detection"]
    YuNet --> SFace["Alignment and normalized SFace embedding"]
    SFace --> Cosine["Cosine similarity against calibrated cutoff"]
    LBPH --> Confirm["Fresh multi-frame identity confirmation"]
    Cosine --> Confirm
    Confirm --> Session["Issue browser-owned session"]
    Session --> Release["Release camera in session mode"]
~~~

The default remains LBPH unless an eligible SFace candidate has a successful trial login and the operator selects it as the default. Recovery uses the same authorization gate without opening a camera.

## Protected tool execution

~~~mermaid
flowchart TD
    Input["Dashboard, typed request or clear voice command"] --> Schema["Validate tool and arguments"]
    Schema --> Gate{"Originating token and browser valid?"}
    Gate -->|Yes| Controller["Shared controller or labeled LED mock"]
    Gate -->|No| Reject["Block action"]
    Controller --> Result["Report actual controller result"]
    Gate --> Audit["Record redacted authorization outcome"]
~~~

Music requests address discovered MP3 filenames or stems within the configured directory. External model output cannot execute arbitrary software or override authorization.

## Session lifecycle

~~~mermaid
flowchart LR
    Locked["Locked"] -->|"Start face check or submit recovery"| Verify["Verification"]
    Verify -->|Failure| Locked
    Verify -->|Success| Active["Authorized browser session"]
    Active -->|"Logout, lease expiry or termination"| Revoked["Revoke token and invalidate work"]
    Revoked --> Locked
~~~

Continuous mode additionally checks fresh face observations. Session mode preserves authorized interaction after the camera is released. A previously transmitted network request may finish, but its response cannot dispatch an action under a revoked token.

## Planned orchestration

~~~mermaid
flowchart LR
    Request["Request"] --> Router["Planned intent router"]
    Router --> Read["Planned web, news and weather research"]
    Read --> Evidence["Sources and retrieval times"]
    Router --> Proposal["Proposed local action"]
    Proposal --> Gate["Existing authorized dispatcher"]
    Gate --> IoT["Planned ESP32 transport"]
~~~

External research, advanced agent orchestration, weather, and physical ESP32 control are planned. Research content must remain data and cannot authorize commands.
