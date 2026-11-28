# Security model

[Back to the README](../README.md)

FRIDAY runs on a trusted Windows workstation and binds the dashboard to loopback. The project assumes the workstation owner protects filesystem access and provisioning. Keep this prototype away from public interfaces and real locks or safety-critical loads.

- **Identity.** Biometrics are captured with consent and processed locally. SFace selection requires a local candidate and a recorded trial login before becoming the configured default. Baseline recognition has no validated liveness detection, and neither a face match nor a recovery login verifies who is speaking.
- **Recovery.** The local CLI provisions a unique salt and a scrypt digest. SQLite holds an escalating, persistent attempt limit. The dashboard verifies an existing credential only. Failure to verify or audit a grant leaves access locked.
- **Sessions and tools.** Tokens are bound to the browser owner. Logout and lease expiry invalidate authorization. The dispatcher validates tool arguments and rechecks the originating token before a side effect. A valid enrollment alone cannot authorize arbitrary execution.
- **Data flows.** Explicit microphone/upload controls precede Groq audio transcription. Conversational requests use Groq text inference. Separate Edge consent allows response text to leave the workstation for unofficial neural synthesis. The local SAPI path keeps speech synthesis on-device. Provider request policies and retention are governed by the selected provider.
- **Storage.** The repository excludes credentials, captures, embeddings, biometric models, receipts of login state, audio, music, SQLite state, environment packages, caches, and local archives. The application uses ephemeral audio buffers and session-scoped conversation state.

Read [SECURITY.md](../SECURITY.md) before reporting a vulnerability or sharing diagnostics.
