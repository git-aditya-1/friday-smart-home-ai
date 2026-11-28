# Benchmarks and acceptance

[Back to the README](../README.md)

| Check | Observed result | What it establishes |
| --- | --- | --- |
| Historical LBPH holdout | 26 of 30 genuine crops accepted, four rejected. Median model inference about 8.64 ms. Saved cutoff about 37.04. | Genuine-only results for one owner at the saved cutoff. No false-acceptance rate can be estimated from this holdout. |
| SFace setup | Pinned model hashes verified. OpenCV loaded the weights and generated a normalized 128-element vector from synthetic input. | Runtime compatibility. Genuine acceptance and impostor rejection are unmeasured. |
| Whisper | Both variants returned the expected text for one fixed synthetic English sentence. Observed request time was about 0.57 s for Turbo and 0.46 s for Large v3. | API and PCM path smoke test. Single timings do not rank the models. |
| GPT-OSS | 20B and 120B completed six synthetic cases each spanning English, Hindi, Hinglish, Python, math, and a follow-up. | Small connectivity and response sanity check. |
| Edge TTS | Four voices returned audio. Both segments of a mixed-language sample decoded with silent SDL output. | Network synthesis and decoding. Audible intelligibility is unmeasured. |
| Player | Pygame loaded the local MP3. | Mixer and file loading. Spoken-initiated playback and logout remain live checks. |
| Release suite | 129 passed, one Windows directory-symlink test skipped. Ruff, uv checks, and 48 import smoke checks passed. | Repository-level checks with synthetic fixtures and mocked devices. |

## Evaluation protocol

For an embedding trial, capture complete color frames in separate owner enrollment, validation, and test sittings. Include different consented unknown volunteers in validation and test. Choose the similarity threshold using validation only, then report genuine acceptance, false rejection, false acceptance, unscored frames, and timing on fresh independent test inputs. The current publication contains neither biometric fixtures nor SFace accuracy claims.

For speech, use the 30 reference utterances in the Voice Lab. Listen to the native recording first. Compare both Whisper models on the same consented recording. Check word error rate and exact local routing with human review for code switching, transliteration, and numerals. Separately listen to generated output and confirm pronunciation and playback controls.

For an end-to-end acceptance check, verify local recovery, camera release, session continuity, mixed speech, music playback, and logout while work is pending. Historical development evidence remains in [milestones](../TASKS.md).
