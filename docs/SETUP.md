# Setup on Windows

[Back to the README](../README.md)

## Environment

Use Windows 11, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Python 3.11.15. Run commands from the checkout root in PowerShell.

~~~powershell
uv python install 3.11.15
uv sync --locked --python 3.11.15
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

The basic installation can use local enrollment, recovery, SAPI, and music without Groq. Create a key in the [Groq console](https://console.groq.com/keys) for cloud chat and transcription, then edit the ignored local file and set GROQ_API_KEY. Keep the key out of terminal output, issues, and screenshots. The default model IDs can be overridden in that file. Use this optional dependency for neural voice previews and playback:

~~~powershell
uv sync --locked --extra neural-tts
~~~

## Voice Lab and diagnostics

~~~powershell
uv run --locked --no-sync python -m streamlit run smart_home_ai/dashboard/voice_lab.py --server.address 127.0.0.1
~~~

Choose the microphone and enable consent. Record, stop, and listen locally before comparing Whisper variants. Try one reference per language, then the full corpus. Typed requests can compare both GPT-OSS models independently. Voice previews require separate opt-in for Edge. Keep the lab and FRIDAY in separate runs to avoid competing for audio devices.

~~~powershell
uv run --locked --no-sync python -m smart_home_ai.diagnostics config
uv run --locked --no-sync python -m smart_home_ai.diagnostics microphone
uv run --locked --no-sync python -m smart_home_ai.diagnostics speech
uv run --locked --no-sync python -m smart_home_ai.diagnostics groq
~~~

## Owner enrollment and login

1. Launch the enrollment page and register yourself.
2. Select the existing entry, confirm consent, and collect varied training crops. Collect validation and test in separate sittings. The default targets are 100, 20, and 30.
3. Stop enrollment. Launch the training page, review the audit, and train LBPH only when the splits are ready.
4. Provision recovery interactively using the trusted local CLI. With multiple member records, pass the intended existing ID using --member-id. Supply the password only at the prompt.
5. Stop open Streamlit apps, then launch FRIDAY and verify either the face flow or the separately provisioned owner password flow.

~~~powershell
uv run --locked --no-sync python -m streamlit run smart_home_ai/dashboard/enrollment.py --server.address 127.0.0.1
uv run --locked --no-sync python -m streamlit run smart_home_ai/dashboard/training.py --server.address 127.0.0.1
uv run --locked --no-sync python -m smart_home_ai.security.recovery
uv run --locked --no-sync python -m streamlit run smart_home_ai/dashboard/friday.py --server.address 127.0.0.1
~~~

Run the launch commands one at a time and stop each server with Ctrl+C. If recovery is provisioned, a missing face model does not prevent recovery login. An audited recovery success retires any local temporary LBPH live override on subsequent model loads. Keep AUTH_MODE=session for the camera-release workflow.

To test playback, place your own authorized MP3 in the ignored music directory configured by MUSIC_DIRECTORY. Confirm the dashboard controls, then try a spoken command. Verify that logout stops playback, revokes authorization, and rejects pending tool dispatches.

## Optional YuNet and SFace setup

The source checkout has no biometric weights or local dataset. Download the official [YuNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) and [SFace](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) weights. The upstream model directories identify MIT and Apache-2.0 terms respectively. Verify both files before inference.

~~~powershell
$revision = '48b10fa505aeb51fbd127fc60a5c660040e823b7'
$base = "https://media.githubusercontent.com/media/opencv/opencv_zoo/$revision/models"
$directory = 'models/opencv-zoo'
New-Item -ItemType Directory -Path $directory -Force | Out-Null
$weights = @{
  'face_detection_yunet/face_detection_yunet_2023mar.onnx' = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
  'face_recognition_sface/face_recognition_sface_2021dec.onnx' = '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'
}
foreach ($entry in $weights.GetEnumerator()) {
  $target = Join-Path $directory (Split-Path -Leaf $entry.Key)
  if (-not (Test-Path $target)) {
    Invoke-WebRequest -Uri "$base/$($entry.Key)" -OutFile "$target.download"
    if ((Get-FileHash "$target.download").Hash -ne $entry.Value) { throw 'Weight hash mismatch' }
    Move-Item -LiteralPath "$target.download" -Destination $target
  }
  if ((Get-FileHash $target).Hash -ne $entry.Value) { throw 'Weight hash mismatch' }
}
~~~

Stop FRIDAY before collecting. Type YES only with the participant's consent. Press Space to save and Escape to finish. Open each command in a separate sitting. Vary light, pose and appearance. The test and validation volunteers must be different people.

~~~powershell
uv run --locked --no-sync python -m smart_home_ai.vision.color_enrollment --split train --condition daylight --count 15
uv run --locked --no-sync python -m smart_home_ai.vision.color_enrollment --split train --condition evening --count 15
uv run --locked --no-sync python -m smart_home_ai.vision.color_enrollment --split validation --condition indoor --count 15
uv run --locked --no-sync python -m smart_home_ai.vision.color_enrollment --split validation --condition indoor --unknown volunteer-a --count 15
uv run --locked --no-sync python -m smart_home_ai.vision.color_enrollment --split test --condition evening --count 15
uv run --locked --no-sync python -m smart_home_ai.vision.color_enrollment --split test --condition evening --unknown volunteer-b --count 15
uv run --locked --no-sync python -m smart_home_ai.vision.face_benchmark --publish-trial
~~~

The benchmark requires a saved LBPH model and compares it at its saved cutoff. It gates publication on minimum scored groups, genuine access, and zero observed test false accepts. Select SFace while locked for a trial. Set FACE_BACKEND=sface only after successful live validation. A new candidate needs a new trial. Set FACE_BACKEND=lbph to select the historical backend.

## Troubleshooting

- **Camera busy.** Stop other capture apps and FRIDAY. Check Windows camera privacy settings, then run the webcam diagnostic from a local desktop terminal.
- **No transcript.** Check the selected microphone and both consent controls. Use manual Voice Lab capture and listen to the recording before sending it to Groq.
- **Hindi audio unavailable.** Check installed language-compatible SAPI voices or select the optional Edge provider. Edge requires network access.
- **No MP3.** Check the configured local music directory and mixer. The checkout contains no tracks.
- **Device unavailable.** LED operations are mocks. Keep the dashboard bound to 127.0.0.1 and test hardware only when an implemented transport is available.
