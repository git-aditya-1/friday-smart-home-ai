# Contributing

Read [the architecture](docs/ARCHITECTURE.md), [the security model](docs/SECURITY_MODEL.md), and [developer instructions](AGENTS.md). Keep changes focused and add synthetic or mocked fixtures for regressions. Do not copy local biometrics, recordings, model bundles, credentials, or databases into test fixtures.

~~~powershell
uv sync --locked --extra neural-tts
uv lock --check
uv pip check
uv run --locked --no-sync --extra neural-tts python -m ruff check .
uv run --locked --no-sync --extra neural-tts python -m pytest -q -rs
~~~

Document which checks used fixtures or real devices. Run live APIs and hardware checks separately with explicit consent. In pull requests, identify any changes to authentication, provider data flows, device ownership, or the lockfile.
