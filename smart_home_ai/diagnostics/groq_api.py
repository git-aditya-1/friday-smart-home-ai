"""Groq connectivity and in-memory transcription checks."""

from time import perf_counter

import groq

from smart_home_ai.config import Settings

LLM_ALTERNATIVES = ("openai/gpt-oss-120b", "llama-3.3-70b-versatile")
STT_ALTERNATIVES = ("whisper-large-v3", "whisper-large-v3-turbo")


def _client(settings: Settings) -> groq.Groq:
    return groq.Groq(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com",
        timeout=12.0,
        max_retries=0,
    )


def _report_error(error: groq.GroqError, operation: str, started: float) -> None:
    if isinstance(error, groq.APITimeoutError):
        reason = "request timed out"
    elif isinstance(error, groq.APIConnectionError):
        reason = "connection failed"
    elif isinstance(error, groq.AuthenticationError):
        reason = "authentication failed (HTTP 401)"
    elif isinstance(error, groq.RateLimitError):
        reason = "rate limit reached (HTTP 429)"
    elif isinstance(error, groq.APIStatusError):
        reason = f"HTTP {error.status_code}"
    else:
        reason = "Groq SDK error"
    print(f"FAILED {operation}: {reason} in {perf_counter() - started:.2f}s.")


def _model_status(model: str, available: set[str], alternatives: tuple[str, ...], label: str) -> bool:
    if model in available:
        print(f"PASSED {label} model is available to this credential.")
        return True
    print(f"FAILED configured {label} model is unavailable.")
    options = [option for option in alternatives if option in available and option != model]
    if options:
        print(f"{label} alternatives for approval: {', '.join(options)}")
    return False


def run(settings: Settings) -> int:
    if not settings.groq_api_key:
        print("FAILED Groq connectivity: GROQ_API_KEY is missing. Offline checks remain available.")
        return 1
    print("GROQ_API_KEY is configured.")
    operation = "Groq model listing"
    started = perf_counter()
    try:
        with _client(settings) as client:
            listed = client.models.with_raw_response.list()
            available = {model.id for model in listed.parse().data}
            print(f"PASSED model listing: HTTP {listed.status_code} in {perf_counter() - started:.2f}s.")
            llm_available = _model_status(settings.llm_model, available, LLM_ALTERNATIVES, "LLM")
            stt_available = _model_status(settings.stt_model, available, STT_ALTERNATIVES, "Whisper")
            if not llm_available:
                return 1
            operation = "Groq LLM request"
            started = perf_counter()
            response = client.chat.completions.with_raw_response.create(
                model=settings.llm_model,
                messages=[{"role": "user", "content": "Reply with only the word OK."}],
                max_completion_tokens=128,
            )
            choices = response.parse().choices
            content = (choices[0].message.content or "").strip() if choices else ""
            if not content:
                print(f"FAILED LLM: HTTP {response.status_code} returned no confirmation.")
                return 1
            confirmation = "exact OK" if content.upper() == "OK" else "nonempty response"
            print(
                f"PASSED LLM: HTTP {response.status_code}, {confirmation}, "
                f"{perf_counter() - started:.2f}s."
            )
            return 0 if stt_available else 1
    except groq.GroqError as error:
        _report_error(error, operation, started)
        return 1


def transcribe(settings: Settings, wav: bytes) -> int:
    if not settings.groq_api_key:
        print("FAILED Whisper transcription: GROQ_API_KEY is missing.")
        return 1
    started = perf_counter()
    try:
        with _client(settings) as client:
            result = client.audio.transcriptions.create(
                file=("microphone-test.wav", wav, "audio/wav"), model=settings.stt_model,
            )
        if not result.text.strip():
            print("FAILED Whisper transcription returned no text.")
            return 1
        text = result.text.replace(settings.groq_api_key, "[REDACTED]")
        print(f"PASSED Whisper transcription in {perf_counter() - started:.2f}s.")
        print(text)
        return 0
    except groq.GroqError as error:
        _report_error(error, "Whisper transcription", started)
        return 1
