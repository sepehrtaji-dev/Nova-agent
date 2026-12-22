"""Human-friendly error messages for Nova's user-facing interfaces.

Raw exception text (exception class names, errno numbers, socket details) is
useful to developers but confusing to users. These helpers lead with actionable
guidance; callers can append technical details for transparency.
"""


def friendly_error(exc) -> str:
    """Translate a common exception into actionable guidance for non-technical users."""
    name = type(exc).__name__
    text = str(exc)
    lowered = text.casefold()
    if isinstance(exc, ConnectionError) or "connection refused" in lowered:
        return (
            "Can't connect to the local model service. "
            "Make sure Ollama is installed and running, then try again."
        )
    if isinstance(exc, TimeoutError) or "timed out" in lowered or "timeout" in lowered:
        return "The request timed out. Check that the service is running and try again."
    if isinstance(exc, FileNotFoundError):
        return "A required file or program is missing. Check the setup and try again."
    if not text:
        return f"Something went wrong ({name}). Please try again."
    return f"Something went wrong: {text}"
