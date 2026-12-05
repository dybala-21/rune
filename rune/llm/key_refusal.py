"""A model provider that refuses the API key: the owner is told that, not a generic error.

HTTP 401 is the authentication failure of the providers RUNE calls (Anthropic: authentication_error,
"There's an issue with your API key"; OpenAI: "Incorrect API key provided" / invalid authentication).
Retrying or routing elsewhere with the same key cannot help, so the run stops and says why.
The provider's own text is not repeated: OpenAI's echoes part of the key.
"""

from __future__ import annotations

from rune.llm.failures import request_failure

MESSAGE = "The model provider did not accept the API key (HTTP 401). Check the key RUNE uses for this model."


class KeyRefused(Exception):
    """The provider answered 401 to a request; raised where a failure would otherwise be kept as a fallback."""

    def __init__(self) -> None:
        super().__init__(MESSAGE)


def key_refused(exc: BaseException) -> bool:
    """The provider refused the key, seen as a 401 anywhere in the exception's chain."""
    return isinstance(exc, KeyRefused) or request_failure(exc).status == 401
