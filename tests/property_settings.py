"""What every hypothesis suite of this folder shares (task 10.1, issue #77).

- :func:`property_cases`: the settings of a property. The cases are the same on every run
  and machine; ``CYTOPLEX_PROPERTY_SCALE`` multiplies their number and
  ``CYTOPLEX_PROPERTY_SEED`` draws others.
- :func:`attempt`: run something that may only succeed or raise a coded ``CytoplexError``.
"""

import os
import re
from collections.abc import Callable
from typing import TypeVar

import cytoplex
import pytest
from hypothesis import (
    HealthCheck,
    currently_in_test_context,
    event,
    seed,
    settings,
)

_T = TypeVar("_T")
_F = TypeVar("_F", bound=Callable[..., None])


def positive(name: str, default: int) -> int:
    """A positive integer from the environment variable ``name``, else ``default``."""
    text = os.environ.get(name)
    if text is None:
        return default
    if not text.strip().isdigit() or int(text) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {text!r}")
    return int(text)


def property_cases(base_examples: int) -> Callable[[_F], _F]:
    """Settings of a property: ``base_examples`` times ``CYTOPLEX_PROPERTY_SCALE`` cases,
    derandomized unless ``CYTOPLEX_PROPERTY_SEED`` is set (then seeded with it), no example
    database (nothing written into the repo), no deadline (a run's time varies)."""

    def decorate(test: _F) -> _F:
        configured = settings(
            max_examples=base_examples * positive("CYTOPLEX_PROPERTY_SCALE", 1),
            derandomize="CYTOPLEX_PROPERTY_SEED" not in os.environ,
            database=None,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        )(test)
        if "CYTOPLEX_PROPERTY_SEED" in os.environ:
            configured = seed(positive("CYTOPLEX_PROPERTY_SEED", 1))(configured)
        return configured

    return decorate


_CODE = re.compile(r"CP-E\d{3}")


def attempt(action: Callable[[], _T]) -> _T | None:
    """Run ``action``; return ``None`` if it raised a coded ``CytoplexError`` (R10).

    Any other exception (a ``TypeError`` from the bindings, a Rust panic, which PyO3
    raises as a ``BaseException``) fails the test.
    """
    try:
        return action()
    except (KeyboardInterrupt, SystemExit):
        raise
    # A Rust panic reaches Python as PyO3's PanicException, a BaseException.
    except BaseException as error:  # noqa: BLE001
        if not isinstance(error, cytoplex.CytoplexError):
            pytest.fail(
                f"uncoded error {type(error).__module__}.{type(error).__name__}: {error}"
            )
        assert _CODE.fullmatch(error.code), error.code
        assert error.code in str(error), str(error)
        assert error.hint, f"{error.code} has no hint"
        if currently_in_test_context():
            event(f"coded error {error.code}")
        return None
