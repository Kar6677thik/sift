"""Domain exception hierarchy.

Adapters translate library errors into these at the layer boundary, so use cases and
entrypoints never depend on a third-party exception type.
"""


class SiftError(Exception):
    """Root of every error Sift raises on purpose."""


class InvalidInputError(SiftError):
    """A caller passed a value the domain cannot accept (empty query, k <= 0, ...)."""


class ArtifactError(SiftError):
    """A versioned artifact is missing, corrupt or does not match its manifest."""


class DependencyUnavailableError(SiftError):
    """A dependency (index, model, backend) is not loaded or did not answer in time."""


class OverloadedError(SiftError):
    """Admission control rejected work because a bounded queue is full."""
