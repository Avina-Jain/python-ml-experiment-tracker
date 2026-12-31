class MLTrackerError(Exception):
    """Base exception for the experiment tracker."""


class InvalidExperimentError(MLTrackerError):
    """Raised when experiment configuration is invalid."""


class ExperimentNotFoundError(MLTrackerError):
    """Raised when an experiment cannot be found."""