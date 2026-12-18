"""Exception types shared across the AAVAIL package."""

from __future__ import annotations


class AAVAILError(Exception):
    """Base class for all package-specific errors."""


class DataSourceError(AAVAILError):
    """The invoice data directory or one of its files is missing or invalid."""


class UnknownSeriesError(AAVAILError):
    """A country/series was requested that has no trained model."""

    def __init__(self, series: str, available: list[str] | None = None) -> None:
        self.series = series
        self.available = sorted(available or [])
        message = f"no model for series '{series}'"
        if self.available:
            message += f"; available series: {', '.join(self.available)}"
        super().__init__(message)


class FeatureRangeError(AAVAILError):
    """A target date cannot be featurised from the available history."""


class ModelNotFoundError(AAVAILError):
    """No trained model file exists for the requested series."""
