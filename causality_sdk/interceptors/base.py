"""Base interceptor interface for framework integration."""

from abc import ABC, abstractmethod
from causality_sdk.core.tracer import Tracer


class BaseInterceptor(ABC):
    """Abstract base for framework-specific interceptors."""

    def __init__(self, tracer: Tracer):
        """Initialize interceptor.

        Args:
            tracer: Tracer instance for event emission
        """
        self.tracer = tracer

    @abstractmethod
    def install(self) -> None:
        """Install interceptor hooks into target framework."""
        pass

    @abstractmethod
    def uninstall(self) -> None:
        """Remove interceptor hooks from target framework."""
        pass
