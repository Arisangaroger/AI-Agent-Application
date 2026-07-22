"""Shared application state."""

from app.config import get_settings
from app.core.orchestrator import Orchestrator

settings = get_settings()
orchestrator = Orchestrator(settings)
