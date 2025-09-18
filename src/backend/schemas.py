"""Pydantic schemas for FastAPI endpoints."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response returned by the health check endpoint."""

    ok: bool = Field(..., description="True when the service is running")
    time: float = Field(..., description="Unix timestamp when the health check was served")


class EnrollResponse(BaseModel):
    """Response returned when enrolling a new face."""

    enrolled: bool = Field(..., description="Whether the face was successfully enrolled")


class FaceMatch(BaseModel):
    """Single face match candidate."""

    name: str
    distance: float


class FaceSearchResponse(BaseModel):
    """Face search results payload."""

    matches: List[FaceMatch] = Field(default_factory=list)


class EventsQuery(BaseModel):
    """Query parameters for events endpoint."""

    type: Optional[str] = Field(default=None, description="Event type filter")
    since: Optional[float] = Field(default=None, description="Unix timestamp lower bound")


class EventsResponse(BaseModel):
    """Wrapper for events list."""

    events: List[Dict[str, Any]] = Field(default_factory=list)
