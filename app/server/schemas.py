"""Pydantic models for request bodies and the main responses. Mirrored in app/web/src/lib/types.ts.

Large, nested payloads (patient detail, metrics, run events) are typed in types.ts and passed through as
plain dicts here: they are assembled from CSVs and would otherwise be duplicated field by field.
"""
from typing import Any, Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "running", "done", "failed", "stopped"]


class JobCreate(BaseModel):
    type: str
    args: dict[str, Any] = Field(default_factory=dict)
    env: dict[str, Any] = Field(default_factory=dict)
    queue: bool = False


class JobCreated(BaseModel):
    job_id: str
    status: JobStatus


class JobMeta(BaseModel):
    id: str
    type: str
    lane: str
    status: JobStatus
    args: dict[str, Any] = {}
    env: dict[str, Any] = {}
    start: str | None = None
    end: str | None = None
    seconds: float | None = None
    progress: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    curve: list[dict[str, Any]] = []
    artifacts: list[str] = []
    returncode: int | None = None


class StepStatus(BaseModel):
    key: str
    label: str
    file: str
    exists: bool
    updated: str | None = None
    page: str


class Status(BaseModel):
    steps: list[StepStatus]
    disk: dict[str, float]
    lanes: dict[str, Any]
    headline: dict[str, Any]
    counts: dict[str, int]
    recent: list[dict[str, Any]]
    eyecheck: dict[str, Any]


class EyeCheckMarks(BaseModel):
    marks: dict[str, bool | None]   # None removes a mark


class TestRequest(BaseModel):
    confirm: str | None = None
