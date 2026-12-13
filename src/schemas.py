from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class TelemetryPacket(BaseModel):
    frame_id: int
    timestamp: str          # Format "HH:MM", e.g., "00:01" or "12:00"
    zone: str               # e.g., "Main Gate", "Garage", "East Perimeter", "Dock"
    latitude: float
    longitude: float
    altitude_m: float
    drone_status: str = "PATROLLING"


class DetectedEntity(BaseModel):
    label: str              # e.g., "truck", "person", "car", "dog"
    attributes: str         # e.g., "blue Ford F150", "person in dark hoodie"
    canonical_key: str      # Normalized tracking key, e.g., "truck:blue_ford_f150"
    activity: str           # e.g., "entering driveway", "loitering", "parked"
    confidence: float = Field(ge=0.0, le=1.0, default=0.92)


class FrameVisionOutput(BaseModel):
    scene_description: str
    entities: List[DetectedEntity]
    risk_cues: List[str] = Field(default_factory=list)


class EntityMemoryRecord(BaseModel):
    canonical_key: str
    label: str
    attributes: str
    first_seen: str
    last_seen: str
    last_frame_id: int = 0
    visit_count: int = 1
    consecutive_frames: int = 1
    zones_visited: List[str] = Field(default_factory=list)


class SecurityAlert(BaseModel):
    alert_id: str
    frame_id: int
    timestamp: str
    zone: str
    severity: AlertSeverity
    title: str
    reasoning: str
    recommended_action: str
    rule_triggered: str


class IndexedFrameRecord(BaseModel):
    frame_id: int
    timestamp: str
    zone: str
    altitude_m: float
    scene_description: str
    entities_summary: str
    object_tags: List[str]
    alert_severity: Optional[AlertSeverity] = None
