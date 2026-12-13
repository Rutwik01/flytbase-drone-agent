from typing import Dict, List
from src.schemas import DetectedEntity, EntityMemoryRecord, TelemetryPacket


class EpisodicMemoryStore:
    """Maintains cross-frame entity state, visit counts, dwell duration, and zone history."""

    def __init__(self, reentry_gap_frames: int = 2):
        self.entities: Dict[str, EntityMemoryRecord] = {}
        self.reentry_gap_frames = reentry_gap_frames

    def reset(self):
        self.entities.clear()

    def update(
        self, telemetry: TelemetryPacket, detected_entities
    ) -> List[EntityMemoryRecord]:
        # Support both FrameVisionOutput and List[DetectedEntity]
        if hasattr(detected_entities, "entities"):
            detected_entities = detected_entities.entities

        updated_records = []
        for entity in detected_entities:
            key = entity.canonical_key
            if key not in self.entities:
                record = EntityMemoryRecord(
                    canonical_key=key,
                    label=entity.label,
                    attributes=entity.attributes,
                    first_seen=telemetry.timestamp,
                    last_seen=telemetry.timestamp,
                    last_frame_id=telemetry.frame_id,
                    visit_count=1,
                    consecutive_frames=1,
                    zones_visited=[telemetry.zone],
                )
                self.entities[key] = record
            else:
                record = self.entities[key]
                frame_gap = telemetry.frame_id - record.last_frame_id

                if frame_gap == 1:
                    # Continuous presence across consecutive frames (dwell time)
                    record.consecutive_frames += 1
                elif frame_gap >= self.reentry_gap_frames:
                    # Entity left and returned later -> increment visit_count
                    record.visit_count += 1
                    record.consecutive_frames = 1

                record.last_seen = telemetry.timestamp
                record.last_frame_id = telemetry.frame_id
                if telemetry.zone not in record.zones_visited:
                    record.zones_visited.append(telemetry.zone)

            updated_records.append(self.entities[key])

        return updated_records

    def get_all_entities(self) -> List[EntityMemoryRecord]:
        return list(self.entities.values())

    def get_context_summary(self) -> str:
        if not self.entities:
            return "No recurring entities observed yet."
        lines = []
        for rec in self.entities.values():
            lines.append(
                f"- {rec.attributes} ({rec.label}): visits={rec.visit_count}, "
                f"dwell_frames={rec.consecutive_frames}, first={rec.first_seen}, "
                f"last={rec.last_seen}, zones={', '.join(rec.zones_visited)}"
            )
        return "\n".join(lines)
