import os
from typing import Any, List, Optional, Tuple, Union
from src.schemas import (
    AlertSeverity,
    FrameVisionOutput,
    IndexedFrameRecord,
    SecurityAlert,
    TelemetryPacket,
)
from src.perception import MultimodalPerception
from src.memory import EpisodicMemoryStore
from src.alerter import HybridAlertEngine
from src.indexer import FrameIndex


class DroneSecurityPipeline:
    """End-to-end stateful pipeline fusing drone telemetry and visual frames."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        use_llm: bool = True,
        enable_memory: bool = True,
    ):
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY")) if use_llm else None
        self.perception = MultimodalPerception(api_key=resolved_key, use_llm=use_llm)
        self.memory = EpisodicMemoryStore()
        self.alerter = HybridAlertEngine()
        self.index = FrameIndex()
        self.alerts: List[SecurityAlert] = self.alerter.alerts
        self.logs: List[str] = []
        self.enable_memory = enable_memory

    def set_api_key(self, api_key: str):
        """Updates the Gemini API client dynamically from the UI."""
        cleaned = api_key.strip()
        if cleaned:
            self.perception = MultimodalPerception(api_key=cleaned, use_llm=True)

    def reset(self):
        self.memory.reset()
        self.alerter.reset()
        self.index.reset()
        self.alerts.clear()
        self.logs.clear()

    def process_step(
        self,
        telemetry: TelemetryPacket,
        frame_input: Optional[Union[str, bytes]] = None,
        raw_frame_text: Optional[str] = None,
        image: Optional[Any] = None,
        image_path: Optional[str] = None,
    ) -> Tuple[FrameVisionOutput, List[SecurityAlert]]:
        """Processes a single synchronized (telemetry, frame) pair through all 4 stages."""
        text_or_bytes = raw_frame_text if raw_frame_text is not None else frame_input

        # 1. Multimodal perception
        vision_out = self.perception.analyze(telemetry, text_or_bytes, image=image)

        # 2. Episodic cross-frame memory
        if not self.enable_memory:
            self.memory.reset()
        memory_records = self.memory.update(telemetry, vision_out.entities)

        # 3. Two-tier hybrid alerting (alerter.evaluate already appends to self.alerter.alerts)
        new_alerts = self.alerter.evaluate(telemetry, vision_out, memory_records)

        # 4. Activity log entry
        self.logs.append(
            f"[{telemetry.timestamp}] ({telemetry.zone} | Alt {telemetry.altitude_m:.0f}m) "
            f"{vision_out.scene_description}"
        )

        # Determine highest alert severity on this frame
        top_severity: Optional[AlertSeverity] = None
        if any(a.severity == AlertSeverity.CRITICAL for a in new_alerts):
            top_severity = AlertSeverity.CRITICAL
        elif any(a.severity == AlertSeverity.WARNING for a in new_alerts):
            top_severity = AlertSeverity.WARNING
        elif new_alerts:
            top_severity = AlertSeverity.INFO

        # 5. Frame-by-frame indexing
        entities_summary = ", ".join(
            f"{e.label} ({e.attributes})" for e in vision_out.entities
        )
        record = IndexedFrameRecord(
            frame_id=telemetry.frame_id,
            timestamp=telemetry.timestamp,
            zone=telemetry.zone,
            altitude_m=telemetry.altitude_m,
            scene_description=vision_out.scene_description,
            entities_summary=entities_summary,
            object_tags=list({e.label.lower() for e in vision_out.entities}),
            alert_severity=top_severity,
            image_path=image_path,
        )
        self.index.add_frame(record)

        return vision_out, new_alerts

    process_frame = process_step

    def run_scenario(self, steps: list) -> List[SecurityAlert]:
        """Runs a full patrol sequence."""
        self.reset()
        for item in steps:
            if isinstance(item, dict):
                self.process_step(
                    telemetry=item["telemetry"],
                    raw_frame_text=item.get("frame_text"),
                    image_path=item.get("image_path"),
                )
            else:
                self.process_step(telemetry=item[0], raw_frame_text=item[1])
        return self.alerter.alerts

    def generate_one_sentence_summary(self) -> str:
        """Generates a crisp one-sentence AI summary of the patrol."""
        if not self.index.records:
            return "No patrol frames have been processed in the current session."

        total_frames = len(self.index.records)
        unique_entities = len(self.memory.entities)
        all_alerts = self.alerter.alerts
        critical_count = sum(1 for a in all_alerts if a.severity == AlertSeverity.CRITICAL)
        warning_count = sum(1 for a in all_alerts if a.severity == AlertSeverity.WARNING)

        if all_alerts:
            highlights = "; ".join(dict.fromkeys(a.title for a in all_alerts))
            return (
                f"Across {total_frames} indexed patrol frames tracking {unique_entities} unique entities, "
                f"the agent detected {critical_count} critical and {warning_count} warning security events ({highlights})."
            )
        return (
            f"Across {total_frames} indexed patrol frames tracking {unique_entities} unique entities, "
            f"all property zones remained secure with zero anomalies detected."
        )

    generate_summary = generate_one_sentence_summary