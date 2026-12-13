import uuid
from typing import List
from src.schemas import (
    AlertSeverity,
    EntityMemoryRecord,
    FrameVisionOutput,
    SecurityAlert,
    TelemetryPacket,
)


class HybridAlertEngine:
    """Evaluates telemetry, vision detections, and episodic memory to raise alerts."""

    def __init__(self, loitering_threshold_frames: int = 3):
        self.loitering_threshold_frames = loitering_threshold_frames
        self.alerts: List[SecurityAlert] = []
        self._fired_keys = set()  # Prevent duplicate spam for identical ongoing alert

    def reset(self):
        self.alerts.clear()
        self._fired_keys.clear()

    @staticmethod
    def _is_after_hours(timestamp: str) -> bool:
        """Returns True if timestamp is between 23:00 and 05:00."""
        try:
            hour = int(timestamp.split(":")[0])
            return hour >= 23 or hour < 5
        except Exception:
            return False

    def evaluate(
        self,
        telemetry: TelemetryPacket,
        vision: FrameVisionOutput,
        active_memories: List[EntityMemoryRecord],
    ) -> List[SecurityAlert]:
        new_alerts: List[SecurityAlert] = []
        after_hours = self._is_after_hours(telemetry.timestamp)

        # 1. Telemetry Safety Guardrail: Low Altitude Outside Dock
        if telemetry.altitude_m < 5.0 and telemetry.zone.lower() != "dock":
            dedup_key = f"LOW_ALT:{telemetry.zone}"
            if dedup_key not in self._fired_keys:
                self._fired_keys.add(dedup_key)
                new_alerts.append(
                    self._create_alert(
                        telemetry=telemetry,
                        severity=AlertSeverity.WARNING,
                        title=f"Low Drone Altitude ({telemetry.altitude_m}m) at {telemetry.zone}",
                        reasoning=f"Drone descended below 5m safety floor outside the dock while in {telemetry.drone_status} mode.",
                        recommended_action="Command drone climb to 15m safe patrol corridor and verify obstacle sensors.",
                        rule_triggered="RULE_TELEMETRY_LOW_ALTITUDE",
                    )
                )

        # 2. Perimeter Breach / Explicit Risk Cue Check
        for cue in vision.risk_cues:
            if "breach" in cue.lower() or "tampering" in cue.lower():
                dedup_key = f"BREACH:{telemetry.zone}:{telemetry.timestamp}"
                if dedup_key not in self._fired_keys:
                    self._fired_keys.add(dedup_key)
                    new_alerts.append(
                        self._create_alert(
                            telemetry=telemetry,
                            severity=AlertSeverity.CRITICAL,
                            title=f"Perimeter Breach Detected at {telemetry.zone}",
                            reasoning=f"Visual anomaly detected at {telemetry.timestamp}: {cue}.",
                            recommended_action="Trigger perimeter strobe/siren, lock gate access, and dispatch response team immediately.",
                            rule_triggered="RULE_PERIMETER_BREACH",
                        )
                    )

        # 3. Entity & Cross-Frame Memory Rules
        for mem in active_memories:
            # Skip authorized security guard for intrusion rules
            if "security_guard" in mem.canonical_key:
                continue

            # Rule A: After-hours person detection + loitering escalation
            if mem.label == "person" and after_hours:
                if mem.consecutive_frames >= self.loitering_threshold_frames:
                    dedup_key = f"AFTER_HOURS_LOITER:{mem.canonical_key}:{telemetry.zone}"
                    if dedup_key not in self._fired_keys:
                        self._fired_keys.add(dedup_key)
                        new_alerts.append(
                            self._create_alert(
                                telemetry=telemetry,
                                severity=AlertSeverity.CRITICAL,
                                title=f"Person Loitering at {telemetry.zone} ({telemetry.timestamp})",
                                reasoning=(
                                    f"{mem.attributes.capitalize()} remained stationary at {telemetry.zone} for "
                                    f"{mem.consecutive_frames} consecutive frames during restricted night hours ({mem.first_seen}–{telemetry.timestamp})."
                                ),
                                recommended_action="Activate spotlight on drone, initiate two-way audio warning, and alert on-duty security.",
                                rule_triggered="RULE_AFTER_HOURS_LOITERING",
                            )
                        )
                elif mem.consecutive_frames == 1:
                    dedup_key = f"AFTER_HOURS_PRESENCE:{mem.canonical_key}:{telemetry.zone}"
                    if dedup_key not in self._fired_keys:
                        self._fired_keys.add(dedup_key)
                        new_alerts.append(
                            self._create_alert(
                                telemetry=telemetry,
                                severity=AlertSeverity.WARNING,
                                title=f"After-Hours Human Presence at {telemetry.zone}",
                                reasoning=f"{mem.attributes.capitalize()} spotted near {telemetry.zone} at {telemetry.timestamp} (restricted hours).",
                                recommended_action="Hold drone in hover over target and track movement for loitering confirmation.",
                                rule_triggered="RULE_AFTER_HOURS_INTRUSION",
                            )
                        )

            # Rule B: Repeat Vehicle Entry (Contextual Cross-Frame Memory)
            if mem.label in {"truck", "car", "van"} and mem.visit_count >= 2:
                dedup_key = f"REPEAT_VEHICLE:{mem.canonical_key}:{mem.visit_count}"
                if dedup_key not in self._fired_keys:
                    self._fired_keys.add(dedup_key)
                    new_alerts.append(
                        self._create_alert(
                            telemetry=telemetry,
                            severity=AlertSeverity.WARNING,
                            title=f"Repeat Vehicle Entry: {mem.attributes} (Visit #{mem.visit_count})",
                            reasoning=(
                                f"Cross-frame memory shows {mem.attributes} previously visited at {mem.first_seen} "
                                f"and returned at {telemetry.timestamp} across zones: {', '.join(mem.zones_visited)}."
                            ),
                            recommended_action="Cross-check license plate against approved visitor/delivery manifest and log vehicle.",
                            rule_triggered="MEMORY_REPEAT_VEHICLE_ENTRY",
                        )
                    )

        self.alerts.extend(new_alerts)
        return new_alerts

    @staticmethod
    def _create_alert(
        telemetry: TelemetryPacket,
        severity: AlertSeverity,
        title: str,
        reasoning: str,
        recommended_action: str,
        rule_triggered: str,
    ) -> SecurityAlert:
        return SecurityAlert(
            alert_id=f"ALT-{uuid.uuid4().hex[:6].upper()}",
            frame_id=telemetry.frame_id,
            timestamp=telemetry.timestamp,
            zone=telemetry.zone,
            severity=severity,
            title=title,
            reasoning=reasoning,
            recommended_action=recommended_action,
            rule_triggered=rule_triggered,
        )
