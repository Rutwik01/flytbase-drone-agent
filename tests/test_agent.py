import pytest
from src.schemas import (
    AlertSeverity,
    DetectedEntity,
    FrameVisionOutput,
    IndexedFrameRecord,
    TelemetryPacket,
)
from src.memory import EpisodicMemoryStore
from src.alerter import HybridAlertEngine
from src.indexer import FrameIndex


def test_truck_logged_and_repeat_entry_detected():
    """Verifies repeat entry tracking across non-consecutive frames (e.g., Blue Ford F150 twice)."""
    memory = EpisodicMemoryStore()
    alerter = HybridAlertEngine()

    truck = DetectedEntity(
        label="truck",
        attributes="blue Ford F150",
        canonical_key="truck:blue_ford_f150",
        activity="entering driveway",
        confidence=0.95,
    )

    # First sighting at 12:00
    t1 = TelemetryPacket(frame_id=1, timestamp="12:00", zone="Garage", latitude=18.59, longitude=73.73, altitude_m=15.0)
    v1 = FrameVisionOutput(scene_description="Blue Ford F150 spotted at garage.", entities=[truck])
    alerts_1 = alerter.evaluate(t1, v1, memory.update(t1, v1))
    assert len(alerts_1) == 0

    # Empty gap frame at 13:30
    t2 = TelemetryPacket(frame_id=2, timestamp="13:30", zone="Garage", latitude=18.59, longitude=73.73, altitude_m=15.0)
    v2 = FrameVisionOutput(scene_description="Empty driveway.", entities=[])
    memory.update(t2, v2)

    # Second sighting at 15:45
    t3 = TelemetryPacket(frame_id=3, timestamp="15:45", zone="Main Gate", latitude=18.59, longitude=73.73, altitude_m=15.0)
    v3 = FrameVisionOutput(scene_description="Blue Ford F150 returned at main gate.", entities=[truck])
    records_3 = memory.update(t3, v3)
    alerts_3 = alerter.evaluate(t3, v3, records_3)

    assert records_3[0].visit_count == 2
    assert any("Repeat Vehicle Entry" in a.title for a in alerts_3)
    assert alerts_3[0].severity == AlertSeverity.WARNING


def test_midnight_loitering_alert_raised():
    """Verifies critical after-hours intrusion + loitering alert at 00:01–00:03."""
    memory = EpisodicMemoryStore()
    alerter = HybridAlertEngine()

    person = DetectedEntity(
        label="person",
        attributes="individual in dark hoodie",
        canonical_key="person:dark_hoodie",
        activity="standing near gate",
        confidence=0.92,
    )

    triggered = []
    for idx, ts in enumerate(["00:01", "00:02", "00:03"], start=1):
        t = TelemetryPacket(frame_id=idx, timestamp=ts, zone="Main Gate", latitude=18.59, longitude=73.73, altitude_m=12.0)
        v = FrameVisionOutput(scene_description="Person near main gate.", entities=[person])
        triggered.extend(alerter.evaluate(t, v, memory.update(t, v)))

    assert any(a.severity == AlertSeverity.CRITICAL for a in triggered)
    assert any("Loitering" in a.title for a in triggered)


def test_frame_index_query_by_object_and_time():
    """Verifies structured and semantic querying of indexed frames."""
    index = FrameIndex()
    index.add_frame(
        IndexedFrameRecord(
            frame_id=1,
            timestamp="08:15",
            zone="Main Gate",
            altitude_m=15.0,
            scene_description="Delivery van arriving.",
            entities_summary="van (white delivery van)",
            object_tags=["van"],
            alert_severity=None,
        )
    )
    index.add_frame(
        IndexedFrameRecord(
            frame_id=2,
            timestamp="12:00",
            zone="Garage",
            altitude_m=14.0,
            scene_description="Blue Ford F150 spotted at garage.",
            entities_summary="truck (blue Ford F150)",
            object_tags=["truck"],
            alert_severity=AlertSeverity.WARNING,
        )
    )

    truck_hits = index.query_structured(object_filter="truck")
    assert len(truck_hits) == 1
    assert truck_hits[0].frame_id == 2

    morning_hits = index.query_structured(time_start="08:00", time_end="09:00")
    assert len(morning_hits) == 1
    assert morning_hits[0].frame_id == 1

    semantic_hits = index.query_semantic("blue F150 garage")
    assert len(semantic_hits) >= 1
    assert semantic_hits[0].frame_id == 2


def test_qa_grounded_response():
    """Verifies follow-up Q&A returns citations grounded in indexed frames."""
    index = FrameIndex()
    index.add_frame(
        IndexedFrameRecord(
            frame_id=4,
            timestamp="00:01",
            zone="Main Gate",
            altitude_m=12.0,
            scene_description="Person loitering near main gate.",
            entities_summary="person (dark hoodie)",
            object_tags=["person"],
            alert_severity=AlertSeverity.CRITICAL,
        )
    )

    answer = index.answer_question(
        question="What happened at the main gate?",
        memory_summary="- person (dark hoodie): 1 visit",
        alerts_summary="[CRITICAL] Person Loitering at Main Gate",
        llm_client=None,
    )
    assert "Frame 04" in answer
    assert "00:01" in answer