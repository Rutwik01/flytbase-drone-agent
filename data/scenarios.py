from src.schemas import TelemetryPacket

SCENARIOS = {
    "Full 24-Hour Property Patrol (Recommended Demo)": [
        {
            "telemetry": TelemetryPacket(frame_id=1, timestamp="08:30", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=15.0),
            "frame_text": "Frame 1: White courier van stopped briefly at main gate to drop off a parcel.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=2, timestamp="10:15", zone="Perimeter", latitude=18.5915, longitude=73.7392, altitude_m=18.0),
            "frame_text": "Frame 2: Clear east perimeter fence and empty access road.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=3, timestamp="12:00", zone="Garage", latitude=18.5910, longitude=73.7385, altitude_m=14.0),
            "frame_text": "Frame 3: Blue Ford F150 truck spotted parked near the garage.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=4, timestamp="13:45", zone="Garage", latitude=18.5910, longitude=73.7385, altitude_m=15.0),
            "frame_text": "Frame 4: Garage driveway is empty; no vehicles or people present.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=5, timestamp="15:30", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=14.0),
            "frame_text": "Frame 5: Blue Ford F150 truck returned and idling outside the main gate.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=6, timestamp="18:10", zone="Dock", latitude=18.5908, longitude=73.7380, altitude_m=10.0),
            "frame_text": "Frame 6: Routine dusk perimeter sweep; property clear.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=7, timestamp="00:01", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=12.0),
            "frame_text": "Frame 7: Person in dark hoodie standing near the main gate at midnight.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=8, timestamp="00:02", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=12.0),
            "frame_text": "Frame 8: Same person in dark hoodie pacing near the main gate lock.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=9, timestamp="00:03", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=12.0),
            "frame_text": "Frame 9: Same person in dark hoodie still loitering at main gate after three minutes.",
        },
        
        {
            "telemetry": TelemetryPacket(frame_id=10, timestamp="00:08", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=12.0),
            "frame_text": "Frame 10: Main gate area clear after security lights triggered.",
        },
    ],
    "Repeat Vehicle Reconnaissance (Blue Ford F150)": [
        {
            "telemetry": TelemetryPacket(frame_id=1, timestamp="12:00", zone="Garage", latitude=18.5910, longitude=73.7385, altitude_m=14.0),
            "frame_text": "Frame 1: Blue Ford F150 truck spotted at garage.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=2, timestamp="13:30", zone="Garage", latitude=18.5910, longitude=73.7385, altitude_m=15.0),
            "frame_text": "Frame 2: Empty driveway.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=3, timestamp="15:45", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=14.0),
            "frame_text": "Frame 3: Blue Ford F150 truck entered main gate a second time.",
        },
    ],
    "Midnight Perimeter Loitering Emergency": [
        {
            "telemetry": TelemetryPacket(frame_id=1, timestamp="00:01", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=12.0),
            "frame_text": "Frame 1: Person loitering near main gate at 00:01.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=2, timestamp="00:02", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=12.0),
            "frame_text": "Frame 2: Person still lingering near main gate.",
        },
        {
            "telemetry": TelemetryPacket(frame_id=3, timestamp="00:03", zone="Main Gate", latitude=18.5912, longitude=73.7389, altitude_m=12.0),
            "frame_text": "Frame 3: Person attempting to inspect main gate latch.",
        },
    ],
}