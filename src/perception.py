import os
from typing import Any, List, Optional, Union
from src.schemas import DetectedEntity, FrameVisionOutput, TelemetryPacket

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


class MultimodalPerception:
    """Analyzes drone video frames or simulated frame descriptions alongside telemetry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        use_llm: bool = True,
        model_name: str = "gemini-2.5-flash",
    ):
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY")) if use_llm else None
        self.model_name = model_name
        self.client = None

        if use_llm and self.api_key and genai is not None:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception:
                self.client = None

        self.use_llm = self.client is not None

    def analyze(
        self,
        telemetry: TelemetryPacket,
        frame_input: Optional[Union[str, bytes]] = None,
        image: Optional[Any] = None,
    ) -> FrameVisionOutput:
        """Extracts structured entities, scene summary, and risk cues from a frame + telemetry."""
        if self.use_llm and self.client is not None and types is not None:
            try:
                prompt = (
                    f"You are an autonomous drone security vision analyst.\n"
                    f"Telemetry Context: Time={telemetry.timestamp}, Zone={telemetry.zone}, "
                    f"Altitude={telemetry.altitude_m}m, Status={telemetry.drone_status}.\n"
                    f"Analyze the frame and extract all people, vehicles, or anomalies into the exact JSON schema. "
                    f"Use consistent normalized canonical_key values (e.g. 'truck:blue_ford_f150', 'person:dark_hoodie') "
                    f"so recurring entities can be tracked across frames."
                )
                if frame_input and isinstance(frame_input, str):
                    prompt += f"\nOperator / Sensor Feed Note: {frame_input}"

                contents: Any = [image, prompt] if image is not None else prompt

                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=FrameVisionOutput,
                        temperature=0.1,
                    ),
                )
                if response.parsed is not None:
                    return response.parsed
            except Exception:
                pass

        return self._fallback_analyze(telemetry, frame_input, image=image)

    def _fallback_analyze(
        self,
        telemetry: TelemetryPacket,
        frame_input: Optional[Union[str, bytes]] = None,
        image: Optional[Any] = None,
    ) -> FrameVisionOutput:
        """Deterministic rule-based parser used when offline or when running ablation benchmarks."""
        if frame_input and isinstance(frame_input, str) and frame_input.strip():
            description = frame_input.strip()
        elif image is not None:
            description = f"Uploaded drone camera frame ({image.size[0]}x{image.size[1]}) at {telemetry.zone}, {telemetry.timestamp}."
        else:
            description = f"Telemetry checkpoint at {telemetry.zone} ({telemetry.timestamp})."

        low = description.lower()
        entities: List[DetectedEntity] = []
        risk_cues: List[str] = []

        if any(k in low for k in ("f150", "ford", "truck", "pickup")):
            is_blue_f150 = "f150" in low or "blue" in low
            entities.append(
                DetectedEntity(
                    label="truck",
                    attributes="blue Ford F150" if is_blue_f150 else "pickup truck",
                    canonical_key="truck:blue_ford_f150" if is_blue_f150 else "truck:pickup_truck",
                    activity="idling" if "idling" in low else "entering/parked",
                    confidence=0.95,
                )
            )

        if any(k in low for k in ("van", "courier", "delivery")):
            entities.append(
                DetectedEntity(
                    label="van",
                    attributes="white courier van",
                    canonical_key="van:white_courier",
                    activity="dropping parcel",
                    confidence=0.93,
                )
            )

        if any(k in low for k in ("car", "sedan", "suv")):
            entities.append(
                DetectedEntity(
                    label="car",
                    attributes="passenger vehicle",
                    canonical_key="car:passenger_vehicle",
                    activity="transiting",
                    confidence=0.90,
                )
            )

        if any(k in low for k in ("person", "intruder", "man", "woman", "individual", "hoodie")):
            has_hoodie = "hoodie" in low
            if any(k in low for k in ("loiter", "pacing", "linger", "latch")):
                activity = "loitering near access point"
            elif "climb" in low:
                activity = "climbing perimeter fence"
            else:
                activity = "standing near gate"

            entities.append(
                DetectedEntity(
                    label="person",
                    attributes="person in dark hoodie" if has_hoodie else "unidentified individual",
                    canonical_key="person:dark_hoodie" if has_hoodie else "person:unidentified_1",
                    activity=activity,
                    confidence=0.92,
                )
            )

        for cue_kw, cue_label in [
            ("loiter", "Loitering behavior observed"),
            ("pacing", "Suspicious pacing near lock"),
            ("latch", "Tampering/inspecting gate latch"),
            ("climb", "Perimeter fence breach attempt"),
            ("idling", "Unattended vehicle idling"),
            ("midnight", "After-hours presence"),
        ]:
            if cue_kw in low:
                risk_cues.append(cue_label)

        return FrameVisionOutput(
            scene_description=description,
            entities=entities,
            risk_cues=risk_cues,
        )


PerceptionEngine = MultimodalPerception
VisionAnalyzer = MultimodalPerception