import os
from typing import Any, List, Optional, Union
from src.schemas import DetectedEntity, FrameVisionOutput, TelemetryPacket

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

PREFERRED_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]


def _resolve_api_key(explicit_key: Optional[str]) -> Optional[str]:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.getenv("GEMINI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    try:
        import streamlit as st

        sec_key = st.secrets.get("GEMINI_API_KEY")
        if sec_key and str(sec_key).strip():
            return str(sec_key).strip()
    except Exception:
        pass
    return None


class MultimodalPerception:
    """Analyzes drone video frames or simulated frame descriptions alongside telemetry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        use_llm: bool = True,
        model_name: str = "gemini-3.8-flash",
    ):
        self.api_key = _resolve_api_key(api_key) if use_llm else None
        self.model_name = model_name
        self.active_model = model_name
        self.client = None
        self.last_error: Optional[str] = None

        if use_llm and self.api_key and genai is not None:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                self.last_error = f"Gemini client init failed: {exc}"
                self.client = None

        self.use_llm = self.client is not None

    @staticmethod
    def _prepare_image(image: Any) -> Any:
        """Converts image to RGB and caps max dimension at 1024px for fast VLM inference."""
        if image is None:
            return None
        img = image.convert("RGB") if getattr(image, "mode", None) != "RGB" else image.copy()
        img.thumbnail((1024, 1024))
        return img

    def _candidate_models(self) -> List[str]:
        candidates = [self.active_model] + [m for m in PREFERRED_MODELS if m != self.active_model]
        return candidates

    def _discover_flash_model(self) -> Optional[str]:
        """Queries Google AI Studio for an active Flash model if preferred names return 404."""
        if self.client is None:
            return None
        try:
            for m in self.client.models.list():
                name = getattr(m, "name", "") or ""
                short_name = name.replace("models/", "")
                methods = getattr(m, "supported_generation_methods", []) or []
                if "flash" in short_name.lower() and "live" not in short_name.lower():
                    if not methods or "generateContent" in methods:
                        return short_name
        except Exception:
            pass
        return None

    def analyze(
        self,
        telemetry: TelemetryPacket,
        frame_input: Optional[Union[str, bytes]] = None,
        image: Optional[Any] = None,
    ) -> FrameVisionOutput:
        """Extracts structured entities, scene summary, and risk cues from a frame + telemetry."""
        self.last_error = None
        if self.use_llm and self.client is not None and types is not None:
            prompt = (
                f"You are an autonomous drone security vision analyst.\n"
                f"Telemetry Context: Time={telemetry.timestamp}, Zone={telemetry.zone}, "
                f"Altitude={telemetry.altitude_m}m, Status={telemetry.drone_status}.\n"
                f"Inspect the image carefully and extract every visible person, vehicle, or security anomaly "
                f"(loitering, pacing, fence climbing, or holding tools/weapons like a crowbar).\n"
                f"Return ONLY valid JSON matching this exact schema:\n"
                f'{{"scene_description": "concise 1-sentence visual summary", '
                f'"entities": [{{"label": "person|truck|car|van", "attributes": "e.g. person in dark hoodie or blue Ford F150", '
                f'"canonical_key": "e.g. person:dark_hoodie or truck:blue_ford_f150", '
                f'"activity": "e.g. walking, loitering, parked", "confidence": 0.95}}], '
                f'"risk_cues": ["optional risk cue strings"]}}\n'
                f"Keep the exact same canonical_key for the same subject across consecutive frames."
            )
            if frame_input and isinstance(frame_input, str) and not frame_input.startswith("Video keyframe"):
                prompt += f"\nOperator Note: {frame_input}"

            prepared_img = self._prepare_image(image)
            contents: Any = [prepared_img, prompt] if prepared_img is not None else prompt

            models_to_try = self._candidate_models()
            saw_404 = False

            for candidate in models_to_try:
                try:
                    response = self.client.models.generate_content(
                        model=candidate,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.1,
                        ),
                    )
                    raw_text = (response.text or "").strip()
                    if raw_text.startswith("```"):
                        raw_text = raw_text.strip("`")
                        if raw_text.startswith("json"):
                            raw_text = raw_text[4:].strip()
                    parsed = FrameVisionOutput.model_validate_json(raw_text)
                    self.active_model = candidate
                    return parsed
                except Exception as exc:
                    err_str = str(exc)
                    self.last_error = f"Gemini VLM ({candidate}) failed: {err_str}"
                    if "404" in err_str or "NOT_FOUND" in err_str:
                        saw_404 = True
                        continue
                    break

            if saw_404:
                discovered = self._discover_flash_model()
                if discovered and discovered not in models_to_try:
                    try:
                        response = self.client.models.generate_content(
                            model=discovered,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.1,
                            ),
                        )
                        raw_text = (response.text or "").strip()
                        if raw_text.startswith("```"):
                            raw_text = raw_text.strip("`")
                            if raw_text.startswith("json"):
                                raw_text = raw_text[4:].strip()
                        parsed = FrameVisionOutput.model_validate_json(raw_text)
                        self.active_model = discovered
                        self.last_error = None
                        return parsed
                    except Exception as exc:
                        self.last_error = f"Gemini VLM ({discovered}) failed: {exc}"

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
            ("crowbar", "Breach tool/weapon detected"),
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