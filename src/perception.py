import os
import time
from typing import Any, List, Optional, Tuple, Union
from pydantic import BaseModel
from src.schemas import DetectedEntity, FrameVisionOutput, TelemetryPacket

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

PREFERRED_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]


class _BatchFrameVisionOutput(BaseModel):
    frames: List[FrameVisionOutput]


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
    def _prepare_image(image: Any, max_dim: int = 768) -> Any:
        """Converts image to RGB and caps max dimension for fast, low-token VLM inference."""
        if image is None:
            return None
        img = image.convert("RGB") if getattr(image, "mode", None) != "RGB" else image.copy()
        img.thumbnail((max_dim, max_dim))
        return img

    @staticmethod
    def _clean_json_text(raw_text: str) -> str:
        text = (raw_text or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        return text

    def _candidate_models(self) -> List[str]:
        return [self.active_model] + [m for m in PREFERRED_MODELS if m != self.active_model]

    def _call_with_failover(self, contents: Any) -> Optional[str]:
        """Calls Gemini with automatic per-model quota (429) and 404 failover."""
        if not (self.use_llm and self.client is not None and types is not None):
            return None

        last_err = None
        for candidate in self._candidate_models():
            try:
                response = self.client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                self.active_model = candidate
                self.last_error = None
                return self._clean_json_text(response.text or "")
            except Exception as exc:
                err_str = str(exc)
                last_err = f"Gemini VLM ({candidate}) failed: {err_str}"
                # On 429 rate limit or 404 model name, try next model's separate quota bucket
                if any(code in err_str for code in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND")):
                    time.sleep(0.5)
                    continue
                break

        self.last_error = last_err
        return None

    def analyze_batch(
        self,
        frame_pairs: List[Tuple[TelemetryPacket, Any]],
    ) -> List[FrameVisionOutput]:
        """Analyzes multiple video keyframes in ONE single VLM request to avoid RPM rate limits."""
        if not frame_pairs:
            return []

        if self.use_llm and self.client is not None and types is not None:
            contents: List[Any] = [
                "You are an autonomous drone security vision analyst. Analyze the following chronological "
                "sequence of drone patrol keyframes and their telemetry timestamps.\n"
                "Extract every visible person, vehicle, or security anomaly (loitering, pacing, fence climbing, "
                "or holding tools/weapons like a crowbar). Keep the EXACT same canonical_key (e.g. "
                "'person:dark_hoodie', 'truck:blue_ford_f150') for the same subject across frames.\n"
                f"Return ONLY valid JSON with a top-level 'frames' array containing exactly {len(frame_pairs)} objects "
                "in chronological order:\n"
                '{"frames": [{"scene_description": "concise 1-sentence summary", '
                '"entities": [{"label": "person|truck|car|van", "attributes": "description", '
                '"canonical_key": "type:id", "activity": "action", "confidence": 0.95}], '
                '"risk_cues": ["optional risk cues"]}]}'
            ]

            for idx, (telem, pil_img) in enumerate(frame_pairs, start=1):
                contents.append(
                    f"\n--- Keyframe {idx} | Time={telem.timestamp} | Zone={telem.zone} | Alt={telem.altitude_m}m ---"
                )
                prepared = self._prepare_image(pil_img, max_dim=768)
                if prepared is not None:
                    contents.append(prepared)

            raw_json = self._call_with_failover(contents)
            if raw_json:
                try:
                    batch_out = _BatchFrameVisionOutput.model_validate_json(raw_json)
                    results = list(batch_out.frames)
                    while len(results) < len(frame_pairs):
                        telem, img = frame_pairs[len(results)]
                        results.append(self._fallback_analyze(telem, image=img))
                    return results[: len(frame_pairs)]
                except Exception as exc:
                    self.last_error = f"Batch JSON parse failed: {exc}"

        return [
            self._fallback_analyze(telem, f"Video keyframe {i} captured at {telem.zone}", image=img)
            for i, (telem, img) in enumerate(frame_pairs, start=1)
        ]

    def analyze(
        self,
        telemetry: TelemetryPacket,
        frame_input: Optional[Union[str, bytes]] = None,
        image: Optional[Any] = None,
    ) -> FrameVisionOutput:
        """Extracts structured entities, scene summary, and risk cues from a single frame + telemetry."""
        self.last_error = None
        if self.use_llm and self.client is not None and types is not None:
            prompt = (
                f"You are an autonomous drone security vision analyst.\n"
                f"Telemetry Context: Time={telemetry.timestamp}, Zone={telemetry.zone}, "
                f"Altitude={telemetry.altitude_m}m, Status={telemetry.drone_status}.\n"
                f"Inspect the image/note and extract every visible person, vehicle, or security anomaly.\n"
                f"Return ONLY valid JSON matching:\n"
                f'{{"scene_description": "concise 1-sentence summary", '
                f'"entities": [{{"label": "person|truck|car|van", "attributes": "description", '
                f'"canonical_key": "type:id", "activity": "action", "confidence": 0.95}}], '
                f'"risk_cues": ["optional risk cues"]}}'
            )
            if frame_input and isinstance(frame_input, str) and not frame_input.startswith("Video keyframe"):
                prompt += f"\nOperator Note: {frame_input}"

            prepared_img = self._prepare_image(image, max_dim=1024)
            contents: Any = [prepared_img, prompt] if prepared_img is not None else prompt

            raw_json = self._call_with_failover(contents)
            if raw_json:
                try:
                    return FrameVisionOutput.model_validate_json(raw_json)
                except Exception as exc:
                    self.last_error = f"Single-frame JSON parse failed: {exc}"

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