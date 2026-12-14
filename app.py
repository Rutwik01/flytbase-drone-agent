import tempfile
import streamlit as st
from PIL import Image
from data.scenarios import SCENARIOS
from src.pipeline import DroneSecurityPipeline
from src.schemas import AlertSeverity, TelemetryPacket

try:
    import cv2
except ImportError:
    cv2 = None

st.set_page_config(
    page_title="FlytBase | Drone Security Analyst Agent",
    page_icon="🚁",
    layout="wide",
)

# Initialize or auto-upgrade stale session state after code deployments
if (
    "pipeline" not in st.session_state
    or not hasattr(st.session_state.pipeline.perception, "active_model")
):
    st.session_state.pipeline = DroneSecurityPipeline(use_llm=True)
    st.session_state.loaded_scenario = None

if "step_results" not in st.session_state:
    st.session_state.step_results = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "loaded_scenario" not in st.session_state:
    st.session_state.loaded_scenario = None


def run_full_scenario(scenario_name: str):
    st.session_state.pipeline.reset()
    st.session_state.step_results = []
    st.session_state.chat_history = []
    st.session_state.loaded_scenario = scenario_name

    for step in SCENARIOS[scenario_name]:
        res = st.session_state.pipeline.process_step(
            telemetry=step["telemetry"],
            raw_frame_text=step["frame_text"],
        )
        st.session_state.step_results.append(res)


if st.session_state.loaded_scenario is None:
    run_full_scenario("Full 24-Hour Property Patrol (Recommended Demo)")

pipeline: DroneSecurityPipeline = st.session_state.pipeline

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.title("🚁 Drone Control & Simulation")
    active_model = getattr(pipeline.perception, "active_model", "gemini-3.8-flash")
    mode_badge = (
        f"🟢 {active_model} Active"
        if pipeline.perception.use_llm
        else "🟡 Deterministic Edge Fallback"
    )
    st.caption(f"Inference Engine: **{mode_badge}**")

    with st.expander("🔑 Gemini API Key (Live VLM)", expanded=not pipeline.perception.use_llm):
        api_input = st.text_input("Paste Gemini API Key", type="password")
        if st.button("Activate Live VLM", use_container_width=True) and api_input:
            pipeline.set_api_key(api_input)
            run_full_scenario(st.session_state.loaded_scenario)
            st.rerun()

    st.subheader("1. Preset Patrol Scenarios")
    selected_scenario = st.selectbox("Choose Patrol Dataset", list(SCENARIOS.keys()))
    if st.button("▶ Run Selected Patrol", use_container_width=True, type="primary"):
        run_full_scenario(selected_scenario)
        st.rerun()

    st.divider()
    st.subheader("2. Inject Live Telemetry & Frame")
    with st.form("custom_event_form"):
        c_time = st.text_input("Timestamp (HH:MM)", value="01:15")
        c_zone = st.selectbox("Property Zone", ["Main Gate", "Garage", "East Perimeter", "Dock"])
        c_alt = st.slider("Drone Altitude (m)", min_value=2.0, max_value=30.0, value=14.0)
        c_desc = st.text_area(
            "Frame Observation / Visual Description",
            value="Unidentified person in dark hoodie loitering near Main Gate",
        )
        uploaded_img = st.file_uploader("Optional Frame Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        submitted = st.form_submit_button("⚡ Process Live Frame", use_container_width=True)

        if submitted:
            next_id = len(st.session_state.step_results) + 1
            pil_img = Image.open(uploaded_img) if uploaded_img else None
            telem = TelemetryPacket(
                frame_id=next_id,
                timestamp=c_time,
                zone=c_zone,
                latitude=18.5920,
                longitude=73.7398,
                altitude_m=c_alt,
                drone_status="HOVERING",
            )
            res = pipeline.process_step(telemetry=telem, raw_frame_text=c_desc, image=pil_img)
            st.session_state.step_results.append(res)
            st.rerun()

    if cv2 is not None:
        st.divider()
        st.subheader("3. Upload Drone Video (.mp4)")
        uploaded_vid = st.file_uploader("Sample Keyframes from MP4", type=["mp4", "mov", "avi"])
        vid_zone = st.selectbox("Video Patrol Zone", ["Main Gate", "Garage", "Perimeter", "Dock"])
        vid_start_time = st.text_input("Patrol Start Time (HH:MM)", value="00:01")
        if uploaded_vid and st.button("🎞️ Analyze Video Keyframes", use_container_width=True):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_vid.read())
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            sample_indices = [int(i * total_f / 5) for i in range(min(5, total_f))]

            pipeline.reset()
            st.session_state.step_results = []
            st.session_state.chat_history = []
            base_h, base_m = map(int, vid_start_time.split(":"))

            with st.spinner("Analyzing sampled video keyframes with Gemini VLM..."):
                for seq_idx, f_idx in enumerate(sample_indices, start=1):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame_bgr = cap.read()
                    if not ok:
                        continue
                    pil_frame = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    cur_m = (base_m + seq_idx - 1) % 60
                    cur_h = (base_h + (base_m + seq_idx - 1) // 60) % 24
                    ts = f"{cur_h:02d}:{cur_m:02d}"
                    telem = TelemetryPacket(
                        frame_id=seq_idx,
                        timestamp=ts,
                        zone=vid_zone,
                        latitude=18.5915,
                        longitude=73.7390,
                        altitude_m=15.0,
                        drone_status="PATROLLING",
                    )
                    res = pipeline.process_step(
                        telemetry=telem,
                        raw_frame_text=f"Video keyframe {seq_idx} captured at {vid_zone}",
                        image=pil_frame,
                    )
                    st.session_state.step_results.append(res)
            cap.release()
            st.rerun()

# --- MAIN DASHBOARD HEADER ---
st.title("🛡️ Autonomous Drone Security Analyst Agent")
st.markdown(
    "Real-time multimodal fusion of **drone telemetry** and **aerial video frames** with cross-frame episodic memory, hybrid risk alerting, and forensic frame indexing."
)

# Top KPI Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Indexed Video Frames", len(pipeline.index.records))
col2.metric("Unique Entities Tracked", len(pipeline.memory.entities))
col3.metric("Total Alerts Raised", len(pipeline.alerter.alerts))
critical_count = sum(1 for a in pipeline.alerter.alerts if a.severity == AlertSeverity.CRITICAL)
col4.metric("Critical Threats", critical_count)

# One-Sentence AI Summary
st.info(f"**Executive Patrol Summary:** {pipeline.generate_one_sentence_summary()}")

# Surface any live VLM API error immediately if fallback triggered
if getattr(pipeline.perception, "last_error", None):
    st.error(f"⚠️ {pipeline.perception.last_error}")

# --- TABS FOR CLEAN NAVIGATION ---
tab_alerts, tab_index, tab_memory, tab_chat = st.tabs(
    [
        f"🚨 Security Alerts & Logs ({len(pipeline.alerter.alerts)})",
        f"🔍 Frame-by-Frame Index ({len(pipeline.index.records)})",
        f"🧠 Cross-Frame Entity Memory ({len(pipeline.memory.entities)})",
        "💬 Ask the Security Analyst (Q&A)",
    ]
)

with tab_alerts:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Active Security & Safety Alerts")
        if not pipeline.alerter.alerts:
            st.success("No security anomalies or rule violations triggered during this patrol.")
        for alert in reversed(pipeline.alerter.alerts):
            if alert.severity == AlertSeverity.CRITICAL:
                st.error(
                    f"**[{alert.severity.value}] {alert.title}** (`{alert.rule_triggered}`)\n\n"
                    f"**Why:** {alert.reasoning}\n\n"
                    f"**Recommended Action:** {alert.recommended_action}"
                )
            else:
                st.warning(
                    f"**[{alert.severity.value}] {alert.title}** (`{alert.rule_triggered}`)\n\n"
                    f"**Why:** {alert.reasoning}\n\n"
                    f"**Recommended Action:** {alert.recommended_action}"
                )

    with right:
        st.subheader("Chronological Telemetry & Activity Log")
        for line in reversed(pipeline.logs):
            st.code(line, language="text")

with tab_index:
    st.subheader("Queryable Frame-by-Frame Index")
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.5])
    all_tags = sorted({tag for r in pipeline.index.records for tag in r.object_tags})
    obj_choice = f1.selectbox("Filter by Object", ["ALL"] + all_tags)
    zone_choice = f2.selectbox("Filter by Zone", ["ALL", "Main Gate", "Garage", "Perimeter", "East Perimeter", "Dock"])
    alerts_only = f3.checkbox("Alerts Only", value=False)
    semantic_query = f4.text_input("Semantic / Keyword Search", placeholder="e.g., truck near garage or loitering")

    if semantic_query.strip():
        filtered_records = pipeline.index.query_semantic(semantic_query.strip(), top_k=10)
    else:
        filtered_records = pipeline.index.query_structured(
            object_filter=obj_choice,
            zone_filter=zone_choice,
            alerts_only=alerts_only,
        )

    if not filtered_records:
        st.warning("No frames matched your filter criteria.")
    else:
        rows = [
            {
                "Frame": f"#{r.frame_id:02d}",
                "Time": r.timestamp,
                "Zone": r.zone,
                "Alt (m)": r.altitude_m,
                "Objects": ", ".join(r.object_tags) if r.object_tags else "none",
                "Alert": r.alert_severity.value if r.alert_severity else "OK",
                "Scene Description": r.scene_description,
            }
            for r in filtered_records
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

with tab_memory:
    st.subheader("Persistent Cross-Frame Entity Ledger")
    st.caption("Tracks visit frequency, continuous dwell duration, and zone movement across the entire patrol.")
    mem_records = pipeline.memory.get_all_entities()
    if not mem_records:
        st.info("No entities logged yet.")
    else:
        mem_rows = [
            {
                "Entity Key": m.canonical_key,
                "Description": m.attributes,
                "Total Visits": m.visit_count,
                "Consecutive Dwell Frames": m.consecutive_frames,
                "First Seen": m.first_seen,
                "Last Seen": m.last_seen,
                "Zones Visited": ", ".join(m.zones_visited),
            }
            for m in mem_records
        ]
        st.dataframe(mem_rows, use_container_width=True, hide_index=True)

with tab_chat:
    st.subheader("Conversational Patrol Investigation")
    st.caption("Ask follow-up questions grounded in indexed frames, telemetry logs, and cross-frame memory.")

    sample_cols = st.columns(3)
    quick_q = None
    if sample_cols[0].button("What objects were in the video?"):
        quick_q = "What objects were in the video?"
    if sample_cols[1].button("How many times did the blue Ford F150 enter?"):
        quick_q = "How many times did the blue Ford F150 enter and where?"
    if sample_cols[2].button("Why was the midnight alert triggered?"):
        quick_q = "Why was the midnight alert triggered?"

    user_q = st.chat_input("Ask a question about the patrol...") or quick_q
    if user_q:
        st.session_state.chat_history.append(("user", user_q))
        alerts_text = "\n".join([f"- {a.title}: {a.reasoning}" for a in pipeline.alerter.alerts]) or "None"
        reply = pipeline.index.answer_question(
            question=user_q,
            memory_summary=pipeline.memory.get_context_summary(),
            alerts_summary=alerts_text,
            llm_client=pipeline.perception.client if pipeline.perception.use_llm else None,
        )
        st.session_state.chat_history.append(("assistant", reply))

    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(msg)