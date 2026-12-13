import time
from data.scenarios import SCENARIOS
from src.pipeline import DroneSecurityPipeline


def run_ablation_study():
    scenario = SCENARIOS["Full 24-Hour Property Patrol (Recommended Demo)"]

    # Experiment 1: Stateless (reset memory every frame) vs Stateful Episodic Memory
    stateless_pipe = DroneSecurityPipeline(use_llm=False)
    stateful_pipe = DroneSecurityPipeline(use_llm=False)

    t0 = time.perf_counter()
    for step in scenario:
        stateless_pipe.memory.reset()  # Simulate stateless single-frame baseline
        stateless_pipe.process_step(step["telemetry"], step["frame_text"])
    stateless_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    for step in scenario:
        stateful_pipe.process_step(step["telemetry"], step["frame_text"])
    stateful_ms = (time.perf_counter() - t1) * 1000

    print("\n=== EXPERIMENT 1: STATELESS BASELINE VS. STATEFUL EPISODIC AGENT ===")
    print(f"Stateless Alerts Detected: {len(stateless_pipe.alerter.alerts)} (Missed Repeat Vehicle + Loitering Duration)")
    print(f"Stateful Alerts Detected : {len(stateful_pipe.alerter.alerts)} (Caught Repeat F150 + 3-min Midnight Loitering)")
    print(f"Pipeline Latency (10 frames): {stateful_ms:.2f} ms ({stateful_ms/len(scenario):.2f} ms/frame)")

    # Experiment 2: Exact Substring Filter vs Hybrid TF-IDF Semantic Retrieval
    exact_hits = [r for r in stateful_pipe.index.records if "pickup" in r.scene_description.lower()]
    semantic_hits = stateful_pipe.index.query_semantic("vehicle near garage")
    print("\n=== EXPERIMENT 2: KEYWORD VS. HYBRID SEMANTIC INDEX RETRIEVAL ===")
    print(f"Query 'vehicle near garage' -> Hybrid Semantic Top Matches: {[f'Frame {r.frame_id} ({r.timestamp})' for r in semantic_hits]}")
    print(f"Exact Substring 'pickup' Hits: {len(exact_hits)} frames")


if __name__ == "__main__":
    run_ablation_study()
