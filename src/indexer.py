import json
import sqlite3
from typing import List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.schemas import AlertSeverity, IndexedFrameRecord


class FrameIndex:
    """Hybrid SQLite + TF-IDF cosine similarity index for patrol frames."""

    def __init__(self):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._create_table()
        self.records: List[IndexedFrameRecord] = []

    def _create_table(self):
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER PRIMARY KEY,
                timestamp TEXT,
                zone TEXT,
                altitude_m REAL,
                scene_description TEXT,
                entities_summary TEXT,
                object_tags TEXT,
                alert_severity TEXT
            )
            """
        )
        self.conn.commit()

    def reset(self):
        self.conn.execute("DELETE FROM frames")
        self.conn.commit()
        self.records.clear()

    def add_frame(self, record: IndexedFrameRecord):
        self.records.append(record)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO frames
            (frame_id, timestamp, zone, altitude_m, scene_description, entities_summary, object_tags, alert_severity)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.frame_id,
                record.timestamp,
                record.zone,
                record.altitude_m,
                record.scene_description,
                record.entities_summary,
                json.dumps(record.object_tags),
                record.alert_severity.value if record.alert_severity else None,
            ),
        )
        self.conn.commit()

    def query_structured(
        self,
        object_filter: str = "ALL",
        zone_filter: str = "ALL",
        time_start: str = "00:00",
        time_end: str = "23:59",
        alerts_only: bool = False,
    ) -> List[IndexedFrameRecord]:
        results = []
        for rec in self.records:
            if not (time_start <= rec.timestamp <= time_end):
                continue
            if object_filter != "ALL" and object_filter.lower() not in [t.lower() for t in rec.object_tags]:
                continue
            if zone_filter != "ALL" and rec.zone.lower() != zone_filter.lower():
                continue
            if alerts_only and rec.alert_severity is None:
                continue
            results.append(rec)
        return results

    def query_semantic(self, query_text: str, top_k: int = 5) -> List[IndexedFrameRecord]:
        """Finds matching frames via TF-IDF cosine similarity + exact substring boost."""
        if not self.records or not query_text.strip():
            return self.records[:top_k]

        corpus = [
            f"{r.timestamp} {r.zone} {r.scene_description} {r.entities_summary} {' '.join(r.object_tags)}"
            for r in self.records
        ]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus + [query_text])
        sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

        # Exact keyword boost for terms like "truck", "F150", "gate", "midnight"
        q_tokens = set(query_text.lower().split())
        boosted_scores = []
        for idx, score in enumerate(sims):
            doc_lower = corpus[idx].lower()
            overlap = sum(1 for tok in q_tokens if len(tok) > 2 and tok in doc_lower)
            boosted_scores.append((score + 0.15 * overlap, idx))

        boosted_scores.sort(key=lambda x: x[0], reverse=True)
        return [self.records[idx] for score, idx in boosted_scores[:top_k] if score > 0.05]

    def answer_question(
        self,
        question: str,
        memory_summary: str,
        alerts_summary: str,
        llm_client=None,
    ) -> str:
        """Answers follow-up user questions grounded strictly in indexed frames and memory."""
        relevant_frames = self.query_semantic(question, top_k=5)
        if not relevant_frames:
            relevant_frames = self.records[:6]

        evidence_block = "\n".join(
            [
                f"[Frame {r.frame_id:02d} | {r.timestamp} | {r.zone}] {r.scene_description} "
                f"(Entities: {r.entities_summary or 'None'})"
                for r in relevant_frames
            ]
        )

        if llm_client is not None:
            try:
                prompt = f"""
                You are the Drone Security Analyst Agent answering an operator's follow-up question.
                Answer concisely using ONLY the retrieved patrol evidence below. Cite exact [Frame XX | HH:MM] references.

                Cross-Frame Entity Memory:
                {memory_summary}

                Triggered Security Alerts:
                {alerts_summary}

                Retrieved Patrol Frames:
                {evidence_block}

                Operator Question: {question}
                """
                resp = llm_client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt,
                )
                return resp.text.strip()
            except Exception:
                pass

        # Deterministic grounded answer fallback
        if not relevant_frames:
            return "No frames have been indexed in the current patrol session yet."

        citations = "\n".join(
            [
                f"- **[Frame {r.frame_id:02d} | {r.timestamp} | {r.zone}]**: {r.scene_description}"
                for r in relevant_frames[:4]
            ]
        )
        return (
            f"Based on the indexed patrol telemetry and visual logs, here are the most relevant observations:\n\n"
            f"{citations}\n\n"
            f"**Tracked Entities Summary:**\n{memory_summary}"
        )
