"""
ML-Based NegEx Algorithm
========================
"""
from __future__ import annotations
import re
from typing import Optional
from starter.schemas import NegationStatus, ClinicalEntity

class MLNegationDetector:
    """
    ML based approach replacing rule-based NegEx.
    """
    def __init__(self, model_name: str = "bvanaken/clinical-assertion-negation-bert"):
        self.model_name = model_name
        self._pipeline = None

    def load(self):
        try:
            from transformers import pipeline
            self._pipeline = pipeline("text-classification", model=self.model_name)
            print(f"[MLNegationDetector] Loaded {self.model_name}")
        except Exception as e:
            print(f"[MLNegationDetector] Could not load model: {e}")
        return self

    def _get_window(self, text: str, start: int, end: int) -> str:
        # Get a context window around the entity for classification
        tokens_before = text[:start].split()
        tokens_after = text[end:].split()
        pre_text = " ".join(tokens_before[-10:])
        post_text = " ".join(tokens_after[:10])
        entity_text = text[start:end]
        return f"{pre_text} [entity] {entity_text} [/entity] {post_text}".strip()

    def process_entities(
        self,
        text: str,
        entities: list[ClinicalEntity],
    ) -> list[ClinicalEntity]:
        if not self._pipeline:
            # Fallback if uninitialized
            return entities

        for entity in entities:
             window = self._get_window(text, entity.start_char, entity.end_char)
             result = self._pipeline(window)
             # expected format: [{"label": "ABSENT", "score": ... }]
             if result and len(result) > 0:
                 label = result[0].get("label", "PRESENT").upper()
                 if label == "ABSENT":
                     entity.negation = NegationStatus.NEGATED
                     entity.negation_trigger = "ML Model"
                 elif label == "POSSIBLE":
                     entity.negation = NegationStatus.POSSIBLE
                 else:
                     entity.negation = NegationStatus.AFFIRMED
                 
                 entity.negex_window = window
        
        return entities
