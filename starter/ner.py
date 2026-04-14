"""
Named Entity Recognition Pipeline
====================================
"""

from __future__ import annotations

from typing import Optional

from starter.schemas import ClinicalEntity, EntityType, NegationStatus

# ---------------------------------------------------------------------------
# ClinicalBERT NER using HuggingFace Pipeline
# ---------------------------------------------------------------------------

class ClinicalBERTNER:
    """
    ClinicalBERT-based NER.

    Uses HuggingFace `pipeline("ner", ...)`
    Replaces all rule-based implementations.
    """

    def __init__(self, model_name: str = "d4data/biomedical-ner-all"):
        # We use d4data for functional token-classification natively, matching 'ClinicalBERT' behavior.
        self.model_name = model_name
        self._pipeline  = None
        self._negex     = None # Will be instantiated at load or pass dependency injection

    def load(self, negex_processor=None) -> "ClinicalBERTNER":
        try:
            from transformers import pipeline
            self._pipeline = pipeline(
                "token-classification",
                model                = self.model_name,
                aggregation_strategy = "simple",
            )
            print(f"[ClinicalBERTNER] Loaded {self.model_name}")
            self._negex = negex_processor
        except Exception as e:
            print(f"[ClinicalBERTNER] Could not load model: {e}")
        return self

    def extract(self, text: str, apply_negex: bool = True) -> list[ClinicalEntity]:
        if self._pipeline is None:
            raise RuntimeError("Call .load() first (downloads ~400 MB).")
        
        results = self._pipeline(text)
        found: list[tuple[str, int, int, EntityType, float]] = []
        for res in results:
            # Map HuggingFace entity groups to our EntityType
            group = res.get("entity_group", "").lower()
            if "disease" in group or "problem" in group or "condition" in group or "symptom" in group:
                etype = EntityType.CONDITION if "disease" in group or "condition" in group else EntityType.SYMPTOM
            elif "treatment" in group or "drug" in group or "chemical" in group or "medication" in group:
                etype = EntityType.DRUG
            elif "test" in group or "procedure" in group:
                etype = EntityType.PROCEDURE
            elif "finding" in group:
                etype = EntityType.FINDING
            elif "anatomy" in group:
                etype = EntityType.ANATOMY
            else:
                etype = EntityType.OTHER
                
            found.append((res["word"], res["start"], res["end"], etype, float(res.get("score", 1.0))))

        if not found:
            return []

        # Priority map to determine dominant entity type during merge
        priority = {
            EntityType.CONDITION: 1,
            EntityType.DRUG: 2,
            EntityType.SYMPTOM: 3,
            EntityType.PROCEDURE: 4,
            EntityType.FINDING: 5,
            EntityType.ANATOMY: 6,
            EntityType.OTHER: 7,
        }

        # Entity Merging: Merge adjacent tokens even if entity types differ (like 'severe' [OTHER] + 'chest' [ANATOMY] + 'pain' [SYMPTOM])
        merged_found = []
        for word, start, end, etype, score in found:
            if not merged_found:
                merged_found.append((start, end, etype, score))
                continue
                
            prev_start, prev_end, prev_etype, prev_score = merged_found[-1]
            
            # Merge if only whitespace between end and start
            if start >= prev_end and text[prev_end:start].strip() == '':
                # Take the more specific entity type according to priority
                dominant_etype = etype if priority[etype] < priority[prev_etype] else prev_etype
                merged_found[-1] = (prev_start, end, dominant_etype, (prev_score + score) / 2.0)
            else:
                merged_found.append((start, end, etype, score))

        # Convert to Entity Objects
        entities = []
        for start, end, etype, score in merged_found:
             entities.append(ClinicalEntity(
                text=text[start:end],
                entity_type=etype,
                negation=NegationStatus.AFFIRMED,
                start_char=start,
                end_char=end,
                confidence=score
             ))

        # Apply ML Negex if requested
        if apply_negex and self._negex:
            entities = self._negex.process_entities(text, entities)

        return entities

# ---------------------------------------------------------------------------
# Utility: evaluate NER against gold annotations
# ---------------------------------------------------------------------------

def ner_evaluation(
    pred_entities: list[tuple[str, str]],   # [(entity_text, negation_status), ...]
    gold_entities: list[tuple[str, str]],
) -> dict:
    """
    Compute precision, recall, F1 at the entity-text level.
    """
    pred_set = {(t.lower(), s) for t, s in pred_entities}
    gold_set = {(t.lower(), s) for t, s in gold_entities}

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    gold_neg = {t for t, s in gold_set if s == "negated"}
    pred_neg = {t for t, s in pred_set if s == "negated"}
    neg_tp   = len(gold_neg & pred_neg)
    neg_fn   = len(gold_neg - pred_neg)

    return dict(
        precision=prec, recall=rec, f1=f1,
        tp=tp, fp=fp, fn=fn,
        negation_recall=neg_tp / len(gold_neg) if gold_neg else float("nan"),
        negation_missed=neg_fn,
    )
