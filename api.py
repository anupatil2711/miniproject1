import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from starter.negex import MLNegationDetector
from starter.ner import ClinicalBERTNER
from starter.topic_model import LDATopicModel, BERTopicModel, detect_new_topics, preprocess_for_topics
from starter.schemas import DocumentNEROutput, TopicAssignment, TopicDescriptor, NewTopicAlert
from starter.intelligence_engine import UnifiedTopicEngine

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="MedInsight AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir("frontend"):
    app.mount("/app", StaticFiles(directory="frontend"), name="frontend")

# --- Global Models ---
print("Loading NER & Negation ML Models...")

ml_negation = MLNegationDetector()
try:
    ml_negation.load()
except Exception as e:
    print(f"Failed to load MLNegationDetector: {e}")

clinical_ner = ClinicalBERTNER()
try:
    # Pass negex processor directly to NER via dependency injection
    clinical_ner.load(negex_processor=ml_negation)
except Exception as e:
    print(f"Failed to load ClinicalBERTNER: {e}")

print("Loading Topic Models...")
lda_model = LDATopicModel(n_topics=5)
bertopic_model = BERTopicModel()

comparison_engine = UnifiedTopicEngine()
try:
    hist_path = "data/historical_articles.csv"
    new_path = "data/new_articles.csv"
    comparison_engine.initialize(hist_path, new_path)
    if comparison_engine.is_ready:
        lda_model = comparison_engine.lda_model
        bertopic_model = comparison_engine.bert_model
except Exception as e:
    print("Could not initialize Unified Topic Engine:", e)


# --- Schemas for Requests ---
class NERRequest(BaseModel):
    doc_id: str = "doc_0"
    text: str
    use_bert: bool = True # Obsolete parameter, kept for backwards compatibility but forced True natively

class TopicRequest(BaseModel):
    doc_ids: List[str]
    texts: List[str]
    model_type: str = "lda"  # "lda" or "bertopic"

class DetectNewRequest(BaseModel):
    doc_ids: List[str]
    texts: List[str]
    threshold: float = 0.35

class ExplainRequest(BaseModel):
    text: str


@app.get("/")
def health_check():
    return {"status": "ok", "message": "MedInsight AI running."}


@app.post("/ner", response_model=DocumentNEROutput)
def extract_entities(req: NERRequest):
    # Completely AI-driven NER Pipeline
    entities = clinical_ner.extract(req.text, apply_negex=True)
    model_used = "clinical_bert+ml_negation"
        
    n_neg = sum(1 for e in entities if e.negation == "negated")
    n_aff = sum(1 for e in entities if e.negation == "affirmed")
    
    return DocumentNEROutput(
        doc_id=req.doc_id,
        source_text=req.text,
        entities=entities,
        n_entities=len(entities),
        n_negated=n_neg,
        n_affirmed=n_aff,
        model_used=model_used
    )


@app.post("/negation")
def detailed_negation(req: ExplainRequest):
    """
    Returns ML explanations out of the unified pipeline.
    """
    entities = clinical_ner.extract(req.text, apply_negex=True)
    explanation = []
    for e in entities:
        explanation.append({
            "entity": e.text,
            "status": e.negation,
            "trigger": e.negation_trigger,
            "negex_window": e.negex_window
        })
    return {"text": req.text, "explanations": explanation}


@app.post("/topics", response_model=List[TopicAssignment])
def assign_topics(req: TopicRequest):
    proc_texts = preprocess_for_topics(req.texts)
    if req.model_type == "bertopic":
        try:
            assignments, _ = bertopic_model.assign_topics(req.doc_ids, req.texts)
            return assignments
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    else:
        if lda_model._model is None:
            raise HTTPException(status_code=500, detail="LDA model not initialized/fitted.")
        return lda_model.assign_topics(req.doc_ids, proc_texts)


@app.post("/detect-new", response_model=List[NewTopicAlert])
def detect_new(req: DetectNewRequest):
    if lda_model._model is None:
        raise HTTPException(status_code=500, detail="LDA model not fitted.")
    
    proc_texts = preprocess_for_topics(req.texts)
    alerts = detect_new_topics(req.doc_ids, req.texts, proc_texts, lda_model, req.threshold)
    return alerts


@app.post("/explain")
def get_topic_explanation():
    """Returns top words for historical LDA topics to show in the UI."""
    if lda_model._model is None:
        return {"topics": []}
    return {"topics": lda_model.to_topic_descriptors()}

@app.get("/unified_topics")
def get_unified_topics():
    if not comparison_engine.is_ready:
        raise HTTPException(status_code=500, detail="Unified Engine not initialized.")
    return comparison_engine.get_unified_data()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
