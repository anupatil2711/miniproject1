import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from starter.negex import NegExProcessor
from starter.ner import GazetteerNER, ClinicalBERTNER
from starter.topic_model import LDATopicModel, BERTopicModel, detect_new_topics, preprocess_for_topics
from starter.schemas import DocumentNEROutput, TopicAssignment, TopicDescriptor, NewTopicAlert
from starter.intelligence_engine import TopicComparisonEngine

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
# We instantiate models here so they are loaded once.
print("Loading NER models...")
gazetteer_ner = GazetteerNER()
# Optional: Load ClinicalBERT. Depending on resources, this might be skipped or loaded on-demand.
try:
    bert_ner = ClinicalBERTNER()
    bert_ner.load()
except Exception as e:
    print(f"Failed to load ClinicalBERTNER: {e}")
    bert_ner = None

proc = NegExProcessor()

print("Loading Topic Models...")
# For real app, you would load pre-fitted models from disk.
# Here we will hold stub implementations until fit is called via a startup or admin script.
lda_model = LDATopicModel(n_topics=5)
bertopic_model = BERTopicModel()

# Initialize the Topic Comparison Engine for the WOW factor /trends endpoint
comparison_engine = TopicComparisonEngine()
try:
    hist_path = "data/historical_articles.csv"
    new_path = "data/new_articles.csv"
    comparison_engine.initialize(hist_path, new_path)
    # Ensure backwards compatibility for legacy endpoints by aliasing
    if comparison_engine.is_ready:
        lda_model = comparison_engine.lda_historical
except Exception as e:
    print("Could not initialize Topic Comparison Engine:", e)


# --- Schemas for Requests ---
class NERRequest(BaseModel):
    doc_id: str = "doc_0"
    text: str
    use_bert: bool = False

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
    if req.use_bert and bert_ner is not None:
        entities = bert_ner.extract(req.text, apply_negex=True)
        model_used = "clinical_bert+negex"
    else:
        entities = gazetteer_ner.extract(req.text, apply_negex=True)
        model_used = "gazetteer+negex"
        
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
    Returns the exact windows and triggers found for each entity, aiding explainability.
    """
    entities = gazetteer_ner.extract(req.text, apply_negex=True)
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

@app.get("/trends")
def get_topic_trends():
    """Returns the WOW factor comparative analysis of Emerging vs Historical topics."""
    if not comparison_engine.is_ready:
        raise HTTPException(status_code=500, detail="Comparison Engine not initialized.")
    return comparison_engine.get_trends()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
