import pandas as pd
from collections import Counter
import os
from starter.topic_model import LDATopicModel, BERTopicModel, preprocess_for_topics

class UnifiedTopicEngine:
    def __init__(self):
        self.lda_model = LDATopicModel(n_topics=5)
        self.bert_model = BERTopicModel()
        self.is_ready = False
        self.results = {}
        
    def initialize(self, hist_path: str, new_path: str):
        if not os.path.exists(hist_path) or not os.path.exists(new_path):
            print("Missing datasets.")
            return

        print("Initializing Unified Topic Engine...")
        df_hist = pd.read_csv(hist_path)
        df_new = pd.read_csv(new_path)
        
        hist_ids = df_hist['article_id'].tolist()
        hist_texts = df_hist.apply(lambda r: f"{r['title']} {r.get('abstract','')} {r.get('keywords','')}", axis=1).tolist()
        hist_orig_topics = df_hist['topic'].tolist() if 'topic' in df_hist.columns else []
        hist_titles = df_hist['title'].tolist()
        
        new_ids = df_new['article_id'].tolist()
        new_texts = df_new.apply(lambda r: f"{r['title']} {r.get('abstract','')} {r.get('keywords','')}", axis=1).tolist()
        new_titles = df_new['title'].tolist()
        
        hist_proc = preprocess_for_topics(hist_texts)
        new_proc = preprocess_for_topics(new_texts)
        
        # BERTopic actually performs better on Raw texts, while LDA requires preprocessed texts.
        # But to have a true 1:1 baseline as requested, we can supply raw texts to BERTopic and preprocessed to LDA.
        # Actually `topic_model.py` fit() expects list[str] either way. Let's use strict processed for LDA, 
        # and raw text string for BERTopic for optimal contextual mapping.
        
        print("Training LDA on historical data...")
        self.lda_model.fit(hist_proc)
        print("Training BERTopic on historical data (CPU fallback creates ~15s boot time)...")
        self.bert_model.fit(hist_texts)
        
        print("Categorizing incoming data streams...")
        self.results = {
            "lda": self._build_payload(self.lda_model, hist_ids, hist_proc, hist_titles, new_ids, new_proc, new_titles, hist_orig_topics),
            "bertopic": self._build_payload(self.bert_model, hist_ids, hist_texts, hist_titles, new_ids, new_texts, new_titles, hist_orig_topics)
        }
        self.is_ready = True
        print("Unified Engine Ready.")
        
    def _build_payload(self, model, hist_ids, hist_train_texts, hist_titles, new_ids, new_test_texts, new_titles, hist_orig):
        hist_assign = model.assign_topics(hist_ids, hist_train_texts)
        new_assign = model.assign_topics(new_ids, new_test_texts)
        
        topics_dict = {}
        for i in range(model.n_topics):
            terms = model.get_topic_terms(i, top_n=6)
            topics_dict[i] = {
                "id": i,
                "name": f"Topic {i}",
                "keywords": [w for w, _ in terms],
                "historical_articles": [],
                "new_articles": []
            }
        
        # Dedicated cluster for explicit outliers (BERTopic outputs -1 natively which we mapped to 999)
        topics_dict[999] = {
            "id": 999,
            "name": "Outliers / Novel / Incoherent",
            "keywords": ["divergent", "noisy", "unclustered"],
            "historical_articles": [],
            "new_articles": []
        }
        
        mapping = {i: [] for i in range(model.n_topics)}
        mapping[999] = []
        
        for idx, assign in enumerate(hist_assign):
            dom = assign.dominant_topic_id
            if dom not in topics_dict:
                topics_dict[dom] = {"id": dom, "name": f"Topic {dom}", "keywords": [], "historical_articles": [], "new_articles": []}
            topics_dict[dom]["historical_articles"].append(hist_titles[idx])
            if hist_orig and dom in mapping: mapping[dom].append(hist_orig[idx])
            
        for idx, assign in enumerate(new_assign):
            dom = assign.dominant_topic_id
            if dom not in topics_dict:
                 topics_dict[dom] = {"id": dom, "name": f"Topic {dom}", "keywords": [], "historical_articles": [], "new_articles": []}
            topics_dict[dom]["new_articles"].append(new_titles[idx])
            
        for t_id, true_topics in mapping.items():
            if true_topics and t_id != 999:
                most_common = Counter(true_topics).most_common(1)[0][0]
                readable_name = most_common.replace('_', ' ').title()
                if readable_name == "Ai Diagnosis": readable_name = "AI Diagnosis"
                if readable_name == "Mrna Therapeutics": readable_name = "mRNA Therapeutics"
                topics_dict[t_id]["name"] = readable_name
                
        final_topics = [v for k, v in topics_dict.items() if (v["historical_articles"] or v["new_articles"])]
        
        return {
            "summary": {
                "n_topics": sum(1 for k in topics_dict if k != 999 and topics_dict[k]["historical_articles"]),
                "n_historical": len(hist_ids),
                "n_new": len(new_ids)
            },
            "topics": final_topics
        }

    def get_unified_data(self):
        if not self.is_ready: return {"error": "Not ready."}
        return self.results
