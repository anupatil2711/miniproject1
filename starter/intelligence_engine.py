import pandas as pd
from collections import Counter
import os
from starter.topic_model import LDATopicModel, preprocess_for_topics

class TopicComparisonEngine:
    def __init__(self):
        self.lda_historical = LDATopicModel(n_topics=5)
        self.lda_new = LDATopicModel(n_topics=3)
        self.hist_mapping = {}
        self.new_mapping = {}
        self.is_ready = False
        
    def _fit_model_and_map(self, df: pd.DataFrame, model: LDATopicModel) -> dict:
        """
        Extracts features, fits the LDA model, and maps topic clusters to the original topic name.
        """
        # Ensure we have the required columns
        if not all(col in df.columns for col in ['title', 'abstract', 'keywords', 'topic']):
            raise ValueError("Dataframe is missing required columns for comparison.")
            
        # 1. Feature Extraction as specified
        texts = df.apply(lambda row: f"{row['title']} {row['abstract']} {row['keywords']}", axis=1).tolist()
        
        # 2. Preprocessing
        texts_proc = preprocess_for_topics(texts)
        
        # 3. Fit Model
        model.fit(texts_proc)
        
        # 4. Map back to original "Topic" labels (The WOW factor)
        assignments = model.assign_topics(df['article_id'].tolist(), texts_proc)
        
        # Cluster true topics
        mapping = {i: [] for i in range(model.n_topics)}
        for idx, assign in enumerate(assignments):
            true_topic = df.iloc[idx]['topic']
            mapping[assign.dominant_topic_id].append(true_topic)
            
        # Find majority
        final_mapping = {}
        for t_id, true_topics in mapping.items():
            if true_topics:
                most_common = Counter(true_topics).most_common(1)[0][0]
                # Format gracefully (e.g., ai_diagnosis -> Ai Diagnosis)
                readable_name = most_common.replace('_', ' ').title()
                # Special cases mapping for prettier display
                if readable_name == "Ai Diagnosis": readable_name = "AI Diagnosis"
                if readable_name == "Mrna Therapeutics": readable_name = "mRNA Therapeutics"
                final_mapping[t_id] = readable_name
            else:
                final_mapping[t_id] = f"Topic {t_id}"
                
        return final_mapping
        
    def initialize(self, hist_path: str, new_path: str):
        if not os.path.exists(hist_path) or not os.path.exists(new_path):
            print("Both historical and new datasets must exist to initialize Comparison Engine.")
            return

        print("Initializing Topic Comparison Engine...")
        df_hist = pd.read_csv(hist_path)
        self.hist_mapping = self._fit_model_and_map(df_hist, self.lda_historical)
        
        df_new = pd.read_csv(new_path)
        self.new_mapping = self._fit_model_and_map(df_new, self.lda_new)
        
        self.is_ready = True
        print("Comparison Engine Initialized.")

    def get_trends(self):
        if not self.is_ready:
            return {"emerging_topics": [], "historical_topics": [], "insights": ["Engine formatting..."]}

        hist_topics = []
        for i in range(self.lda_historical.n_topics):
            terms = self.lda_historical.get_topic_terms(i, top_n=6)
            hist_topics.append({
                "id": i,
                "name": self.hist_mapping.get(i, f"Topic {i}"),
                "keywords": [w for w, _ in terms]
            })
            
        new_topics = []
        for i in range(self.lda_new.n_topics):
            terms = self.lda_new.get_topic_terms(i, top_n=6)
            new_topics.append({
                "id": i,
                "name": self.new_mapping.get(i, f"Topic {i}"),
                "keywords": [w for w, _ in terms]
            })
            
        insights = []
        new_names = set(t["name"] for t in new_topics)
        hist_names = set(t["name"] for t in hist_topics)
        
        # Emerging Insights
        for name in new_names:
            if name not in hist_names:
                insights.append(f"🔥 **{name}** is a rapidly emerging research area not found in the historical baseline.")
            else:
                insights.append(f"📈 **{name}** continues to be a highly relevant active research domain.")
                
        # Established Insights
        for name in hist_names:
            if name not in new_names:
                insights.append(f"📚 **{name}** appears established, representing the foundation of the corpus.")
                
        return {
            "emerging_topics": new_topics,
            "historical_topics": hist_topics,
            "insights": insights
        }
