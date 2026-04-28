import numpy as np
import torch
import pandas as pd
import os

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import (
    SCALER_PATH,
    DRUG_CLASSES_PATH,
    DISEASE_TO_IDX_PATH,
    GENDER_TO_IDX_PATH,
    MODELS_DIR
)

from backend.utils import load_json, load_joblib


class DrugRecommender:
    def __init__(self, model):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ----------------------------
        # Load artifacts
        # ----------------------------
        self.scaler = load_joblib(SCALER_PATH)

        self.drug_classes = load_joblib(DRUG_CLASSES_PATH)
        self.drug_class_to_idx = {d: i for i, d in enumerate(self.drug_classes)}

        self.disease_to_idx = load_joblib(DISEASE_TO_IDX_PATH)
        self.gender_to_idx = load_joblib(GENDER_TO_IDX_PATH)

        self.disease_to_candidates = load_json(
            os.path.join(MODELS_DIR, "disease_to_candidates.json")
        )

        self.model = model
        self.model.eval()

        # ----------------------------
        # Sentence Transformer (semantic fallback layer)
        # ----------------------------
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

        # precompute embeddings
        self.disease_embeddings = self.encoder.encode(
            list(self.disease_to_idx.keys()),
            normalize_embeddings=True
        )

        self.drug_embeddings = self.encoder.encode(
            list(self.drug_class_to_idx.keys()),
            normalize_embeddings=True
        )

        self.disease_list = list(self.disease_to_idx.keys())
        self.drug_list = list(self.drug_class_to_idx.keys())

        # numeric features (must match training order)
        self.numeric_cols = [
            "anchor_age",
            "bmi",
            "bp_systolic",
            "bp_diastolic",
            "height_in",
            "weight_lb",
            "comorbidity_count"
        ]

    # ----------------------------
    # Helpers
    # ----------------------------
    def _normalize_gender(self, gender: str):
        if not gender:
            return None

        g = gender.strip().lower()

        for k in self.gender_to_idx:
            if k.lower() == g:
                return k

        # fallback fuzzy match
        for k in self.gender_to_idx:
            if k.lower().startswith(g):
                return k

        return None

    def _resolve_disease(self, disease: str):
        """
        Try exact match first, then semantic fallback.
        """
        d = disease.strip().lower()

        if d in self.disease_to_idx:
            return d

        # semantic fallback
        emb = self.encoder.encode([d], normalize_embeddings=True)
        sims = cosine_similarity(emb, self.disease_embeddings)[0]
        best_idx = int(np.argmax(sims))

        return self.disease_list[best_idx]

    def _build_numeric_vector(self, patient: dict) -> np.ndarray:
        height_cm = patient.get("height_cm")
        weight_kg = patient.get("weight_kg")

        height_in = (height_cm / 2.54) if height_cm else np.nan
        weight_lb = (weight_kg * 2.20462) if weight_kg else np.nan

        # BMI computed internally
        if height_cm and weight_kg and height_cm > 0:
            bmi = weight_kg / ((height_cm / 100) ** 2)
        else:
            bmi = np.nan

        bp_systolic = patient.get("bp_systolic", np.nan)
        bp_diastolic = patient.get("bp_diastolic", np.nan)

        bp_systolic = bp_systolic if bp_systolic and bp_systolic > 0 else np.nan
        bp_diastolic = bp_diastolic if bp_diastolic and bp_diastolic > 0 else np.nan

        vec = np.array([[
            patient.get("age", np.nan),
            bmi,
            bp_systolic,
            bp_diastolic,
            height_in,
            weight_lb,
            patient.get("comorbidity_count", 0),
        ]], dtype=np.float32)

        df = pd.DataFrame(vec, columns=self.numeric_cols)
        df = df.fillna(df.median(numeric_only=True))

        return self.scaler.transform(df.values)

    # ----------------------------
    # Main inference
    # ----------------------------
    def recommend(self, disease: str, patient: dict, top_k: int = 10):

        # normalize disease using semantic fallback
        disease = self._resolve_disease(disease)

        if disease not in self.disease_to_candidates:
            raise ValueError(f"No candidates found for disease: {disease}")

        if disease not in self.disease_to_idx:
            raise ValueError(f"Disease not in vocabulary after mapping: {disease}")

        # ----------------------------
        # Gender handling (SAFE)
        # ----------------------------
        raw_gender = patient.get("gender")
        gender = self._normalize_gender(raw_gender)

        if gender is None:
            # SAFE fallback instead of crashing pipeline
            gender = list(self.gender_to_idx.keys())[0]

        gender_idx = self.gender_to_idx[gender]

        # ----------------------------
        # Numeric features
        # ----------------------------
        row_num = self._build_numeric_vector(patient)

        disease_idx = self.disease_to_idx[disease]

        # ----------------------------
        # Candidates
        # ----------------------------
        candidates = self.disease_to_candidates[disease]

        candidate_indices = [
            self.drug_class_to_idx[d]
            for d in candidates
            if d in self.drug_class_to_idx
        ]

        if not candidate_indices:
            raise ValueError(f"No valid drug candidates for: {disease}")

        # ----------------------------
        # Tensor construction
        # ----------------------------
        n = len(candidate_indices)

        x_num = torch.tensor(row_num, dtype=torch.float32, device=self.device).repeat(n, 1)
        disease_tensor = torch.full((n,), disease_idx, dtype=torch.long, device=self.device)
        gender_tensor = torch.full((n,), gender_idx, dtype=torch.long, device=self.device)
        drug_tensor = torch.tensor(candidate_indices, dtype=torch.long, device=self.device)

        # ----------------------------
        # Model inference
        # ----------------------------
        with torch.no_grad():
            scores = self.model(x_num, disease_tensor, gender_tensor, drug_tensor)
            probs = torch.sigmoid(scores)

        top_vals, top_idx = torch.topk(probs, k=min(top_k, len(probs)))

        # ----------------------------
        # Output mapping
        # ----------------------------
        results = []
        for score, idx in zip(top_vals.tolist(), top_idx.tolist()):
            drug_idx = candidate_indices[idx]
            drug_id = self.drug_classes[drug_idx]

            results.append({
                "drugbank_id": drug_id,
                "probability": float(score)
            })

        return {
            "disease": disease,
            "top_k": top_k,
            "recommendations": results
        }