import torch
import json
from typing import List, Dict, Any, Optional

from backend.ddi import DDIPredictor
from backend.rag_genomics import GenomicRAG
from backend.llm_kaggle import LocalLLMClient
from backend.drug_mapper import DrugMapper
from backend.drug_recommender import DrugRecommender
from backend.drug_rank_model import DrugRankModel  # <-- your model class



def load_model(device):

    with open("models/model_config.json", "r") as f:
        cfg = json.load(f)

    model = DrugRankModel(
        num_numeric_features=cfg["num_numeric_features"],
        disease_vocab_size=cfg["disease_vocab_size"],
        gender_vocab_size=cfg["gender_vocab_size"],
        drug_vocab_size=cfg["drug_vocab_size"],
        emb_dim=cfg["emb_dim"],
        hidden_dim=cfg["hidden_dim"]
    )

    model.load_state_dict(
        torch.load("./models/drug_rank_model.pth", map_location=device)
    )

    model.to(device)
    model.eval()

    return model



class AeroMedPipeline:

    def __init__(self):
        self.ddi = DDIPredictor()
        self.rag = GenomicRAG()
        self.llm = LocalLLMClient()
        self.mapper = DrugMapper()

        # -----------------------------
        # LOAD MODEL PROPERLY
        # -----------------------------
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = load_model(self.device)

        self.recommender = DrugRecommender(model=self.model)


    # -----------------------------
    # STEP 1: Drug Recommendation
    # -----------------------------
    def _get_candidate_drugs(
        self,
        disease: str,
        patient: Optional[Dict] = None,
        top_k: int = 10
    ) -> List[str]:

        patient = patient or {}

        result = self.recommender.recommend(
            disease=disease,
            patient=patient,
            top_k=top_k
        )

        # returns list of dicts -> extract ids
        return [r["drugbank_id"] for r in result["recommendations"]]

    # -----------------------------
    # STEP 2: DDI check
    # -----------------------------
    def _check_ddi(self, drugs_taken: List[str]) -> List[Dict[str, Any]]:
        warnings = []

        if not drugs_taken or len(drugs_taken) < 2:
            return warnings

        mapped = []
        for drug in drugs_taken:
            drug_id = self.mapper.get_drugbank_id(drug)
            if drug_id:
                mapped.append((drug, drug_id))
            else:
                warnings.append({
                    "drug": drug,
                    "error": "Mapping failed"
                })

        for i in range(len(mapped)):
            for j in range(i + 1, len(mapped)):
                name_a, id_a = mapped[i]
                name_b, id_b = mapped[j]

                result = self.ddi.predict(id_a, id_b)

                warnings.append({
                    "drug_a": name_a,
                    "drug_b": name_b,
                    **result
                })

        return warnings

    # -----------------------------
    # STEP 3: Genomic RAG
    # -----------------------------
    def _get_genomic_findings(self, disease: str, rsids: List[str]) -> List[Dict]:
        findings = []

        for rsid in rsids:
            query = f"{disease} {rsid}"
            results = self.rag.search(query, top_k=3)
            findings.extend(results)

        return findings

    # -----------------------------
    # STEP 4: LLM report
    # -----------------------------
    def _generate_report(
        self,
        disease: str,
        description: str,
        candidates: List[str],
        ddi: List[Dict],
        genomic: List[Dict]
    ) -> str:

        prompt = f"""
<s>[INST]
You are AeroMed AI, a clinical decision support system.

Rules:
- Do NOT hallucinate.
- Use only provided evidence.
- If uncertain, say "Insufficient evidence".

INPUT:

Disease: {disease}
Patient Description: {description}

Candidate Drugs:
{candidates}

DDI Analysis (patient drugs only):
{ddi}

Genomic Evidence:
{genomic}

OUTPUT FORMAT:
1. Drug Recommendations
2. Safety / DDI Warnings
3. Genomic Insights
4. Final Clinical Summary
[/INST]
"""

        return self.llm.generate(prompt)

    # -----------------------------
    # MAIN PIPELINE
    # -----------------------------
    def run(
        self,
        disease: str,
        description: str,
        patient: Optional[Dict] = None,
        drugs_taken: Optional[List[str]] = None,
        rsids: Optional[List[str]] = None
    ) -> Dict[str, Any]:

        patient = patient or {}
        drugs_taken = drugs_taken or []
        rsids = rsids or []

        # 1. drug candidates
        candidates = self._get_candidate_drugs(
            disease=disease,
            patient=patient
        )

        # 2. DDI
        ddi_warnings = self._check_ddi(drugs_taken)

        # 3. genomics
        genomic_findings = self._get_genomic_findings(disease, rsids)

        # 4. LLM synthesis
        final_report = self._generate_report(
            disease=disease,
            description=description,
            candidates=candidates,
            ddi=ddi_warnings,
            genomic=genomic_findings
        )

        return {
            "candidate_drugs": candidates,
            "ddi_warnings": ddi_warnings,
            "genomic_findings": genomic_findings,
            "final_report": final_report
        }