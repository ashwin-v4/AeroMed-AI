from pydantic import BaseModel
from typing import Optional, List, Dict


class PatientMetadata(BaseModel):
    age: Optional[int] = None
    gender: Optional[str] = None
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None
    bmi: Optional[float] = None
    bp_systolic: Optional[int] = None
    bp_diastolic: Optional[int] = None


class PipelineRequest(BaseModel):
    disease: str
    description: str
    patient: Optional[PatientMetadata] = None
    drugs_taken: Optional[List[str]] = []  # for DDI check
    rsids: Optional[List[str]] = []        # genomic input


class DDIRequest(BaseModel):
    drug_a: str
    drug_b: str


class RAGRequest(BaseModel):
    query: str
    top_k: int = 5


class LLMRequest(BaseModel):
    prompt: str


class PipelineResponse(BaseModel):
    candidate_drugs: List[str]
    ddi_warnings: List[str]
    genomic_findings: List[str]
    final_report: str