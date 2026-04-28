from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import PipelineRequest, PipelineResponse, DDIRequest, RAGRequest, LLMRequest
from backend.pipeline import AeroMedPipeline
from backend.ddi import DDIPredictor
from backend.rag_genomics import GenomicRAG
from backend.drug_mapper import DrugMapper
from backend.llm_kaggle import LocalLLMClient


app = FastAPI(title="AeroMed AI Backend", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = AeroMedPipeline()
ddi_model = DDIPredictor()
rag = GenomicRAG()
llm = LocalLLMClient()
mapper = DrugMapper()


@app.get("/")
def root():
    return {"status": "AeroMed AI Backend running"}


@app.post("/predict/pipeline", response_model=PipelineResponse)
def predict_pipeline(req: PipelineRequest):
    out = pipeline.run(
        disease=req.disease,
        description=req.description,
        drugs_taken=req.drugs_taken or [],
        rsids=req.rsids or []
    )
    return PipelineResponse(**out)


@app.post("/predict/ddi")
def predict_ddi(req: DDIRequest):
    a_id = mapper.get_drugbank_id(req.drug_a)
    b_id = mapper.get_drugbank_id(req.drug_b)

    if not a_id or not b_id:
        return {
            "error": "Drug mapping failed (name not found in drug_master.csv)",
            "drug_a": req.drug_a,
            "drug_b": req.drug_b
        }

    result = ddi_model.predict(a_id, b_id)
    result["drug_a"] = req.drug_a
    result["drug_b"] = req.drug_b
    return result


@app.post("/predict/rag")
def predict_rag(req: RAGRequest):
    results = rag.search(req.query, top_k=req.top_k)
    return {"results": results}


@app.post("/predict/llm")
def predict_llm(req: LLMRequest):
    text = llm.generate(req.prompt)
    return {"generated_text": text}