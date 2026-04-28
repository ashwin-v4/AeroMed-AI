# AeroMed AI – Drug Recommendation and Safety Analysis System

## Overview
AeroMed AI is an AI-powered clinical decision support system that recommends drugs based on patient health data and disease description. It integrates drug recommendation, drug–drug interaction (DDI) prediction, pharmacogenomic evidence retrieval, and local LLM-based report generation into a single automated pipeline.

The system aims to improve prescription safety by combining recommendation ranking, interaction risk prediction, and genomic evidence interpretation.

---

## Key Features
- Candidate drug recommendation based on disease and patient metadata
- Drug ranking using a trained neural scoring model
- Drug–drug interaction probability prediction using a Graph Neural Network (GNN)
- Pharmacogenomic evidence retrieval using FAISS-based RAG pipeline
- Final medical report generation using a locally deployed LLM (base + LoRA adapter)
- FastAPI backend with modular prediction endpoints

---

## Inputs and Outputs
### Input
The system accepts:
- Disease name
- Disease description
- Patient details (age, gender, height, weight, BMI, BP)
- Current drugs taken
- rsID list (genomic variants)

### Output
The system generates:
- Ranked candidate drug recommendations
- DDI warnings with interaction probability
- Genomic findings (drug–variant associations)
- Final AI-generated medical report

---

## Project Architecture
AeroMed AI consists of four major modules:

### 1. Drug Recommendation Module
A trained neural ranking model predicts the suitability of candidate drugs using:
- Disease embedding
- Gender embedding
- Numeric clinical features (age, BMI, BP, height, weight, comorbidity count)
- Candidate drug embeddings

The model returns ranked DrugBank IDs which are mapped to drug names using DrugBank metadata.

### 2. DDI Prediction Module
A Graph Neural Network predicts drug–drug interaction probability between two drugs.  
It outputs:
- Interaction probability score
- Interaction label (True/False)

### 3. Pharmacogenomic RAG Module
A FAISS vector index stores genomic evidence.  
Given a drug query, the module retrieves top pharmacogenomic findings such as:
- Gene symbol
- rsID variant
- Phenotype category
- Evidence level

### 4. Local LLM Report Generator
A base LLM (BioMistral) with a LoRA adapter is loaded locally using 4-bit quantization.  
It generates the final structured medical report using:
- Candidate recommendations
- DDI output
- RAG genomic evidence

---

## Tech Stack
- Python 3.10+
- FastAPI (Backend API)
- PyTorch (Model inference)
- Transformers + PEFT (LLM inference with adapter)
- BitsAndBytes (4-bit quantization)
- FAISS (Vector search for RAG)
- Scikit-learn (scaler and preprocessing)

---

## Folder Structure
