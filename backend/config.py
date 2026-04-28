import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "models")

BASE_MODEL_DIR = os.path.join(MODELS_DIR, "base_biomistral")
ADAPTER_MODEL_DIR = os.path.join(MODELS_DIR, "adapter_llm")

DDI_MODEL_PATH = os.path.join(MODELS_DIR, "ddi_gnn_model.pth")

DDI_NODE_FEATURES_PATH = os.path.join(MODELS_DIR, "ddi_node_features.npy")
DDI_EDGE_INDEX_PATH = os.path.join(MODELS_DIR, "ddi_edge_index.pt")

DISEASE_VOCAB_PATH = os.path.join(MODELS_DIR, "disease_vocab.pkl")
DISEASE_TO_IDX_PATH = os.path.join(MODELS_DIR, "disease_to_idx.pkl")

GENDER_VOCAB_PATH = os.path.join(MODELS_DIR, "gender_vocab.pkl")
GENDER_TO_IDX_PATH = os.path.join(MODELS_DIR, "gender_to_idx.pkl")

SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
PAIRWISE_DATA_PATH = os.path.join(MODELS_DIR, "pairwise_data.npz")

DRUG_CLASSES_PATH = os.path.join(MODELS_DIR, "drug_classes.pkl")
DRUG_MASTER_CSV_PATH = os.path.join(BASE_DIR, "models", "drug_master.csv")

GENOMIC_INDEX_PATH = os.path.join(MODELS_DIR, "genomic_index.faiss")
GENOMIC_METADATA_PATH = os.path.join(MODELS_DIR, "genomic_metadata.pkl")

PGX_JSON_PATH = os.path.join(MODELS_DIR, "drugbank_pgx_knowledge.json")
