import re
import pandas as pd
from typing import Optional, Dict

from rapidfuzz import process, fuzz

from backend.config import DRUG_MASTER_CSV_PATH


class DrugMapper:
    """
    Maps user drug names -> DrugBank ID.

    Supports:
    - Exact DrugBank ID input (DBxxxxx)
    - Normalized exact name match
    - Fuzzy match fallback (rapidfuzz)
    """

    def __init__(self, enable_fuzzy: bool = True):
        self.enable_fuzzy = enable_fuzzy

        df = pd.read_csv(DRUG_MASTER_CSV_PATH)

        if "drugbank_id" not in df.columns or "name" not in df.columns:
            raise ValueError("drug_master.csv must contain columns: drugbank_id, name")

        df = df.dropna(subset=["drugbank_id", "name"]).copy()

        df["drugbank_id"] = df["drugbank_id"].astype(str).str.strip()
        df["name_clean"] = df["name"].astype(str).apply(self._normalize_drug_name)

        self.name_to_id: Dict[str, str] = {}

        for _, row in df.iterrows():
            name_clean = row["name_clean"]
            drugbank_id = row["drugbank_id"]

            if name_clean and name_clean not in self.name_to_id:
                self.name_to_id[name_clean] = drugbank_id

        self.known_names = list(self.name_to_id.keys())
        self.all_ids = set(df["drugbank_id"].values)

    @staticmethod
    def _normalize_drug_name(name: str) -> str:
        if name is None:
            return ""

        x = str(name).strip().lower()

        # Remove bracket content
        x = re.sub(r"\(.*?\)", " ", x)

        # Remove dosage like 5mg, 10 ml, etc.
        x = re.sub(r"\b\d+(\.\d+)?\s*(mg|mcg|g|ml|iu|unit|%)\b", " ", x)

        # Remove common dosage forms
        x = re.sub(
            r"\b(tablet|capsule|syrup|injection|solution|cream|gel|spray|patch|drops|oral|iv|im|prefilled)\b",
            " ",
            x
        )

        # Remove punctuation except hyphen
        x = re.sub(r"[^a-z0-9\s\-]", " ", x)

        # Collapse spaces
        x = re.sub(r"\s+", " ", x).strip()

        return x

    def get_drugbank_id(self, drug_name: str, fuzzy_threshold: int = 85) -> Optional[str]:
        if not drug_name:
            return None

        raw = str(drug_name).strip()

        # Direct DrugBank ID support
        if raw.upper().startswith("DB") and raw in self.all_ids:
            return raw

        cleaned = self._normalize_drug_name(raw)

        # Exact match
        if cleaned in self.name_to_id:
            return self.name_to_id[cleaned]

        # Fuzzy match
        if self.enable_fuzzy and self.known_names:
            match = process.extractOne(
                cleaned,
                self.known_names,
                scorer=fuzz.WRatio
            )

            if match:
                best_name, score, _ = match
                if score >= fuzzy_threshold:
                    return self.name_to_id[best_name]

        return None

    def must_get_drugbank_id(self, drug_name: str) -> str:
        dbid = self.get_drugbank_id(drug_name)
        if not dbid:
            raise ValueError(f"Drug '{drug_name}' not found in drug_master.csv")
        return dbid