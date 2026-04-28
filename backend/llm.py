import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from backend.config import BASE_MODEL_DIR, ADAPTER_MODEL_DIR


class LocalLLMClient:
    """
    Local LLM inference client:
    - Loads base model from disk
    - Loads LoRA adapter from disk
    - Uses 4-bit quantization for VRAM saving
    """

    _model = None
    _tokenizer = None

    def __init__(self):
        if LocalLLMClient._model is None or LocalLLMClient._tokenizer is None:
            self._load()

        self.model = LocalLLMClient._model
        self.tokenizer = LocalLLMClient._tokenizer

    def _load(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not detected. Cannot load 4-bit model.")

        if not os.path.isdir(BASE_MODEL_DIR):
            raise FileNotFoundError(f"Base model directory not found: {BASE_MODEL_DIR}")

        if not os.path.isdir(ADAPTER_MODEL_DIR):
            raise FileNotFoundError(f"Adapter directory not found: {ADAPTER_MODEL_DIR}")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )

        print(f"[LLM] Loading tokenizer from: {BASE_MODEL_DIR}")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR, use_fast=True)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[LLM] Loading base model (4-bit) from: {BASE_MODEL_DIR}")
       
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_DIR,
            quantization_config=bnb_config,
            device_map={"": 0},   # FORCE GPU ONLY
            use_safetensors=True,
            low_cpu_mem_usage=True
        )

        base_model.config.use_cache = True

        print(f"[LLM] Loading adapter from: {ADAPTER_MODEL_DIR}")
        model = PeftModel.from_pretrained(base_model, ADAPTER_MODEL_DIR)

        model.eval()

        LocalLLMClient._model = model
        LocalLLMClient._tokenizer = tokenizer

        print("[LLM] Base + Adapter loaded successfully (4-bit).")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> str:

        if not prompt or not str(prompt).strip():
            raise ValueError("Prompt cannot be empty")

        prompt = str(prompt).strip()

        formatted_prompt = f"<s>[INST] {prompt} [/INST]"

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )

        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Correct way: remove everything before [/INST]
        if "[/INST]" in decoded:
            decoded = decoded.split("[/INST]", 1)[1].strip()

        return decoded