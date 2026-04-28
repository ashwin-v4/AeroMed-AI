import os
import time
import requests


#KAGGLE_LLM_URL = os.getenv("KAGGLE_LLM_URL")
KAGGLE_LLM_URL = "https://tactless-duplex-empirical.ngrok-free.dev"

if not KAGGLE_LLM_URL:
    raise RuntimeError(
        "KAGGLE_LLM_URL not set.\n"
        "Run Kaggle notebook and copy ngrok URL:\n"
        "export KAGGLE_LLM_URL=https://xxxx.ngrok-free.app"
    )

KAGGLE_LLM_URL = KAGGLE_LLM_URL.rstrip("/")


class LocalLLMClient:
    """
    Remote LLM client (Kaggle GPU backend).
    Drop-in replacement for local model.
    """

    def __init__(self):
        self.base = KAGGLE_LLM_URL
        self.generate_url = f"{self.base}/generate"
        self.health_url = f"{self.base}/health"

        self._check_server()

    def _check_server(self):
        print(f"[LLM] Connecting to {self.base}")

        for i in range(3):
            try:
                r = requests.get(self.health_url, timeout=10)
                if r.status_code == 200:
                    print("[LLM] Connected:", r.json())
                    return
            except Exception as e:
                print(f"[LLM] Retry {i+1}/3 failed:", e)
                time.sleep(3)

        raise ConnectionError("Kaggle LLM server not reachable")

    def generate(self, prompt: str,
                 max_new_tokens: int = 256,
                 temperature: float = 0.2,
                 top_p: float = 0.9):

        if not prompt or not prompt.strip():
            raise ValueError("Empty prompt")

        payload = {
            "prompt": prompt.strip(),
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

        try:
            r = requests.post(self.generate_url, json=payload, timeout=180)
        except requests.Timeout:
            raise TimeoutError("Generation timeout (>180s)")
        except requests.ConnectionError:
            raise ConnectionError("Lost Kaggle connection")

        if r.status_code != 200:
            raise RuntimeError(f"Server error: {r.text}")

        data = r.json()
        return data.get("response", "")