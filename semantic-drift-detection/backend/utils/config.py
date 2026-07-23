"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API
    api_key: str = "dev-key"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    # Database
    database_url: str = "sqlite+aiosqlite:///./drift_detection.db"

    # LLM
    llm_backend: str = "ollama"          # "ollama" (fine-tuned, deployed) | "hf" | "mock"
    llm_mode: str = "fine_tuned"
    llm_model_name: str = "mistralai/Mistral-7B-Instruct-v0.2"
    llm_adapter_path: str = "./models/lora_adapter"
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.1
    llm_timeout_seconds: int = 60

    # Hugging Face
    hf_token: str = ""
    hf_cache_dir: str = "./models/hf_cache"

    # Ollama
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "semantic-drift"

    # Sandbox
    sandbox_image: str = "terraform-sandbox:latest"
    sandbox_timeout_seconds: int = 30
    sandbox_memory_limit: str = "256m"
    sandbox_cpu_limit: float = 0.5

    # Training
    train_dataset_path: str = "./data/synthetic_dataset/train.jsonl"
    eval_dataset_path: str = "./data/synthetic_dataset/eval.jsonl"
    test_dataset_path: str = "./data/synthetic_dataset/test.jsonl"
    model_output_dir: str = "./models/lora_adapter"
    train_batch_size: int = 4
    train_epochs: int = 3
    lora_r: int = 16
    lora_alpha: int = 32

    # Frontend
    next_public_api_url: str = "http://localhost:8000"


settings = Settings()
