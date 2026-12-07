from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "MedGuard AI"
    app_env: str = "development"
    debug: bool = True
    api_v1_prefix: str = "/api"
    frontend_origin: str = "http://localhost:5173"
    database_url: str = "sqlite:///./medguard_dev.db"
    ai_cost_policy: str = "free_only"
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_model: str = "qwen2.5:1.5b"
    gemini_api_key: str = ""
    gemini_model: str = ""
    gemini_free_tier_enabled: bool = False
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    openrouter_free_tier_enabled: bool = False
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_paid_calls_enabled: bool = False
    ai_request_timeout_seconds: int = Field(default=30, ge=5, le=300)
    jwt_secret_key: str = "dev-only-change-this-secret-before-deployment"
    access_token_minutes: int = Field(default=30, ge=5, le=240)
    document_storage_dir: str = "data/documents"
    document_storage_backend: str = "local"
    supabase_url: str = ""
    supabase_service_role_key: str = ""
    supabase_storage_bucket: str = "medguard-documents"
    document_max_bytes: int = Field(default=15 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    document_max_pages: int = Field(default=100, ge=1, le=500)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_dir: str = "data/embeddings"
    xray_checkpoint_path: str = "data/models/chestxray14_densenet121.pt"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @model_validator(mode="after")
    def validate_auth_settings(self):
        if self.ai_cost_policy not in {"free_only", "allow_paid"}:
            raise ValueError("AI_COST_POLICY must be 'free_only' or 'allow_paid'")
        if len(self.jwt_secret_key) < 32:
            raise ValueError("JWT_SECRET_KEY must contain at least 32 characters")
        if self.app_env.lower() in {"prod", "production"} and "dev-only" in self.jwt_secret_key.lower():
            raise ValueError("Set a unique JWT_SECRET_KEY before running in production")
        if self.document_storage_backend not in {"local", "supabase"}:
            raise ValueError("DOCUMENT_STORAGE_BACKEND must be 'local' or 'supabase'")
        if self.document_storage_backend == "supabase" and not (self.supabase_url and self.supabase_service_role_key):
            raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required for Supabase document storage")
        return self

settings = Settings()
