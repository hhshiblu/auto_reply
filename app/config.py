from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    fb_page_id: str = ""
    fb_page_name: str = ""
    fb_page_access_token: str = ""
    fb_verify_token: str = "my_custom_verify_token_123"
    fb_app_secret: str = ""
    fb_graph_api_version: str = "v21.0"

    grok_api_key: str = ""
    grok_model: str = "llama-3.3-70b-versatile"

    page_system_prompt: str = (
        "You are a helpful, polite social media assistant for our Facebook Page. "
        "Reply naturally in the same language as the user (Bengali, Banglish, or English). "
        "Keep replies concise (1-3 sentences) and directly relevant to the post and comment context."
    )

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
