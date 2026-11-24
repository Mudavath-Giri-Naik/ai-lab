from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env', env_prefix='GEMINI_', extra='ignore', hide_input_in_errors=True
    )
    api_key: SecretStr
    base_url: str = 'https://generativelanguage.googleapis.com/v1beta/openai/'
    model: str = 'gemini-2.5-flash'
