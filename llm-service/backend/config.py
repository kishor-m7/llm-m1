
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ProviderConfig:
    name: str
    api_key: str
    base_url: str
    model: str


def load_providers():

    providers = [
        ProviderConfig(
            name="Gemini",
            api_key=os.getenv("GEMINI_API_KEY", ""),
            base_url=os.getenv("GEMINI_BASE_URL", ""),
            model=os.getenv("GEMINI_MODEL", ""),
        ),

        ProviderConfig(
            name="Groq",
            api_key=os.getenv("GROQ_API_KEY", ""),
            base_url=os.getenv("GROQ_BASE_URL", ""),
            model=os.getenv("GROQ_MODEL", ""),
        ),

        ProviderConfig(
            name="NVIDIA",
            api_key=os.getenv("NVIDIA_API_KEY", ""),
            base_url=os.getenv("NVIDIA_BASE_URL", ""),
            model=os.getenv("NVIDIA_MODEL", ""),
        ),
    ]

    return [
        provider
        for provider in providers
        if provider.api_key
        and provider.base_url
        and provider.model
    ]
