
import os
import requests

from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Gemini API key is missing.")
    raise SystemExit(1)

url = "https://generativelanguage.googleapis.com/v1beta/models"

response = requests.get(
    url,
    params={"key": api_key},
    timeout=20
)

print("HTTP STATUS:", response.status_code)

if response.status_code != 200:
    print("ERROR:", response.text[:1500])
    raise SystemExit(1)

data = response.json()

print("\nAVAILABLE GEMINI MODELS:\n")

for model in data.get("models", []):

    methods = model.get("supportedGenerationMethods", [])

    if "generateContent" in methods:
        print(model["name"])
