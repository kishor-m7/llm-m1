
import asyncio

from config import load_providers
from providers import generate_response


async def main():

    providers = load_providers()

    if not providers:
        print("No providers configured.")
        return

    messages = [
        {
            "role": "user",
            "content": "Explain Artificial Intelligence in two sentences."
        }
    ]

    print("\n========== LLM PROVIDER TEST ==========\n")

    for provider in providers:

        print(f"\nTesting: {provider.name}")
        print(f"Model: {provider.model}")

        try:

            result = await generate_response(
                provider.name,
                messages
            )

            print("STATUS: SUCCESS")
            print("ANSWER:", result["answer"])
            print("TIME:", result["response_time"], "seconds")
            print("INPUT TOKENS:", result["input_tokens"])
            print("OUTPUT TOKENS:", result["output_tokens"])

        except Exception as error:

            print("STATUS: FAILED")
            print("ERROR:", type(error).__name__)
            print("STATUS CODE:", getattr(error, "status_code", None))
            print("DETAIL:", str(error)[:1000])

            if getattr(error, "body", None):
                print("API ERROR BODY:", error.body)

            if getattr(error, "response", None):
                print(
                    "RESPONSE BODY:",
                    error.response.text[:1500]
                )        

if __name__ == "__main__":
    asyncio.run(main())
