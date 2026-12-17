
import asyncio
import json

from router import route_request


async def main():

    messages = [
        {
            "role": "user",
            "content": "What is Machine Learning? Explain in simple words."
        }
    ]

    print("\n========== LLM FALLBACK ROUTER ==========\n")

    result = await route_request(messages)

    print("\n========== FINAL RESULT ==========\n")

    print(json.dumps(result, indent=4))

    if result["status"] == "success":

        print("\nFINAL ANSWER:")
        print(result["answer"])

        print("\nSUCCESSFUL PROVIDER:")
        print(result["provider"])

        print("\nTOTAL EXECUTION TIME:")
        print(result["total_execution_time"], "seconds")

    else:

        print("\nALL PROVIDERS FAILED")


if __name__ == "__main__":
    asyncio.run(main())
