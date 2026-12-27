
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "API key not found. Check your .env file."
    )

client = genai.Client(api_key=api_key)

response = client.interactions.create(
    model="gemini-3.8-flash",
    input=(
        "Explain RMSD in molecular dynamics "
        "in two simple sentences."
    ),
)

print("\nGemini API response:\n")
print(response.output_text)
