import os
from dotenv import load_dotenv

load_dotenv(override=True)
key = os.getenv("GOOGLE_API_KEY")

try:
    from google import genai
    client = genai.Client(api_key=key)
    print("Listing available Google models:")
    for m in client.models.list():
        if "embed" in m.name.lower():
            print(f" - {m.name}")
except Exception as e:
    print(f"Error listing models: {e}")
