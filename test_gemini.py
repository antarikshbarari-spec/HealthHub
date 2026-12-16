import time, tomllib
from google import genai

with open(".streamlit/secrets.toml", "rb") as f:
    key = tomllib.load(f)["GEMINI_API_KEY"]
client = genai.Client(api_key=key)

for model in ["gemini-3.5-flash-lite", "gemini-3.8-flash"]:
    print("Testing", model, "...", flush=True)
    start = time.time()
    try:
        reply = client.interactions.create(model=model, input="Say hello in five words.")
        print(reply.output_text)
    except Exception as e:
        print("ERROR:", e)
    print(f"Took {time.time() - start:.1f} seconds\n")