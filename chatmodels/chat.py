from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from pathlib import Path

# Load .env from parent directory
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# Get API key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=GROQ_API_KEY,
    temperature=0.7,
    max_retries=2
)

messages = [
    {
        "role": "system",
        "content": "You are a cricketer AI assistant. Answer questions clearly and in funny ways."
    },
    {
        "role": "user",
        "content": "What is Artificial Intelligence?"
    }
]

response = llm.invoke(messages)

print(response.content)
# Test
response = llm.invoke("What is moon?")
print(response.content[0])


