import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/cellgemma-e4b"
)

model=ChatHuggingFace(llm=llm)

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

response = model.invoke(messages)