from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model("groq:openai/gpt-oss-120b",temperature=0.7,max_tokens=50)
response = model.invoke("What is Artificial Intelligence?")
print(response.content)
