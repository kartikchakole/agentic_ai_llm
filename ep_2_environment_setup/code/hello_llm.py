import os 
from rich import print 
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Automatically locate and load the .env file even if executed from subdirectories
load_dotenv(override=True)

MODEL_NAME = "qwen/qwen3.8-27b"
MODEL_PROVIDER = "groq"
LLM=init_chat_model(model_name=MODEL_NAME,model_provider=MODEL_PROVIDER)

response = LLM.invoke("hii , how are you")
print(response.text)