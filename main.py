import os
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from fastapi.middleware.cors import CORSMiddleware

from transformers import pipeline


load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Request(BaseModel):
    topic: str

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7, max_tokens=1000)

template = PromptTemplate(
    input_variables=["topic"],
    template="Write a blog about: {topic}",
)

@app.get("/")
def home():
    return {"message": "Welcome to the AI Content Generator API!"}

generator = pipeline('text-generation', model='gpt2')

@app.post("/generate")
def generate_content(request: Request):
    topic = request.topic
    prompt = template.format(topic=topic)
    # result = llm.predict(prompt)
    # result = f"This is a generated article about {request.topic}. (Mock response)"
    result = generator(prompt, max_length=1000, num_return_sequences=1)[0]['generated_text']
    formatted_result = result.replace('\n', '<br>')
    return {"content": formatted_result}

