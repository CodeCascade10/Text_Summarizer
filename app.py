# pip install fastapi uvicorn transformers sentencepiece torch jinja2

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re

# ---------------------------------------------------
# App Initialization
# ---------------------------------------------------

app = FastAPI(
    title="Dialogue Summarization System",
    description="Summarize dialogues using fine-tuned T5",
    version="1.0"
)

# ---------------------------------------------------
# Model Loading
# ---------------------------------------------------

MODEL_PATH = "./model"   # Make sure your folder name is 'model'

tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

print(f"Model loaded successfully on {device}")

# ---------------------------------------------------
# Templates & Static Files
# ---------------------------------------------------

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------------------------------
# Request Schema (For API usage)
# ---------------------------------------------------

class DialogueInput(BaseModel):
    dialogue: str

# ---------------------------------------------------
# Utility Functions
# ---------------------------------------------------

def clean_text(text: str) -> str:
    text = re.sub(r'\r\n', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'<.*?>', '', text)
    return text.strip().lower()

def summarize_dialogue(dialogue: str) -> str:
    dialogue = clean_text(dialogue)

    # 🔥 T5 requires prefix
    input_text = "summarize: " + dialogue

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=80,
            num_beams=4,
            length_penalty=1.0,
            early_stopping=True
        )

    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary

# ---------------------------------------------------
# Web Routes
# ---------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "summary": None}
    )

@app.post("/summarize/", response_class=HTMLResponse)
async def summarize_form(request: Request, dialogue: str = Form(...)):
    summary = summarize_dialogue(dialogue)
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "summary": summary
        }
    )

# ---------------------------------------------------
# API Route (For Postman / frontend apps)
# ---------------------------------------------------

@app.post("/api/summarize", response_class=JSONResponse)
async def summarize_api(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

