import os
import json
import re
from pathlib import Path
from dotenv import load_dotenv
from rich import print
from pydantic import BaseModel, Field
from groq import Groq

load_dotenv(override=True)

MODEL_NAME = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file!")

# Pydantic Schemas for validation
class Resume(BaseModel):
    name: str = Field(description="Full name of the candidate")
    email: str = Field(description="Email of the candidate")
    years_experience: str = Field(description="Years of experience mentioned in the resume")
    skills: list[str] = Field(description="List of skills mentioned in the resume")

class CandidateList(BaseModel):
    candidates: list[Resume] = Field(description="List of all extracted candidate resumes")

# Locate resume_data.txt safely
CURRENT_DIR = Path(__file__).parent
DATA_FILE = CURRENT_DIR / "data" / "resume_data.txt"

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Resume data file not found at: {DATA_FILE}")

resume_text = DATA_FILE.read_text(encoding="utf-8")

# Initialize official Groq client (Zero external C++ DLL dependencies)
client = Groq(api_key=GROQ_API_KEY)

def extract_structured_resumes(text: str) -> CandidateList:
    # Get JSON schema from Pydantic
    schema_json = json.dumps(CandidateList.model_json_schema(), indent=2)
    
    prompt = f"""You are an expert HR data extraction AI.
Extract all candidates from the given resumes into a valid JSON object matching this schema:
{schema_json}

Return ONLY the raw JSON object. Do not include markdown code blocks or extra text.

Resume Data:
{text}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a JSON-only extraction engine."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0
    )

    raw_output = response.choices[0].message.content.strip()
    
    # Strip markdown if present
    cleaned = re.sub(r"^```json\s*", "", raw_output)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    
    # Parse into Pydantic model (Full type validation)
    parsed_json = json.loads(cleaned)
    return CandidateList.model_validate(parsed_json)

def main():
    print("[bold cyan]Extracting structured data using pure-Python Groq client...[/bold cyan]\n")
    
    try:
        data = extract_structured_resumes(resume_text)
        
        print(f"[bold green]✅ Extracted {len(data.candidates)} candidates successfully![/bold green]\n")
        for idx, candidate in enumerate(data.candidates, 1):
            print(f"[bold yellow]Candidate {idx}:[/bold yellow]")
            print(f"  [bold]Name:[/bold] {candidate.name}")
            print(f"  [bold]Email:[/bold] {candidate.email}")
            print(f"  [bold]Experience:[/bold] {candidate.years_experience}")
            print(f"  [bold]Skills:[/bold] {', '.join(candidate.skills)}")
            print()
            
    except Exception as e:
        print(f"[bold red]Extraction failed:[/bold red] {e}")

if __name__ == "__main__":
    main()
