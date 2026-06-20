from google import genai
from dotenv import load_dotenv
from pydantic import BaseModel
import os, json, sys
import PyPDF2

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# --- Pydantic Schema (same as before) ---
class ActionItem(BaseModel):
    owner: str
    task: str
    deadline: str

class MeetingSummary(BaseModel):
    summary: str
    decisions: list[str]
    action_items: list[ActionItem]
    unresolved: list[str]

# --- File Reader ---
def read_transcript(filepath: str) -> str:
    """Reads .txt or .pdf files and returns text content."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    if filepath.endswith(".txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    elif filepath.endswith(".pdf"):
        text = ""
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text()
        return text

    else:
        raise ValueError("Only .txt and .pdf files are supported.")

# --- Summariser Function ---
def summarise(transcript: str) -> MeetingSummary:
    prompt = f"""
You are an expert meeting assistant. Analyse this meeting transcript and extract structured information.

Transcript:
{transcript}

Respond ONLY with a valid JSON object matching this exact structure:
{{
    "summary": "2-3 line summary here",
    "decisions": ["decision 1", "decision 2"],
    "action_items": [
        {{"owner": "Person Name", "task": "what they need to do", "deadline": "by when"}}
    ],
    "unresolved": ["thing discussed but not decided"]
}}

No extra text, no markdown, just the JSON object.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    raw = response.text.strip().removeprefix("```json").removesuffix("```").strip()
    data = json.loads(raw)
    return MeetingSummary(**data)

# --- Main ---
def main():
    # Accept file path as argument, or use a default test
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        print(f"📂 Reading file: {filepath}\n")
        transcript = read_transcript(filepath)
    else:
        # Default hardcoded transcript for testing
        transcript = """
        ok so uh john said we need to finalize the landing page by friday
        sarah mentioned the API is still broken and needs fixing before launch
        we decided to push the mobile version to next sprint
        rahul will handle the database migration by wednesday
        also we talked about hiring someone for devops but no decision yet
        meeting ended at 3pm
        """
        print("📝 Using default test transcript\n")

    meeting = summarise(transcript)

    print("📋 SUMMARY:")
    print(meeting.summary)

    print("\n✅ DECISIONS:")
    for d in meeting.decisions:
        print(f"  • {d}")

    print("\n📌 ACTION ITEMS:")
    for item in meeting.action_items:
        print(f"  • {item.owner}: {item.task} → {item.deadline}")

    print("\n❓ UNRESOLVED:")
    for u in meeting.unresolved:
        print(f"  • {u}")

if __name__ == "__main__":
    main()