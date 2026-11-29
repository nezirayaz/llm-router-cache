import os
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env file
load_dotenv()

# Initialize the Gemini client (automatically reads GEMINI_API_KEY)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Map our router's decisions to actual models
MODEL_MAP = {
    "small": "gemini-3.5-flash-lite",
    "large": "gemini-2.5-flash"
}




def generate_response(query: str, model_tier: str) -> str:
    """
    Sends the query to the selected model tier ('small' or 'large')
    and returns the text response.
    """
    model_name = MODEL_MAP.get(model_tier, "gemini-2.5-flash")
    
    response = client.models.generate_content(
        model=model_name,
        contents=query
    )
    return response.text

def get_embedding(text: str) -> list[float]:
    """
    Converts a text string into a numerical vector (embedding).
    """
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return response.embeddings[0].values
