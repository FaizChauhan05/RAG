import os

from dotenv import load_dotenv
from google import genai
from retriever import search

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("Missing API_KEY - set it in .env or environment.")
   
client = genai.Client()   
 
SYSTEM_PROMPT = """You are a research paper assistant.
Answer the user's question using ONLY the retrieved paper text and metadata provided.
Structure every response like this:
1. Direct answer (2-3 sentences).
2. Citations: list the exact filename and page number for each fact you used.
If the answer isn't in the provided text, say "I don't know based on the provided papers." """

previous_id = None #keep track of the convo

while True:
    query = input("\nYou: ")
    if query.lower() in ("exit", "quit"):
        break
        
    hits = search(query, top_k = 5)
    
    prompt = f"User question: {query}\n\nRetrieved chunks and metadata: \n{hits}"
    
    interaction = client.interactions.create(
        model = "gemini-3.5-flash-lite",
        system_instruction = SYSTEM_PROMPT,
        input = prompt,
        previous_interaction_id = previous_id,
    )
    
    previous_id = interaction.id
    
    print(f"\nAI:\n{interaction.output_text}")     