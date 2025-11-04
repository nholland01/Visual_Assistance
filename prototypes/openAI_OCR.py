from openai import OpenAI
import base64
import os
from dotenv import load_dotenv

# Load the .env file from the parent directory
load_dotenv(dotenv_path=os.path.join("..", ".env"))

# Initialize the OpenAI client (reads key from environment)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Read local image and encode to base64
with open("images/10.jpg", "rb") as f:
    image_bytes = f.read()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

# Send OCR request
response = client.responses.create(
    model="gpt-4o-mini",  # or "gpt-4.1" for better result
    input=[
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Extract all text from this image:"},
                {"type": "input_image", "image_url": f"data:image/png;base64,{image_b64}"}
            ]
        }
    ]
)

# Print the extracted text
print(response.output_text)
