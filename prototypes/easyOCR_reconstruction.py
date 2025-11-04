# =============================
#  OCR → LLM Reconstruction
#  Improved (EasyOCR + Qwen 2.5)
# =============================

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import easyocr
import torch
import cv2
import numpy as np

# -----------------------------
# Step 1 — Preprocess image for better OCR
# -----------------------------
img_path = "images/7.jpg"
img = cv2.imread(img_path)

# comment out if image processing needed
preprocessed = img_path

# Convert to grayscale
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply adaptive threshold for better contrast
# gray = cv2.adaptiveThreshold(
#     gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 11
# )

# Slight sharpening
# kernel = np.array([[0, -1, 0],
#                    [-1, 5, -1],
#                    [0, -1, 0]])
# gray = cv2.filter2D(gray, -1, kernel)

# Save temporary processed image
# cv2.imwrite("images/preprocessed.jpg", gray)

# preprocessed = "images/preprocessed.jpg"

# -----------------------------
# Step 2 — Run OCR
# -----------------------------
reader = easyocr.Reader(['en'])
results = reader.readtext(
    preprocessed,
    detail=0,
    paragraph=True,
    contrast_ths=0.5,
    adjust_contrast=0.7
)

raw_text = " ".join(results)
print("OCR output:")
print(raw_text)
print("\n---\n")

# -----------------------------
# Step 3 — Load LLM
# -----------------------------
model_name = "Qwen/Qwen2.5-1.5B-Instruct"
# model_name = "microsoft/Phi-3-mini-4k-instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

# -----------------------------
# Step 4 — Reconstruct Text
# -----------------------------
reconstruction_prompt = f"""
You are reconstructing a line of text from a noisy OCR scan.
Do NOT invent new text or add extra words. Only fix obvious OCR errors and
preserve the original meaning and capitalization. The output should only consist
of the extracted text from the OCR model, do not add any additional text. Do not elaborate
past the reconstruction.

Original OCR text:
\"{raw_text}\"

Clean corrected version:
"""

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=250,
    temperature=0.2,
    top_p=0.9,
)

result = pipe(reconstruction_prompt)[0]["generated_text"]

# Trim prompt echo if present
if "Clean corrected version:" in result:
    result = result.split("Clean corrected version:")[-1].strip()

newline_index = result.find('\n')

# Check if a newline character was found
if newline_index != -1:
    # Slice the string to keep everything before the newline
    trimmed_string = result[:newline_index]
else:
    # If no newline is found, the original string is kept
    trimmed_string = result

print("LLM Output:")
print(trimmed_string)
