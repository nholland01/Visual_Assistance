from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from transformers import logging

logging.set_verbosity_error()  # only show real errors

# default: Load the model on the available device(s)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
)

processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")

messages = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": (
                    "You are a text extraction engine. "
                    "Only output the exact text seen in the image. "
                    "Do not explain your reasoning, and do not preface with any phrases. "
                    "Output just the raw text content."
                ),
            }
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "images/10.jpg"},
        ],
    },
]

# Tokenize input
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True
)
inputs = inputs.to(model.device)

# Inference with deterministic decoding
generated_ids = model.generate(
    **inputs,
    max_new_tokens=512,
    do_sample=False,     # disables randomness
)

# Strip the input tokens
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]

# Decode
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text[0].strip())