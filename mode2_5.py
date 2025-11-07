from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from transformers import logging

from googleTTS import speak_text
from resource_manager import register_model
from appstate import state

def describe_scene(frame):
    """Mode 2.5: Describe Scene"""

    logging.set_verbosity_error()  # only show real errors

    # default: Load the model on the available device(s)
    qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
    )

    register_model("midas", qwen_model)

    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")

    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are a description engine helping a visually impaired person realize the objects and features around them. "
                        "Output relevant details of the surroundings without using color in your description. "
                        "Describe the scene in as few words as possible while remaining concise and describing major details. "
                        "Under no circumstances should you include the color of an object in your description."
                    ),
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": frame},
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
    inputs = inputs.to(qwen_model.device)

    # Inference with deterministic decoding
    generated_ids = qwen_model.generate(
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
    speak_text(output_text[0].strip())

    return None