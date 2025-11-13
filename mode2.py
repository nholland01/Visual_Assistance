import time
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from transformers import logging

from googleTTS import speak_text
from resource_manager import register_model
from appstate import state, wait_for_m_with_live_feed, reset_mode_state
from intermediary_frames import generate_processing_frame


def reading_mode(cap, initial_command):
    """Mode 2: Reading Mode - Extract text from image"""
    
    from resource_manager import is_shutting_down
    
    print("\nEntered Reading Mode")
    speak_text("Entered Reading Mode")
    
    logging.set_verbosity_error()  # only show real errors

    # Load model once for the entire mode session
    print("Loading reading model...")
    
    start_time = time.perf_counter()

    qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-2B-Instruct", dtype="auto", device_map="auto"
    )

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"\nTime to load Qwen for Reading Mode: {elapsed_time:.4f} seconds\n")

    register_model("qwen_reading", qwen_model)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")

    try:
        while not state.cancel_mode.is_set() and not is_shutting_down():
            # Wait for 'm' press with live camera feed
            prompt = "Press 'm' to read text from camera, or 'c' to exit mode"
            wait_for_m_with_live_feed(cap, "2", prompt)
            
            # check if mode was canceled with c or program was exited while waiting for m
            if state.cancel_mode.is_set() or state.stop_requested():
                break

            # Show processing indicator
            frame = generate_processing_frame(cap)
            
            print("Processing text from image...")
            speak_text("Processing text from image")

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
                                "If there isn't any text in the image, respond with 'No text found in image'. "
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

            start_time = time.perf_counter()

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
                do_sample=False,
            )

            # Strip the input tokens
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            # Decode
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            
            result = output_text[0].strip()
            
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            print(f"\nInference time for Qwen in Reading Mode: {elapsed_time:.4f} seconds\n")
            
            print(result)
            speak_text(result)
            
            if is_shutting_down():
                return
    
    finally:
        # Clean up model
        del qwen_model
        del processor
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        reset_mode_state()
        if not is_shutting_down():
            print("Exited Reading Mode")
            speak_text("Exited Reading Mode")