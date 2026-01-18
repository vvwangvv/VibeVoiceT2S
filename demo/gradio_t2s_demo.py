import time
from functools import partial

import gradio as gr
import torch
from transformers.utils import logging

from vibevoice.modular.lora_loading import load_lora_assets
from vibevoice.modular.modeling_vibevoice_inference import (
    VibeVoiceForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

logging.set_verbosity_info()
logger = logging.get_logger(__name__)


# Load the processor and model once
def load_model(model_path="vibevoice/VibeVoice-1.5B", load_dtype=torch.bfloat16, attn_impl="flash_attention_2"):
    processor = VibeVoiceProcessor.from_pretrained(model_path)

    try:
        model = VibeVoiceForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=load_dtype,
            device_map="cuda",
            attn_implementation=attn_impl,
        )
    except Exception as e:
        if attn_impl == "flash_attention_2":
            print(
                "Error loading the model. Trying to use SDPA. However, note that only flash_attention_2 has been fully tested, and using SDPA may result in lower audio quality."
            )
            model = VibeVoiceForConditionalGenerationInference.from_pretrained(
                model_path,
                torch_dtype=load_dtype,
                device_map="cuda",
                attn_implementation="sdpa",
            )
        else:
            raise e
    return processor, model


# Function to process inputs and run model inference
def generate_audio(processor, model, age, gender, voice_conditions, text_input, cfg_scale=1.3):
    voice_desc = f"age:{age}\ngender:{gender}\nvoice_condition:{','.join(voice_conditions)}\n"

    model.eval()
    model.set_ddpm_inference_steps(num_steps=10)

    inputs = processor(
        text=text_input,
        speaker_desc=voice_desc,
        task="generation",
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=None,
        cfg_scale=cfg_scale,
        tokenizer=processor.tokenizer,
        generation_config={"do_sample": False},
        verbose=True,
        is_prefill=True,
    )

    # Calculate audio duration and additional metrics
    sample_rate = 24000
    output_audio = outputs.speech_outputs[0]
    output_audio = (output_audio.float().cpu().numpy() * 32768).astype("int16").squeeze()
    return sample_rate, output_audio


voice_conditions_labels = [
    "温柔",
    "成熟",
    "清脆",
    "沙哑",
    "低沉",
    "甜美",
    "激昂",
    "尖锐",
    "粗犷",
    "轻盈",
    "高亢",
    "深沉",
    "柔和",
    "空灵",
    "明亮",
    "干涩",
    "圆润",
    "清晰",
    "厚重",
    "平淡",
    "尖细",
    "浑厚",
    "圆滑",
    "嘶哑",
    "颤抖",
    "轻柔",
    "单调",
    "沉稳",
    "急促",
    "活泼",
    "强硬",
    "婉转",
    "疲惫",
]


# Gradio interface setup
def create_gradio_interface(model_path="vibevoice/VibeVoice-1.5B"):
    processor, model = load_model(model_path)  # Load model once here
    generate_audio_partial = partial(generate_audio, processor, model)
    # processor, model = None, None
    with gr.Blocks() as demo:
        with gr.Row():
            with gr.Column():
                age = gr.Number(label="Age", value=50, minimum=0)
                gender = gr.Radio(["男", "女"], label="Gender", value="男")
                voice_conditions = gr.CheckboxGroup(
                    voice_conditions_labels, label="Voice Conditions", value=[voice_conditions_labels[0]]
                )
                text_input = gr.Textbox(label="Input Text", value="肉包子真好吃，哥哥，你也吃", lines=3)
                cfg_scale = gr.Slider(0.5, 2.0, value=1.3, step=0.1, label="CFG Scale")

        with gr.Row():
            output_audio = gr.Audio(label="Generated Audio", type="filepath")

        # Define the generation process when the button is clicked
        generate_button = gr.Button("Generate Audio")
        generate_button.click(
            generate_audio_partial,
            inputs=[
                age,
                gender,
                voice_conditions,
                text_input,
                cfg_scale,
            ],
            outputs=[output_audio],
        )

    return demo


# Run the Gradio app
if __name__ == "__main__":
    import sys

    model_path = sys.argv[1]
    server_root = sys.argv[2]
    app = create_gradio_interface(model_path)
    app.launch(share=True, root_path=server_root, server_port=9001, server_name="[::]")
