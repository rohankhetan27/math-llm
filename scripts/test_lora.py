import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LORA_DIR = "lora/math-lora-v1"


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    # Attach LoRA adapters
    # comment line below to disable PEFT
    model = PeftModel.from_pretrained(model, LORA_DIR)

    model.to(device)
    model.eval()

    prompt = "### Problem:\n" "Solve: 3x + 5 = 20\n\n" "### Solution:\n"

    inputs = tok(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=150, do_sample=False)

    print(tok.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
