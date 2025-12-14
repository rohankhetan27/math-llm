import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # good starter
DATA_PATH = "data/math.jsonl"
OUT_DIR = "lora/math-lora-v1"


def format_example(ex):
    # Simple instruction format
    prompt = f"### Problem:\n{ex['instruction']}\n\n### Solution:\n"
    text = prompt + ex["answer"] + "\n"
    return {"text": text}


def main():
    # Load dataset
    ds = load_dataset("json", data_files=DATA_PATH, split="train").map(format_example)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=512)

    ds_tok = ds.map(tokenize, batched=True, remove_columns=ds.column_names)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    # LoRA adapters
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],  # common safe targets
    )
    model = get_peft_model(model, lora)

    args = TrainingArguments(
        output_dir="logs/run-v1",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=5,
        learning_rate=1e-4,
        logging_strategy="epoch",
        save_steps=50,
        save_total_limit=2,
        fp16=False,
        report_to=[],
    )

    collator = DataCollatorForLanguageModeling(tok, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_tok,
        data_collator=collator,
    )

    trainer.train()

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"Saved LoRA adapters to: {OUT_DIR}")


if __name__ == "__main__":
    main()
