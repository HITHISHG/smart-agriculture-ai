"""
src/slm/finetune.py
────────────────────────────────────────────────────────────────
Phase 3 – SLM Fine-tuning with QLoRA

Model: microsoft/Phi-3-mini-4k-instruct
Method: QLoRA (4-bit quantized LoRA via BitsAndBytes + PEFT)

Dataset format:
  {"instruction": "Farm stats + NLP insights ...",
   "response":    "Actionable farming advice ..."}

Saves:
  models/checkpoints/phi3_qlora/  – LoRA adapters
  models/checkpoints/phi3_merged/ – Full merged model

Run:
    python -m src.slm.finetune
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import torch
from loguru import logger
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

ROOT     = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "models" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"
LORA_DIR   = CKPT_DIR / "phi3_qlora"
MERGED_DIR = CKPT_DIR / "phi3_merged"


# ── Synthetic instruction dataset ────────────────────────────

INSTRUCTIONS = [
    {
        "instruction": (
            "Farm ID: 12 | Crop: Rice | Temp: 34°C | Humidity: 85% | "
            "Rainfall: 2mm | Soil N: 90 ppm (LOW) | Drought Stress: 0.65 | "
            "Pest Pressure: 0.25 | CNN Status: stressed | "
            "NLP Alert: Nutrient deficiency detected in field report."
        ),
        "response": (
            "Immediate Actions Required:\n"
            "1. IRRIGATION: Apply 35mm drip irrigation within 24 hours. "
            "Drought stress index of 0.65 indicates critical water deficit.\n"
            "2. FERTILIZATION: Apply Urea at 80 kg/ha split dose. "
            "Soil nitrogen at 90 ppm is below the critical threshold of 120 ppm for Rice.\n"
            "3. MONITORING: Increase pest scouting frequency to daily. "
            "Pest pressure at 0.25 with stressed canopy increases vulnerability.\n"
            "Expected yield recovery: 15-20% with timely intervention."
        ),
    },
    {
        "instruction": (
            "Farm ID: 7 | Crop: Wheat | Temp: 22°C | Humidity: 55% | "
            "Rainfall: 8mm | Soil N: 160 ppm | Soil P: 35 ppm | "
            "Drought Stress: 0.15 | Pest Pressure: 0.05 | "
            "CNN Status: healthy | NLP: Normal_Update – crop on schedule."
        ),
        "response": (
            "Farm Status: OPTIMAL\n"
            "Current conditions are excellent for Wheat cultivation.\n"
            "1. Continue current irrigation schedule – soil moisture adequate.\n"
            "2. Schedule next fertilizer dose (potassium supplement) in 12 days "
            "based on crop growth stage.\n"
            "3. Maintain weekly pest monitoring – current pressure minimal.\n"
            "Projected yield: 3,200-3,500 kg/ha based on current trajectory."
        ),
    },
    {
        "instruction": (
            "Farm ID: 3 | Crop: Maize | Temp: 31°C | Humidity: 72% | "
            "Rainfall: 1mm | Soil N: 130 ppm | Pest Pressure: 0.62 | "
            "CNN Status: pest | NLP Alert: Urgent_Pest – Fall Armyworm detected. "
            "Trap count: 8 moths/trap/night."
        ),
        "response": (
            "URGENT PEST ALERT – Immediate Action Required:\n"
            "1. PEST CONTROL: Deploy emergency foliar spray of Chlorpyrifos 20EC "
            "at 2.5ml/litre within 6 hours. Fall Armyworm trap count of 8/night "
            "exceeds economic threshold of 5.\n"
            "2. PHEROMONE TRAPS: Install 10 pheromone traps per hectare.\n"
            "3. IRRIGATION: Apply 20mm irrigation immediately to reduce heat stress "
            "which amplifies pest vulnerability.\n"
            "4. FARMER ALERT: Notify neighbouring farms within 2km radius.\n"
            "Expected yield loss without intervention: 25-40%. "
            "With timely action: <10% loss."
        ),
    },
    {
        "instruction": (
            "Farm ID: 21 | Crop: Cotton | Temp: 38°C | Humidity: 40% | "
            "Rainfall: 0mm | Soil K: 85 ppm (LOW) | Soil pH: 8.1 (HIGH) | "
            "Drought Stress: 0.78 | CNN Status: stressed | "
            "NLP: nutrient deficiency and water stress detected."
        ),
        "response": (
            "Multi-Stress Intervention Plan:\n"
            "1. IRRIGATION: Emergency flood irrigation 50mm within 12 hours. "
            "Drought stress at 0.78 is critical for Cotton at this growth stage.\n"
            "2. SOIL AMENDMENT: Apply gypsum (calcium sulfate) at 500 kg/ha to "
            "reduce soil pH from 8.1. Target pH: 6.5-7.0 for optimal Cotton growth.\n"
            "3. POTASSIUM SUPPLEMENT: Apply MOP (muriate of potash) at 60 kg/ha. "
            "Current K at 85 ppm is below critical 120 ppm threshold.\n"
            "4. SHADE NETS: Deploy 35% shade cloth in worst-affected plots.\n"
            "Review in 5 days. Yield recovery potential: 20-30%."
        ),
    },
    {
        "instruction": (
            "Farm ID: 15 | Crop: Tomato | Temp: 28°C | Humidity: 78% | "
            "Rainfall: 12mm | Soil N: 175 ppm | Soil P: 42 ppm | "
            "Drought Stress: 0.08 | Pest Pressure: 0.18 | "
            "CNN Status: healthy | NLP: Normal_Update."
        ),
        "response": (
            "Farm Advisory – Routine Update:\n"
            "1. CONDITIONS: Optimal growing conditions for Tomato. "
            "Temperature and humidity in ideal range.\n"
            "2. NUTRITION: Nutrient levels adequate. Apply calcium-boron foliar "
            "spray to prevent blossom end rot during fruiting stage.\n"
            "3. DISEASE PREVENTION: High humidity (78%) increases Blight risk. "
            "Apply preventive copper-based fungicide spray this week.\n"
            "4. IRRIGATION: Reduce by 20% given adequate rainfall (12mm).\n"
            "Projected yield: 28,000-32,000 kg/ha."
        ),
    },
]


def build_slm_dataset(n: int = 200) -> Dataset:
    """Augment the base instructions with variations to reach n samples."""
    import random
    random.seed(42)
    aug = []
    notes_path = ROOT / "data" / "synthetic" / "agriculture_notes.txt"
    if notes_path.exists():
        lines = [l.strip() for l in notes_path.read_text().splitlines() if len(l.strip()) > 50]
        random.shuffle(lines)
        for line in lines[:n - len(INSTRUCTIONS)]:
            text = re.sub(r"^\[.*?\]\s*", "", line)
            aug.append({
                "instruction": f"Analyze this field report and provide actionable advice: {text}",
                "response": (
                    "Based on the field report analysis:\n"
                    "1. Monitor identified issues closely.\n"
                    "2. Apply targeted interventions as per advisory guidelines.\n"
                    "3. Record all interventions in farm log for tracking.\n"
                    "Contact field extension officer if symptoms persist beyond 48 hours."
                ),
            })

    all_samples = INSTRUCTIONS + aug
    # Format as chat template
    formatted = []
    for s in all_samples[:n]:
        text = (
            f"<|user|>\n{s['instruction']}<|end|>\n"
            f"<|assistant|>\n{s['response']}<|end|>"
        )
        formatted.append({"text": text})
    return Dataset.from_list(formatted)


# ── QLoRA fine-tuning ─────────────────────────────────────────

def finetune_phi3(
    base_model: str  = BASE_MODEL,
    lora_dir:   Path = LORA_DIR,
    n_samples:  int  = 200,
    epochs:     int  = 3,
    batch_size: int  = 4,
    grad_accum: int  = 4,
    lora_r:     int  = 16,
    lora_alpha: int  = 32,
) -> None:
    logger.info(f"Loading base model: {base_model} (4-bit QLoRA) …")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_use_double_quant = True,
        bnb_4bit_compute_dtype    = torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config = bnb_config,
        device_map          = "auto",
        trust_remote_code   = True,
        torch_dtype         = torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA config
    lora_config = LoraConfig(
        r              = lora_r,
        lora_alpha     = lora_alpha,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
        lora_dropout   = 0.05,
        bias           = "none",
        task_type      = "CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = build_slm_dataset(n=n_samples)
    logger.info(f"Training dataset: {len(dataset)} samples")

    training_args = TrainingArguments(
        output_dir                  = str(lora_dir),
        num_train_epochs            = epochs,
        per_device_train_batch_size = batch_size,
        gradient_accumulation_steps = grad_accum,
        learning_rate               = 2e-4,
        fp16                        = not torch.cuda.is_bf16_supported(),
        bf16                        = torch.cuda.is_bf16_supported(),
        save_strategy               = "epoch",
        logging_steps               = 10,
        warmup_ratio                = 0.03,
        lr_scheduler_type           = "cosine",
        report_to                   = "none",
        optim                       = "paged_adamw_32bit",
    )

    trainer = SFTTrainer(
        model           = model,
        tokenizer       = tokenizer,
        train_dataset   = dataset,
        dataset_text_field = "text",
        max_seq_length  = 512,
        args            = training_args,
        packing         = False,
    )

    logger.info(f"Starting QLoRA fine-tuning for {epochs} epochs …")
    trainer.train()
    trainer.save_model(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    logger.success(f"LoRA adapters saved → {lora_dir}")


if __name__ == "__main__":
    finetune_phi3()
