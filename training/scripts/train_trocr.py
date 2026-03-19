"""
Fine-tune TrOCR on the IAM Handwriting Dataset.

Why fine-tune?
  The pretrained TrOCR model was trained on broad handwriting data.
  Fine-tuning on domain-specific data (your form style, language, writing)
  typically improves CER from ~12% to ~4-6% on target forms.

Dataset: IAM Handwriting Database
  Download: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
  Structure after download:
    data/raw/iam/
      words/          ← per-word images (best for TrOCR word-level model)
      lines/          ← full line images
      ascii/
        words.txt     ← ground truth transcriptions

  HuggingFace also hosts it: dataset = load_dataset("Teklia/IAM-line")

Training strategy:
  1. Start from microsoft/trocr-base-handwritten (already pretrained on IAM)
  2. Fine-tune for 20 epochs with lr=5e-5, warmup=500 steps
  3. Evaluate on CER (Character Error Rate) every 500 steps
  4. Save best checkpoint by val_CER
  5. Expected outcome: ~4-8% CER on your test split

Hardware:
  • GPU recommended (NVIDIA 8GB+)
  • CPU possible but very slow (expect 10h+ per epoch)
  • Colab T4 GPU: ~45 min per epoch on IAM words subset
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    EarlyStoppingCallback,
)
from datasets import load_dataset
import evaluate
from loguru import logger


# ════════════════════════════════════════════════════════════════
# Dataset class
# ════════════════════════════════════════════════════════════════

class IAMWordsDataset(Dataset):
    """
    IAM Handwriting Dataset — word images with transcriptions.

    Each sample:
        image  → PIL Image (word crop)
        label  → ground truth string (e.g., "hello")

    The TrOCR processor handles:
        image → ViT pixel_values (384×384 normalized)
        label → token IDs (using RoBERTa tokenizer)
    """

    def __init__(self, hf_split, processor: TrOCRProcessor, max_length: int = 64):
        self.data      = hf_split
        self.processor = processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.data[idx]
        image  = sample["image"].convert("RGB")
        text   = sample["text"]

        # Encode image
        pixel_values = self.processor(
            images=image, return_tensors="pt"
        ).pixel_values.squeeze(0)

        # Encode label
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        # Replace padding token id with -100 (ignored in loss)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {"pixel_values": pixel_values, "labels": labels}


# ════════════════════════════════════════════════════════════════
# Metric computation
# ════════════════════════════════════════════════════════════════

def build_compute_metrics(processor: TrOCRProcessor):
    """
    Returns a compute_metrics function for the Trainer.

    Metrics:
        CER (Character Error Rate):  standard OCR metric
            CER = (substitutions + deletions + insertions) / total_chars
            Lower is better. Target: < 0.08 (8%) for decent model.

        WER (Word Error Rate):  word-level equivalent
            Usually 2–3× higher than CER.
    """
    cer_metric = evaluate.load("cer")
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred) -> Dict[str, float]:
        pred_ids   = pred.predictions
        label_ids  = pred.label_ids

        # Replace -100 with pad token for decoding
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str  = processor.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

        cer = cer_metric.compute(predictions=pred_str, references=label_str)
        wer = wer_metric.compute(predictions=pred_str, references=label_str)

        return {"cer": cer, "wer": wer}

    return compute_metrics


# ════════════════════════════════════════════════════════════════
# Training script
# ════════════════════════════════════════════════════════════════

def train(
    checkpoint: str = "microsoft/trocr-base-handwritten",
    output_dir: str = "training/checkpoints/trocr-finetuned",
    num_epochs: int = 20,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    fp16: bool = True,
):
    logger.info("=" * 60)
    logger.info("TrOCR Fine-tuning on IAM Handwriting Dataset")
    logger.info("=" * 60)

    # ── Load dataset from HuggingFace ──
    logger.info("Loading IAM dataset from HuggingFace...")
    # HuggingFace IAM line-level dataset
    # For word-level: try 'Teklia/IAM-line' or the full IAM dataset
    dataset = load_dataset("Teklia/IAM-line", trust_remote_code=True)
    train_ds = dataset["train"]
    val_ds   = dataset["validation"]
    test_ds  = dataset["test"]

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # ── Load processor and model ──
    logger.info(f"Loading TrOCR from {checkpoint}")
    processor = TrOCRProcessor.from_pretrained(checkpoint)
    model     = VisionEncoderDecoderModel.from_pretrained(checkpoint)

    # ── Configure decoder generation settings ──
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id           = processor.tokenizer.pad_token_id
    model.config.vocab_size             = model.config.decoder.vocab_size
    model.config.eos_token_id           = processor.tokenizer.sep_token_id
    model.config.max_length             = 64
    model.config.early_stopping         = True
    model.config.no_repeat_ngram_size   = 3
    model.config.length_penalty         = 2.0
    model.config.num_beams              = 4

    # ── Wrap in Dataset objects ──
    train_dataset = IAMWordsDataset(train_ds, processor)
    val_dataset   = IAMWordsDataset(val_ds,   processor)
    test_dataset  = IAMWordsDataset(test_ds,  processor)

    # ── Training arguments ──
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=500,
        fp16=fp16 and torch.cuda.is_available(),
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=64,
        logging_dir=f"{output_dir}/logs",
        logging_steps=100,
        dataloader_num_workers=2,
        report_to="none",   # set to "wandb" for experiment tracking
    )

    compute_metrics = build_compute_metrics(processor)

    # ── Trainer ──
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=processor.feature_extractor,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # ── Train ──
    logger.info("Starting training...")
    trainer.train()

    # ── Final evaluation on test set ──
    logger.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    logger.info(f"Test CER: {test_results.get('eval_cer', 'N/A'):.4f}")
    logger.info(f"Test WER: {test_results.get('eval_wer', 'N/A'):.4f}")

    # ── Save final model ──
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")

    return test_results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",   default="microsoft/trocr-base-handwritten")
    p.add_argument("--output_dir",   default="training/checkpoints/trocr-finetuned")
    p.add_argument("--epochs",       type=int, default=20)
    p.add_argument("--batch_size",   type=int, default=8)
    p.add_argument("--lr",           type=float, default=5e-5)
    p.add_argument("--no_fp16",      action="store_true")
    args = p.parse_args()

    train(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        fp16=not args.no_fp16,
    )
