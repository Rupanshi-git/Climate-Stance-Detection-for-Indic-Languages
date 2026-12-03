import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class XLMRStancePredictor:

    def __init__(self, model_path):

        self.model_path = Path(model_path)

        if not (self.model_path / "model.safetensors").exists():
            raise FileNotFoundError(
                "Trained model weights are missing. "
                "Use the complete XLMR_Trained_Model folder."
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        with open(
            self.model_path / "label_mapping.json",
            encoding="utf-8"
        ) as f:
            mapping = json.load(f)

        self.id2label = {
            int(k): v
            for k, v in mapping["id2label"].items()
        }

        with open(
            self.model_path / "inference_config.json",
            encoding="utf-8"
        ) as f:
            config = json.load(f)

        self.max_length = config["max_length"]

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(self.model_path)
            .to(self.device)
        )

        self.model.eval()

    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self.max_length
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits, dim=-1
            )

            confidence, prediction = torch.max(
                probabilities, dim=-1
            )

        return {
            "text": text,
            "stance": self.id2label[prediction.item()],
            "confidence": round(confidence.item(), 4)
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="XLM-R Climate Stance Detection"
    )

    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to the complete trained model folder"
    )

    parser.add_argument(
        "--text",
        required=True,
        help="Hindi or Bengali input text"
    )

    args = parser.parse_args()

    predictor = XLMRStancePredictor(args.model_path)

    result = predictor.predict(args.text)

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=4
    ))
