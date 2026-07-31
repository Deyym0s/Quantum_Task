import argparse
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification


class MountainNERPredictor:
    def __init__(self, model_path: str):
        """
        Initializes the NER pipeline from saved model weights.
        """
        print(f"Loading model from '{model_path}'...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)

        self.nlp_pipeline = pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple"
        )

    def predict(self, text: str) -> list[dict]:
        """
        Runs the pipeline on raw text and returns the detected mountain entities.
        """
        raw_results = self.nlp_pipeline(text)

        extracted_mountains = []
        for entity in raw_results:
            tag = str(entity.get('entity_group', '')).upper()

            # Accept MOUNTAIN / B-MOUNTAIN / I-MOUNTAIN tags, or generic LABEL_1/LABEL_2
            if tag != 'O' and ('MOUNTAIN' in tag or 'LABEL' in tag):
                extracted_mountains.append({
                    "mountain_name": entity['word'].strip(),
                    "confidence": round(float(entity['score']), 4),
                    "start_char": entity['start'],
                    "end_char": entity['end'],
                    "detected_tag": tag
                })

        return extracted_mountains


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference script for Mountain NER")
    parser.add_argument("--text", type=str, required=True, help="Text to analyze")
    parser.add_argument("--model_path", type=str, default="models/mountain-ner-model-final", help="Path to saved model")

    args = parser.parse_args()

    predictor = MountainNERPredictor(model_path=args.model_path)
    results = predictor.predict(args.text)

    print("\n--- Analysis result ---")
    print(f"Input text: {args.text}")
    if results:
        print("Detected mountains:")
        for res in results:
            print(f"  * {res['mountain_name']} (confidence: {res['confidence']:.2%})")
    else:
        print("Detected mountains: none found.")
