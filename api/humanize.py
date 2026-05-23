import json
import os
from typing import Any, Dict

import nltk
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, pipeline

# Download punkt tokenizer data (idempotent)
try:
    nltk.download('punkt')
except Exception:
    # In serverless environments this may fail due to networking restrictions.
    # The function will still attempt to run; sentence splitting may fail if punkt isn't available.
    pass


MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"

# Cache model across invocations in the same serverless container.
_paraphraser = None


def _load_paraphraser():
    global _paraphraser
    if _paraphraser is not None:
        return _paraphraser

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    _paraphraser = pipeline(
        "text2text-generation",
        model=MODEL_NAME,
        tokenizer=tokenizer,
    )
    return _paraphraser


def humanize_text(text: str) -> str:
    paraphraser = _load_paraphraser()

    sentences = sent_tokenize(text)
    humanized_sentences = []

    for i, sentence in enumerate(sentences):
        # BURSTINESS LOGIC: rewrite every 2nd sentence (even indices)
        if i % 2 == 0:
            result = paraphraser(f"paraphrase: {sentence}", max_length=128)
            humanized_sentences.append(result[0]["generated_text"])
        else:
            humanized_sentences.append(sentence)

    return " ".join(humanized_sentences)


# Vercel serverless (Python) entry point style.
# If your deployment template differs, adapt the handler accordingly.

def handler(request):
    """Vercel-style Python serverless handler.

    Expected request:
    - method: POST
    - JSON body: {"text": "..."}
    """
    if getattr(request, "method", None) not in ('POST',):
        return {
            'statusCode': 405,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'error': 'Method not allowed'})
        }

    try:
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        text = (payload.get('text') or '').strip()
        if not text:
            return {
                'statusCode': 400,
                'headers': {'Content-Type': 'application/json'},
                'body': json.dumps({'error': 'Please paste some text first!'})
            }

        output = humanize_text(text)
        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'output': output})
        }
    except Exception as e:
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'error': str(e)})
        }

