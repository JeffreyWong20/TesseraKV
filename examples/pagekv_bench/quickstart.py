"""Ask a running TesseraKV server a question about a document.

Start the server as shown in the top-level README, then run:

    python examples/pagekv_bench/quickstart.py --model "$MODEL" \
        --document LICENSE --question "Who can grant patent rights under this license?"
"""
import argparse
from pathlib import Path

import requests
from transformers import AutoTokenizer

# Marks where the document ends inside the rendered chat template.
BOUNDARY = "<<<END-OF-DOCUMENT>>>"


def build_prompt(tokenizer, document, question):
    """Return the prompt token IDs and the number that belong to the document."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": document + BOUNDARY}],
        add_generation_prompt=True,
        tokenize=False,
    )
    before, after = prompt.split(BOUNDARY)
    context = tokenizer.encode(before, add_special_tokens=False)
    rest = tokenizer.encode(f"\n\n{question}{after}", add_special_tokens=False)
    return context + rest, len(context)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="Model path, for its tokenizer")
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18281")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    input_ids, context_length = build_prompt(
        tokenizer, args.document.read_text(), args.question
    )
    response = requests.post(
        f"{args.url}/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": args.max_new_tokens,
                # Only these leading tokens are paged; the rest is always attended.
                "custom_params": {"pagekv_context_length": context_length},
            },
        },
    )
    response.raise_for_status()
    print(f"[{context_length} document tokens, {len(input_ids)} prompt tokens]")
    print(response.json()["text"])


if __name__ == "__main__":
    main()
