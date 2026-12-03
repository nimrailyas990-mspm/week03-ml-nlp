"""Section 3 — Tokenization with pretrained tokenizers.

Run:  python src/tokenization.py
The first run downloads the tokenizers from Hugging Face (internet required).
"""

from transformers import AutoTokenizer


def simple_tokenize(text: str) -> list[str]:
    """A naive word tokenizer, for comparison with subword tokenizers."""
    return text.lower().split()


def bert_demo():
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    text = "Large language models are powerful."

    tokens = tokenizer.tokenize(text)  # text -> tokens
    token_ids = tokenizer.encode(text, add_special_tokens=True)  # tokens -> IDs
    decoded = tokenizer.decode(token_ids)  # IDs -> text

    print("=== BERT tokenizer ===")
    print(f"Original text: {text}")
    print(f"Tokens: {tokens}")
    print(f"Token IDs: {token_ids}")
    print(f"Number of tokens (with special tokens): {len(token_ids)}")
    print(f"Decoded text: {decoded}")
    print()

    print("=== Special tokens ===")
    print(f"[CLS] token: {tokenizer.cls_token} (id {tokenizer.cls_token_id})")
    print(f"[SEP] token: {tokenizer.sep_token} (id {tokenizer.sep_token_id})")
    print()

    print("=== Subword tokenization ===")
    for word in ["Playing with language models.", "Tokenization of unbelievable words"]:
        print(f"{word!r} -> {tokenizer.tokenize(word)}")
    print()


def compare_tokenizers():
    text = "Artificial intelligence is transforming software engineering."
    print("=== Token count comparison ===")
    print(f"Text: {text}")
    print(f"Simple split: {len(simple_tokenize(text))} tokens -> {simple_tokenize(text)}")
    for model_name in ["bert-base-uncased", "gpt2"]:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        print(f"{model_name}: {len(token_ids)} tokens -> {tokenizer.tokenize(text)}")
    print()


def main():
    bert_demo()
    compare_tokenizers()


if __name__ == "__main__":
    main()
