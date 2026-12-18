"""Module 1 settings; no secrets or environment-file access."""

L2_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
L2_GREEN_THRESHOLD = 0.30
L2_RED_THRESHOLD = 0.85
L2_MAX_TOKENS = 512
L2_CHUNK_OVERLAP = 64

PADDING_MAX_CHARS = 20000
PADDING_MIN_WORDS = 100
PADDING_REPEAT_RATIO = 0.90

# Bound decoding work. Exceeding a decoding budget fails closed.
BASE64_MAX_TOKENS = 8
BASE64_MAX_DECODED_BYTES = 4096
ROT13_MAX_CHARS = PADDING_MAX_CHARS
