# MIMIC9 templates

These configs use relative placeholder paths, resolved from the working directory.
Replace them with your local dataset, split, text, KB, cache and output paths.
The split CSV uses the configured `data.columns` names (by default `image_id`,
`class8`, and `split`); labels must match the MIMIC9 registry exactly. Split
counts are not fixed. Provide a MIMIC9 KB and 12 ordered location propositions
with `id`, `name`, and `text` columns, plus location labels.

Patient text uses 256 tokens. Literature and location proposition query caches
remain at 64 tokens. Pass `--dataset mimic9` to both
`cache_text_embeddings.py` and `cache_proposition_queries.py`, and create the
patient token cache with `cache_text_tokens.py --max-length 256`. MIMIC9
assets are not included. The CV report script is BTXRD-specific.