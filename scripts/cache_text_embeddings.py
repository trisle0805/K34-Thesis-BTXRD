"""Build a reusable full-KB MedCPT embedding cache."""

from __future__ import annotations

import argparse

from btxrd.datasets import DATASET_REGISTRY, get_dataset_spec
from btxrd.knowledge.kb import load_kb
from btxrd.knowledge.text_encoder import encode_texts, save_text_embedding_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="ncbi/MedCPT-Query-Encoder")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", choices=tuple(DATASET_REGISTRY), default="btxrd")
    args = parser.parse_args()
    classes = list(get_dataset_spec(args.dataset).class_names)
    if args.dataset == 'skincap':
        kb = load_kb(args.kb, [], classes, dataset='skincap')
    else:
        kb = load_kb(args.kb, [], classes)
    embeddings = encode_texts(kb.all_texts, args.model, args.max_length, args.device, args.batch_size)
    save_text_embedding_cache(args.out, kb, embeddings, args.model, args.max_length)


if __name__ == "__main__":
    main()
