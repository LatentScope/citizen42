"""Command-line interface for LatentScope capture."""

from __future__ import annotations

import argparse
import json

from .capture import capture, save_capture
from .model import load_gpt2


def main() -> None:
    parser = argparse.ArgumentParser(prog="latentscope")
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser("capture", help="capture residual streams for text")
    capture_parser.add_argument("--text", required=True)
    capture_parser.add_argument("--output", default="artifacts/capture.npz")
    capture_parser.add_argument("--model", default="openai-community/gpt2")
    capture_parser.add_argument("--with-logits", action="store_true",
                                help="include final-position logits in the capture")

    args = parser.parse_args()
    if args.command == "capture":
        model, tokenizer = load_gpt2(args.model)
        result = capture(args.text, model, tokenizer,
                         with_logits=args.with_logits)
        save_capture(result, args.output)
        print(
            json.dumps(
                {
                    "model_name": result.model_name,
                    "output": str(args.output),
                    "shape": list(result.hidden_states.shape),
                    "num_tokens": len(result.token_ids),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
