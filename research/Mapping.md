# Neural Observatory System · Standalone pilot

Read [the roadmap](../docs/North-of-Seven.md) first. Run with Python 3.12 and NumPy in this directory.

    python -m unittest -v test_pilot
    python pilot.py

The second command regenerates simulated.svg and simulated.json in the current directory. The supplied PNG is a static preview. No network, private captures or weights are needed. All records are simulated. The fixture deliberately relates one feature to X. Family IDs, coordinates, raw synthetic scores, neighbours and a seed are saved for inspection.

The score function takes prevalidated [pair, condition, outcome] data. The prototype does not implement capture verification, tokenizer checks, model inference, production splits or fairness validation. The PCA demonstration fits the whole fixture for display. It uses quadratic memory for distances. Do not use this sample for a large corpus.
