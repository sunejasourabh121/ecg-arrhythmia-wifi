from __future__ import annotations

"""
AAMI Beat Classification — MIT-BIH Symbol Mapping
==================================================

Maps individual MIT-BIH annotation symbols to the five standard AAMI
(Association for the Advancement of Medical Instrumentation) beat categories
used for arrhythmia classification.

Reference: ANSI/AAMI EC57:2012 standard for beat-level classification.
"""

# ---------------------------------------------------------------------------
# AAMI class definitions and MIT-BIH annotation symbol mapping
# ---------------------------------------------------------------------------

AAMI_CLASSES = {
    "N": {
        "name": "Normal",
        "description": "Normal beat and bundle branch block beats",
        "mitbih_symbols": ["N", "L", "R", "e", "j"],
    },
    "S": {
        "name": "Supraventricular ectopic",
        "description": "Supraventricular ectopic beat (premature or escape)",
        "mitbih_symbols": ["A", "a", "J", "S"],
    },
    "V": {
        "name": "Ventricular ectopic",
        "description": "Ventricular ectopic beat (premature or escape)",
        "mitbih_symbols": ["V", "E"],
    },
    "F": {
        "name": "Fusion",
        "description": "Fusion of ventricular and normal beat",
        "mitbih_symbols": ["F"],
    },
    "Q": {
        "name": "Unknown",
        "description": "Unknown or unclassifiable beat",
        "mitbih_symbols": ["/", "f", "Q", "?", "P"],
    },
}

# Ordered class labels (index matches model output neuron order)
CLASS_LABELS = ["N", "S", "V", "F", "Q"]

# Reverse lookup: MIT-BIH annotation symbol → AAMI class label
SYMBOL_TO_AAMI = {}
for aami_label, info in AAMI_CLASSES.items():
    for symbol in info["mitbih_symbols"]:
        SYMBOL_TO_AAMI[symbol] = aami_label

# Set of all recognized MIT-BIH symbols
ALL_MAPPED_SYMBOLS = set(SYMBOL_TO_AAMI.keys())


def get_aami_label(mitbih_symbol: str) -> str | None:
    """
    Convert a MIT-BIH annotation symbol to its AAMI class label.

    Args:
        mitbih_symbol: Single-character MIT-BIH annotation symbol.

    Returns:
        AAMI class label ('N', 'S', 'V', 'F', or 'Q'), or None if
        the symbol is not a recognized beat annotation.
    """
    return SYMBOL_TO_AAMI.get(mitbih_symbol, None)


def get_class_name(aami_label: str) -> str:
    """
    Get the human-readable name for an AAMI class label.

    Args:
        aami_label: One of 'N', 'S', 'V', 'F', 'Q'.

    Returns:
        Human-readable class name (e.g., 'Normal', 'Ventricular ectopic').
    """
    return AAMI_CLASSES[aami_label]["name"]
