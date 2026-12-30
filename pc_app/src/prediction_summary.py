"""Descriptive model-output fractions; no clinical risk calculation."""


def summarize_predictions(beats):
    counts = {label:sum(b.get('label') == label for b in beats) for label in ['N','S','V','F','Q']}
    total = len(beats)
    fractions = {label.lower()+'_pct':round(100*counts[label]/total,1) if total else 0.0
                 for label in ['S','V','F']}
    unknown = not total or counts['Q'] > 0 or sum(counts.values()) != total
    return {'score':None if unknown else round(100*(counts['S']+counts['V']+counts['F'])/total,1),
            'level':'UNKNOWN' if unknown else 'PREDICTED S V F FRACTION',
            'color':'#64748b' if unknown else '#38bdf8',
            'recommendation':('Unclassified or unknown beats present; summary unavailable.' if unknown else
                              'Fraction of current-window predictions labelled S, V or F. This is not a clinical risk estimate.'),
            **fractions}
