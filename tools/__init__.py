"""
Heuristic (non-clinical) helper modules for the T2DM digital twin.

Each module implements mock logic over the twin's state dictionaries and is not
clinical-grade. Three functions are wired into the environment's safety layer
(`env/fall_detection.py`): `resistance_detector.detect_resistance`,
`resistance_detector.suggest_alternatives` and `risk_predictor.predict_risk`.
The remaining modules (`ehr_analyzer`, `genomic_profiler`,
`drug_interaction_checker`, `disease_progression_model`, `trial_simulator`,
`biomarker_tracker`) are currently unused: nothing in the repo calls them.
"""

__all__ = []
