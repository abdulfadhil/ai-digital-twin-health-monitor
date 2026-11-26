"""
Usage:
    python realtime_runner.py --input my_patients.csv [--output results.csv]

The input CSV must have at minimum the columns expected by DataCollector.from_dict().
Results are saved to output_charts/batch_results.csv by default.
"""
from __future__ import annotations

import argparse
import os
import sys
import csv

import pandas as pd

from config import ALL_FEATURES, BATCH_OUTPUT_CSV, OUTPUT_DIR
from modules.data_collector import DataCollector
from modules.digital_twin import DigitalTwin
from modules.ai_predictor import AIPredictor
from utils.helpers import print_banner, section_header, risk_color_label, probability_bar


def run_batch(input_csv: str, output_csv: str = BATCH_OUTPUT_CSV) -> pd.DataFrame:
    print_banner()
    section_header(f"Batch Processing: {input_csv}")

    if not os.path.exists(input_csv):
        print(f"  Input file not found: {input_csv}")
        sys.exit(1)

    df_in = pd.read_csv(input_csv)
    missing_columns = sorted(set(ALL_FEATURES).difference(df_in.columns))
    if missing_columns:
        raise ValueError(
            "Input CSV is missing required feature columns: "
            + ", ".join(missing_columns)
        )
    print(f"  Loaded {len(df_in)} patient rows.\n")

    predictor = AIPredictor()
    if not predictor.models_loaded:
        print("  Some models are missing; using heuristic predictions.")

    records = []
    for idx, row in df_in.iterrows():
        patient = DataCollector.from_dict(row.to_dict())
        twin    = DigitalTwin(patient)
        report  = predictor.predict(patient, twin)

        rec = report.to_dict()
        rec["name"]    = patient.name
        rec["age"]     = patient.age
        rec["bmi"]     = patient.bmi
        records.append(rec)

        print(f"  [{idx + 1:04d}]  {patient.patient_id:10s}  "
              f"HD={probability_bar(report.heart_disease_prob, 15)}  "
              f"DM={probability_bar(report.diabetes_prob, 15)}  "
              f"ST={probability_bar(report.stroke_prob, 15)}")

    df_out = pd.DataFrame(records)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print(f"\n  Results saved: {output_csv}")
    return df_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-process patient CSV through Digital Twin")
    ap.add_argument("--input",  "-i", required=True,         help="Path to input CSV")
    ap.add_argument("--output", "-o", default=BATCH_OUTPUT_CSV, help="Path to output CSV")
    args = ap.parse_args()
    run_batch(args.input, args.output)


if __name__ == "__main__":
    main()
