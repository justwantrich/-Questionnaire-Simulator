from __future__ import annotations

import argparse
import sys

from survey_simulator import SurveyConfig, analyze_survey, generate_survey, write_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate synthetic questionnaire data and run the full psychometric analysis.")
    parser.add_argument("--n_samples", type=int, default=300, help="sample size")
    parser.add_argument("--n_questions", type=int, default=30, help="number of items")
    parser.add_argument("--likert_points", type=int, choices=[5, 7], default=5)
    parser.add_argument("--n_dimensions", type=int, default=4, help="number of constructs")
    parser.add_argument("--target_accuracy", type=float, default=0.45,
                        help="target average inter-item correlation (item homogeneity); realistic range 0.30-0.50")
    parser.add_argument("--age_min", type=int, default=18)
    parser.add_argument("--age_max", type=int, default=30)
    parser.add_argument("--reverse_items_ratio", type=float, default=0.10)
    parser.add_argument("--outlier_ratio", type=float, default=0.02)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--research_model", choices=["measurement", "regression", "mediation"], default="measurement")
    parser.add_argument("--output_dir", default="./output")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        config = SurveyConfig(
            n_samples=args.n_samples, n_questions=args.n_questions,
            likert_points=args.likert_points, n_dimensions=args.n_dimensions,
            target_accuracy=args.target_accuracy, age_min=args.age_min,
            age_max=args.age_max, reverse_items_ratio=args.reverse_items_ratio,
            outlier_ratio=args.outlier_ratio, random_seed=args.random_seed,
            research_model=args.research_model,
        )
        survey = generate_survey(config)
        analysis = analyze_survey(survey)
        paths = write_outputs(survey, analysis, args.output_dir)
    except Exception as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        return 1

    print(f"Done. Target inter-item r: {config.target_accuracy:.2f}; actual: {survey.actual_accuracy:.2f}")
    print(f"Research model: {config.research_model}")
    for dimension, role in survey.dimension_roles.items():
        print(f"{dimension}: {role}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
