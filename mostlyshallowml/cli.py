"""Command-line interface for MostlyShallowML."""

import argparse
from pathlib import Path
import sys

from mostlyshallowml.export import generate_export_script
from mostlyshallowml.project import delete_run, list_runs
from mostlyshallowml.runner import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mostlyshallowml",
        description="MostlyShallowML — Classical tabular regression and classification runner.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # run command
    run_parser = subparsers.add_parser("run", help="Execute runs defined in a configuration YAML.")
    run_parser.add_argument("config", help="Path to config YAML file.")

    # export command
    export_parser = subparsers.add_parser("export", help="Export a single model training run to a standalone Python script.")
    export_parser.add_argument("config", help="Path to config YAML file.")
    export_parser.add_argument("--model", required=True, help="Model name to export.")
    export_parser.add_argument("--settings-id", default=None, help="Settings ID to export if multiple exist.")
    export_parser.add_argument("--output", "-o", default=None, help="Destination Python file path.")

    # list-runs command
    list_parser = subparsers.add_parser("list-runs", help="List runs in a project directory.")
    list_parser.add_argument("project_dir", nargs="?", default=".", help="Project directory path (default: current directory).")

    # delete-run command
    del_parser = subparsers.add_parser("delete-run", help="Delete all records and predictions for a run.")
    del_parser.add_argument("run_id", help="Run ID to delete.")
    del_parser.add_argument("--project-dir", default=".", help="Project directory path (default: current directory).")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        try:
            run(args.config)
        except Exception as e:
            print(f"Error executing run: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "export":
        try:
            out_path = args.output or f"train_{args.model}.py"
            generate_export_script(
                config_path=args.config,
                model_name=args.model,
                settings_id=args.settings_id,
                output_script_path=out_path,
            )
        except Exception as e:
            print(f"Error exporting script: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "list-runs":
        try:
            runs = list_runs(args.project_dir)
            if not runs:
                print("No runs found in project directory.")
                return

            print(f"{'Run ID':<16} | {'Status':<11} | {'Dataset':<28} | {'Records':<8} | Finished")
            print("-" * 80)
            for r in runs:
                print(f"{r['run_id']:<16} | {r['status']:<11} | {str(r['dataset']):<28} | {str(r['records_written']):<8} | {r['finished']}")
        except Exception as e:
            print(f"Error listing runs: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "delete-run":
        try:
            summary = delete_run(args.project_dir, args.run_id)
            print(f"Deleted run {args.run_id}:")
            print(f"  Results records deleted: {summary['deleted_results_records']}")
            print(f"  Run metadata deleted: {summary['deleted_run_record']}")
            print(f"  Predictions file deleted: {summary['deleted_predictions_file']}")
        except Exception as e:
            print(f"Error deleting run: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
