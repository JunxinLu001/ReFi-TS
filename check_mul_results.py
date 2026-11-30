"""Find incomplete runs without importing the model or loading the datasets."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path


METRIC_COLUMNS = (
    "AUC-ROC", "AUC-PR", "VUS-PR", "VUS-ROC", "BestF1", "RangeF1",
)


def read_file_list(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "file_name" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: missing file_name column")
        names = [row["file_name"].strip() for row in reader if row.get("file_name", "").strip()]
    if not names:
        raise ValueError(f"{path}: no files selected")
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: duplicate file names")
    return names


def read_summary(output_dir):
    path = Path(output_dir) / "summary_metrics.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "file" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: missing file column")
        return [row for row in reader if row.get("file") != "AVERAGE"]


def incomplete_reason(name, row, output_dir):
    reasons = []
    if row is None:
        reasons.append("missing summary row")
    else:
        try:
            valid = all(math.isfinite(float(row[column])) for column in METRIC_COLUMNS)
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            reasons.append("invalid/incomplete metrics")
    score_path = Path(output_dir) / "Filewise_scores" / f"{name}_output.csv"
    if not score_path.is_file() or score_path.stat().st_size == 0:
        reasons.append("missing/empty score file")
    else:
        # Check the header and first data row; do not scan large score files.
        with score_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            first = next(reader, None)
        try:
            valid = first is not None and all(
                math.isfinite(float(first[column]))
                for column in ("True Labels", "Anomaly scores")
            )
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            reasons.append("invalid score header/first row")
    return "; ".join(reasons)


def inspect_results(file_list, output_dir):
    expected = read_file_list(file_list)
    rows = read_summary(output_dir)
    # main.py appends rows, so a retry supersedes an earlier result.
    latest = {row["file"]: row for row in rows}
    pending = []
    complete = []
    for name in expected:
        reason = incomplete_reason(name, latest.get(name), output_dir)
        if reason:
            pending.append((name, reason))
        else:
            complete.append(name)
    counts = Counter(row["file"] for row in rows)
    duplicates = {name: count for name, count in counts.items() if count > 1}
    unexpected = sorted(set(latest) - set(expected))
    return expected, complete, pending, duplicates, unexpected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file_list", default="data/File_List/TSB-AD-M-Eva.csv")
    parser.add_argument("--output_dir", default="results/mul")
    parser.add_argument("--require_complete", action="store_true",
                        help="Exit with status 1 if any selected result is incomplete")
    parser.add_argument("--check_file", help="Check one file without writing lists")
    args = parser.parse_args()

    try:
        if args.check_file:
            latest = {row["file"]: row for row in read_summary(args.output_dir)}
            reason = incomplete_reason(args.check_file, latest.get(args.check_file), args.output_dir)
            if reason:
                print(f"INCOMPLETE: {args.check_file}: {reason}")
            return int(bool(reason))

        expected, complete, pending, duplicates, unexpected = inspect_results(
            args.file_list, args.output_dir,
        )
        print(f"Selected: {len(expected)}; complete: {len(complete)}; retry: {len(pending)}")
        for name, reason in pending:
            print(f"RETRY: {name} ({reason})")
        for name, count in duplicates.items():
            print(f"DUPLICATE: {name} ({count} rows; aggregate.py will keep the last)")
        for name in unexpected:
            print(f"UNSELECTED: {name}")

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        retry_path = output_dir / "retry_files.csv"
        with retry_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["file_name"])
            writer.writerows([name] for name, _ in pending)
        with (output_dir / "completed_files.txt").open("w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(f"{name}\n" for name in complete)
        with (output_dir / "selected_files.txt").open("w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(f"{name}\n" for name in expected)
        print(f"Retry list: {retry_path}")
        return int(args.require_complete and bool(pending))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"[check_mul_results] {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
