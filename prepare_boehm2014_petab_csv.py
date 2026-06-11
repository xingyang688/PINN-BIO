import csv
from pathlib import Path


def load_parameter_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        return {row["parameterId"]: row for row in reader}


def load_observable_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_measurement_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_simplified_measurements(
    measurement_rows: list[dict[str, str]],
    parameter_rows: dict[str, dict[str, str]],
    output_path: Path,
) -> None:
    observable_ids = []
    time_table: dict[float, dict[str, float]] = {}
    for row in measurement_rows:
        observable_id = row["observableId"]
        if observable_id not in observable_ids:
            observable_ids.append(observable_id)
        time_value = float(row["time"])
        time_table.setdefault(time_value, {})[observable_id] = float(row["measurement"])
        noise_parameter = row["noiseParameters"]
        sigma_key = f"{observable_id}_sigma"
        time_table[time_value][sigma_key] = float(parameter_rows[noise_parameter]["nominalValue"])

    max_time = max(time_table)
    with output_path.open("w", newline="") as f:
        header = ["time_minutes", "time_normalized"]
        for observable_id in observable_ids:
            header.extend([observable_id, f"{observable_id}_sigma"])
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

        for time_value in sorted(time_table):
            row = {
                "time_minutes": f"{time_value:.10f}",
                "time_normalized": f"{time_value / max_time:.10f}",
            }
            for observable_id in observable_ids:
                row[observable_id] = f"{time_table[time_value][observable_id]:.10f}"
                row[f"{observable_id}_sigma"] = f"{time_table[time_value][f'{observable_id}_sigma']:.10f}"
            writer.writerow(row)


def write_simplified_observables(
    observable_rows: list[dict[str, str]],
    parameter_rows: dict[str, dict[str, str]],
    output_path: Path,
) -> None:
    fixed_parameters = {
        parameter_id: row["nominalValue"]
        for parameter_id, row in parameter_rows.items()
        if row["estimate"] == "0"
    }

    with output_path.open("w", newline="") as f:
        fieldnames = [
            "observable_id",
            "observable_formula",
            "noise_parameter",
            "observable_transformation",
            "noise_distribution",
            *sorted(fixed_parameters.keys()),
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in observable_rows:
            writer.writerow(
                {
                    "observable_id": row["observableId"],
                    "observable_formula": row["observableFormula"],
                    "noise_parameter": row["noiseFormula"],
                    "observable_transformation": row["observableTransformation"],
                    "noise_distribution": row["noiseDistribution"],
                    **fixed_parameters,
                }
            )


def write_simplified_parameters(parameter_rows: dict[str, dict[str, str]], output_path: Path) -> None:
    with output_path.open("w", newline="") as f:
        fieldnames = [
            "parameter_id",
            "parameter_name",
            "parameter_scale",
            "nominal_value",
            "estimate",
            "lower_bound",
            "upper_bound",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for parameter_id, row in parameter_rows.items():
            writer.writerow(
                {
                    "parameter_id": parameter_id,
                    "parameter_name": row["parameterName"],
                    "parameter_scale": row["parameterScale"],
                    "nominal_value": row["nominalValue"],
                    "estimate": row["estimate"],
                    "lower_bound": row["lowerBound"],
                    "upper_bound": row["upperBound"],
                }
            )


def main() -> None:
    base_dir = Path(__file__).resolve().parent / "external_data" / "petab_boehm2014"
    measurement_rows = load_measurement_rows(base_dir / "measurementData_Boehm_JProteomeRes2014.tsv")
    observable_rows = load_observable_rows(base_dir / "observables_Boehm_JProteomeRes2014.tsv")
    parameter_rows = load_parameter_rows(base_dir / "parameters_Boehm_JProteomeRes2014.tsv")

    measurements_out = base_dir / "boehm2014_experiment_observations.csv"
    observables_out = base_dir / "boehm2014_observable_definitions.csv"
    parameters_out = base_dir / "boehm2014_model_parameters.csv"

    write_simplified_measurements(measurement_rows, parameter_rows, measurements_out)
    write_simplified_observables(observable_rows, parameter_rows, observables_out)
    write_simplified_parameters(parameter_rows, parameters_out)

    print(f"Wrote {measurements_out}")
    print(f"Wrote {observables_out}")
    print(f"Wrote {parameters_out}")


if __name__ == "__main__":
    main()