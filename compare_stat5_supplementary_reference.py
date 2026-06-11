import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import solve_ivp


SPECIES = [
    "STAT5A",
    "STAT5B",
    "pApB",
    "pApA",
    "pBpB",
    "nucpApA",
    "nucpApB",
    "nucpBpB",
]

REPO_SPECIES_ORDER = [
    "nucpApA",
    "pApA",
    "STAT5A",
    "pApB",
    "nucpApB",
    "STAT5B",
    "nucpBpB",
    "pBpB",
]

SBML_TO_REPO_INDEX = [SPECIES.index(name) for name in REPO_SPECIES_ORDER]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate supplementary SBML reference trajectories and compare them against a saved 8-state PINN trajectory CSV.")
    parser.add_argument(
        "--sbml-path",
        type=str,
        default="external_data/acs_boehm2014_supplementary/pr5006923_si_003.txt",
    )
    parser.add_argument(
        "--times-csv",
        type=str,
        default="external_data/petab_boehm2014/boehm2014_experiment_observations.csv",
    )
    parser.add_argument(
        "--state-csv",
        type=str,
        default="",
        help="CSV with columns like <species>_inverse_fit produced by invert_and_forward_stat5.py.",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="supplementary_reference",
    )
    parser.add_argument("--ode-dt", type=float, default=1e-3)
    parser.add_argument("--max-adaptive-dt", type=float, default=1e-2)
    parser.add_argument("--max-relative-step", type=float, default=0.02)
    return parser.parse_args()


def eval_math(node: ET.Element, env: dict[str, float]) -> float:
    tag = node.tag.rsplit("}", 1)[-1]
    if tag == "math":
        child = next(iter(node))
        return eval_math(child, env)
    if tag == "cn":
        return float("".join(node.itertext()).strip())
    if tag == "ci":
        return float(env["".join(node.itertext()).strip()])
    if tag != "apply":
        raise ValueError(f"Unsupported MathML tag: {tag}")

    children = list(node)
    op = children[0].tag.rsplit("}", 1)[-1]
    values = [eval_math(child, env) for child in children[1:]]
    if op == "times":
        out = 1.0
        for value in values:
            out *= value
        return out
    if op == "minus":
        if len(values) == 1:
            return -values[0]
        if len(values) == 2:
            return values[0] - values[1]
    raise ValueError(f"Unsupported MathML operator: {op}")


def load_reference_model(sbml_path: Path) -> tuple[dict[str, float], dict[str, float]]:
    tree = ET.parse(sbml_path)
    root = tree.getroot()
    ns = {
        "sbml": root.tag.split("}")[0].strip("{"),
        "math": "http://www.w3.org/1998/Math/MathML",
    }

    params = {}
    for param in root.findall(".//sbml:listOfParameters/sbml:parameter", ns):
        params[param.attrib["id"]] = float(param.attrib["value"])

    initial_state = {}
    for species in root.findall(".//sbml:listOfSpecies/sbml:species", ns):
        initial_state[species.attrib["id"]] = float(species.attrib.get("initialConcentration", "0"))

    env = params.copy()
    for initial_assignment in root.findall(".//sbml:listOfInitialAssignments/sbml:initialAssignment", ns):
        symbol = initial_assignment.attrib["symbol"]
        math_node = initial_assignment.find("math:math", ns)
        if math_node is None:
            continue
        value = eval_math(math_node, env)
        initial_state[symbol] = value
        env[symbol] = value

    return params, initial_state


def load_times(times_csv: Path) -> torch.Tensor:
    with times_csv.open() as f:
        rows = list(csv.DictReader(f))
    return torch.tensor([float(row["time_minutes"]) for row in rows], dtype=torch.float32)


def reference_rhs(params: dict[str, float], state: np.ndarray, t: float) -> np.ndarray:
    stat5a = state[0]
    stat5b = state[1]
    p_ap_b = state[2]
    p_ap_a = state[3]
    p_bp_b = state[4]
    nucp_ap_a = state[5]
    nucp_ap_b = state[6]
    nucp_bp_b = state[7]

    epo_drive = math.exp(-params["Epo_degradation_BaF3"] * t)
    phos_rate = 1.25e-7 * params["k_phos"] * epo_drive

    v1 = phos_rate * stat5a * stat5a
    v2 = phos_rate * stat5a * stat5b
    v3 = phos_rate * stat5b * stat5b
    v4 = params["k_imp_homo"] * p_ap_a
    v5 = params["k_imp_hetero"] * p_ap_b
    v6 = params["k_imp_homo"] * p_bp_b
    v7 = params["k_exp_homo"] * nucp_ap_a
    v8 = params["k_exp_hetero"] * nucp_ap_b
    v9 = params["k_exp_homo"] * nucp_bp_b

    return np.asarray(
        [
            -2.0 * v1 - v2 + 2.0 * v7 + v8,
            -v2 - 2.0 * v3 + v8 + 2.0 * v9,
            v2 - v5,
            v1 - v4,
            v3 - v6,
            v4 - v7,
            v5 - v8,
            v6 - v9,
        ],
        dtype=np.float64,
    )


def integrate_reference(params: dict[str, float], initial_state: torch.Tensor, times: torch.Tensor, ode_dt: float, max_adaptive_dt: float, max_relative_step: float) -> torch.Tensor:
    initial_np = initial_state.detach().cpu().numpy().astype(np.float64)
    times_np = times.detach().cpu().numpy().astype(np.float64)
    max_step = min(max_adaptive_dt, ode_dt)
    first_scale = np.maximum(np.abs(initial_np), 1e-6)
    atol = np.minimum(1e-6, max_relative_step * first_scale)

    solution = solve_ivp(
        fun=lambda t, y: reference_rhs(params, y, t),
        t_span=(float(times_np[0]), float(times_np[-1])),
        y0=initial_np,
        t_eval=times_np,
        method="RK45",
        vectorized=False,
        max_step=max_step,
        rtol=max_relative_step,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"Failed to integrate supplementary reference model: {solution.message}")

    traj = np.maximum(solution.y.T, 0.0)
    return torch.tensor(traj, dtype=torch.float32)


def reorder_to_repo(reference_traj: torch.Tensor) -> torch.Tensor:
    return reference_traj[:, SBML_TO_REPO_INDEX]


def load_state_csv(state_csv: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with state_csv.open() as f:
        rows = list(csv.DictReader(f))
    times = torch.tensor([float(row["t"]) for row in rows], dtype=torch.float32)
    traj = torch.tensor(
        [[float(row[f"{name}_inverse_fit"]) for name in REPO_SPECIES_ORDER] for row in rows],
        dtype=torch.float32,
    )
    return times, traj


def latest_state_csv(outputs_dir: Path) -> Path | None:
    candidates = sorted(outputs_dir.glob("stat5_inverse_then_forward_state_trajectories_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def save_reference_csv(path: Path, times: torch.Tensor, reference_traj: torch.Tensor) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", *REPO_SPECIES_ORDER])
        for idx, t_val in enumerate(times.tolist()):
            writer.writerow([f"{t_val:.6f}", *[f"{reference_traj[idx, sp].item():.10f}" for sp in range(len(REPO_SPECIES_ORDER))]])


def save_comparison(path: Path, times: torch.Tensor, reference_traj: torch.Tensor, pinn_traj: torch.Tensor) -> tuple[float, torch.Tensor]:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        for name in REPO_SPECIES_ORDER:
            header.extend([f"{name}_reference", f"{name}_pinn", f"{name}_diff"])
        writer.writerow(header)
        for idx, t_val in enumerate(times.tolist()):
            row = [f"{t_val:.6f}"]
            for sp_idx in range(len(REPO_SPECIES_ORDER)):
                ref_val = reference_traj[idx, sp_idx].item()
                pinn_val = pinn_traj[idx, sp_idx].item()
                row.extend([f"{ref_val:.10f}", f"{pinn_val:.10f}", f"{(pinn_val - ref_val):.10f}"])
            writer.writerow(row)
    per_species_rmse = torch.sqrt(torch.mean((pinn_traj - reference_traj) ** 2, dim=0))
    global_rmse = torch.sqrt(torch.mean((pinn_traj - reference_traj) ** 2)).item()
    return global_rmse, per_species_rmse


def save_plot(path: Path, times: torch.Tensor, reference_traj: torch.Tensor, pinn_traj: torch.Tensor | None) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(12, 14), sharex=True)
    axes = axes.ravel()
    time_axis = times.numpy()
    for idx, name in enumerate(REPO_SPECIES_ORDER):
        axes[idx].plot(time_axis, reference_traj[:, idx].numpy(), linewidth=2.0, label="Supplementary SBML reference")
        if pinn_traj is not None:
            axes[idx].plot(time_axis, pinn_traj[:, idx].numpy(), "--", linewidth=1.8, label="Current PINN inverse fit")
        axes[idx].set_title(name)
        axes[idx].grid(True, alpha=0.3)
        if idx >= 6:
            axes[idx].set_xlabel("t")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    sbml_path = (repo_root / args.sbml_path).resolve() if not Path(args.sbml_path).is_absolute() else Path(args.sbml_path)
    times_csv = (repo_root / args.times_csv).resolve() if not Path(args.times_csv).is_absolute() else Path(args.times_csv)

    params, initial_state = load_reference_model(sbml_path)
    times = load_times(times_csv)
    initial_tensor = torch.tensor([initial_state[name] for name in SPECIES], dtype=torch.float32)
    reference_traj = reorder_to_repo(integrate_reference(params, initial_tensor, times, args.ode_dt, args.max_adaptive_dt, args.max_relative_step))

    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.output_tag}" if args.output_tag else ""
    reference_csv_path = out_dir / f"stat5_supplementary_reference_trajectory{suffix}.csv"
    reference_plot_path = out_dir / f"stat5_supplementary_reference_trajectory{suffix}.png"
    report_path = out_dir / f"stat5_supplementary_reference_report{suffix}.md"
    comparison_csv_path = out_dir / f"stat5_supplementary_reference_vs_pinn{suffix}.csv"
    comparison_plot_path = out_dir / f"stat5_supplementary_reference_vs_pinn{suffix}.png"

    save_reference_csv(reference_csv_path, times, reference_traj)

    state_csv = None
    pinn_times = None
    pinn_traj = None
    if args.state_csv:
        state_csv = (repo_root / args.state_csv).resolve() if not Path(args.state_csv).is_absolute() else Path(args.state_csv)
    else:
        state_csv = latest_state_csv(out_dir)

    comparison_summary = "No current PINN 8-state trajectory CSV was found. Run invert_and_forward_stat5.py after the new state-trajectory export patch, or pass --state-csv explicitly."
    if state_csv is not None and state_csv.exists():
        pinn_times, pinn_traj = load_state_csv(state_csv)
        if len(pinn_times) != len(times) or not torch.allclose(pinn_times, times, atol=1e-6):
            raise RuntimeError(f"Time grid mismatch between reference times and {state_csv}")
        global_rmse, per_species_rmse = save_comparison(comparison_csv_path, times, reference_traj, pinn_traj)
        save_plot(comparison_plot_path, times, reference_traj, pinn_traj)
        lines = [f"- Global RMSE: {global_rmse:.8f}"]
        lines.extend([f"- {name}: {per_species_rmse[idx].item():.8f}" for idx, name in enumerate(REPO_SPECIES_ORDER)])
        comparison_summary = "\n".join(lines)
    save_plot(reference_plot_path, times, reference_traj, None)

    with report_path.open("w") as f:
        f.write("# STAT5 Supplementary Reference Source and Comparison\n\n")
        f.write(f"- Reference SBML: {sbml_path}\n")
        f.write(f"- Evaluation times: {times_csv}\n")
        f.write(f"- Reference trajectory CSV: {reference_csv_path}\n")
        f.write(f"- Reference trajectory plot: {reference_plot_path}\n")
        if state_csv is not None:
            f.write(f"- PINN state CSV: {state_csv}\n")
        f.write("\n## Reference Model Scope\n\n")
        f.write("The supplementary SBML FullModel contains 8 mechanistic STAT5 states: nucpApA, pApA, STAT5A, pApB, nucpApB, STAT5B, nucpBpB, pBpB after reordering into repository order. It is a model-derived absolute state trajectory source, not an experimental 8-state measurement table.\n\n")
        f.write("## Initial Conditions from Supplementary SBML\n\n")
        for name in REPO_SPECIES_ORDER:
            f.write(f"- {name}: {reference_traj[0, REPO_SPECIES_ORDER.index(name)].item():.10f}\n")
        f.write("\n## Comparison Against Current PINN Output\n\n")
        f.write(comparison_summary + "\n")

    print(f"Reference trajectory CSV saved to: {reference_csv_path}")
    print(f"Reference report saved to: {report_path}")
    if state_csv is not None and state_csv.exists():
        print(f"Comparison CSV saved to: {comparison_csv_path}")
        print(f"Comparison plot saved to: {comparison_plot_path}")
    else:
        print("No compatible PINN state CSV was available for direct comparison.")


if __name__ == "__main__":
    main()