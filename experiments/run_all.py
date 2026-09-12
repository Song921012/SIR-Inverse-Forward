from pathlib import Path
from shutil import copy2

from experiments.run_convergence_checks import run as run_convergence
from experiments.run_bundle_pinn import run as run_bundle_pinn
from experiments.run_distributional_uq import run as run_distributional
from experiments.run_inverse_reconstruction import run as run_inverse
from experiments.run_neural_inverse import run as run_neural_inverse
from experiments.run_threshold_dynamics import run as run_threshold


def main() -> None:
    run_threshold(Path("results/threshold_dynamics"), nx=81, nt=321, final_time=40.0)
    run_inverse(Path("results/inverse_reconstruction"), nx=41, nt=161, final_time=16.0)
    run_distributional(Path("results/distributional_uq"), nx=31, nt=101, final_time=10.0)
    run_convergence(Path("results/convergence_summary.json"))
    run_neural_inverse(Path("results/neural_inverse"), epochs=250)
    run_bundle_pinn(Path("results/bundle_pinn"), epochs=1500)

    figure_dir = Path("figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        Path("results/threshold_dynamics/threshold_extinction.pdf"): "threshold_extinction.pdf",
        Path("results/threshold_dynamics/threshold_persistence.pdf"): "threshold_persistence.pdf",
        Path("results/inverse_reconstruction/inverse_reconstruction.pdf"): "inverse_reconstruction.pdf",
        Path("results/inverse_reconstruction/inverse_noise_robustness.pdf"): "inverse_noise_robustness.pdf",
        Path("results/distributional_uq/distributional_threshold_risk.pdf"): "distributional_threshold_risk.pdf",
        Path("results/neural_inverse/neural_inverse_comparison.pdf"): "neural_inverse_comparison.pdf",
        Path("results/bundle_pinn/bundle_pinn_comparison.pdf"): "bundle_pinn_comparison.pdf",
    }
    for source, destination in figures.items():
        copy2(source, figure_dir / destination)


if __name__ == "__main__":
    main()
