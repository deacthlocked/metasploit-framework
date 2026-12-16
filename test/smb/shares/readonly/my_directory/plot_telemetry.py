python3 plot_telemetry.py
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_telemetry(csv_path: Path) -> dict[str, np.ndarray]:
    columns = [
        "t",
        "true_x", "true_y", "true_z",
        "ekf_x", "ekf_y", "ekf_z",
        "bg_x", "bg_y", "bg_z",
    ]
    data: dict[str, list[float]] = {col: [] for col in columns}

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"El archivo CSV '{csv_path}' no tiene encabezados.")
        missing = [c for c in columns if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Faltan columnas requeridas en '{csv_path}': {missing}")

        for row in reader:
            for col in columns:
                data[col].append(float(row[col]))

    arrays = {col: np.asarray(vals, dtype=float) for col, vals in data.items()}
    if arrays["t"].size == 0:
        raise ValueError(f"El archivo CSV '{csv_path}' no contiene filas de datos.")
    return arrays


def plot_telemetry(
    data: dict[str, np.ndarray],
    true_bias: tuple[float, float, float] | None = (0.035, -0.025, 0.018),
    altitude_positive: bool = True,
    save_path: Path | None = None,
) -> None:
    t = data["t"]
    z_scale = -1.0 if altitude_positive else 1.0
    z_label = "Altitud (-Z) [m]" if altitude_positive else "Z (NED) [m]"

    true_z = z_scale * data["true_z"]
    ekf_z = z_scale * data["ekf_z"]

    fig = plt.figure(figsize=(15, 5.2))
    fig.suptitle("Telemetría 6-DOF: Trayectoria y Convergencia de Bias del Giróscopo", fontsize=13)

    # 1. Trayectoria 3D
    ax_3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax_3d.plot(data["true_x"], data["true_y"], true_z, label="Real (6-DOF)", linewidth=2.0)
    ax_3d.plot(data["ekf_x"], data["ekf_y"], ekf_z, label="Estimada (EKF12)", linestyle="--", linewidth=1.6)
    ax_3d.scatter([data["true_x"][0]], [data["true_y"][0]], [true_z[0]], marker="o", s=35, label="Inicio")
    ax_3d.set_title("Trayectoria 3D")
    ax_3d.set_xlabel("X [m]")
    ax_3d.set_ylabel("Y [m]")
    ax_3d.set_zlabel(z_label)
    ax_3d.legend(loc="best", fontsize=8)

    # 2. Vista 2D en plano X-Y
    ax_2d = fig.add_subplot(1, 3, 2)
    ax_2d.plot(data["true_x"], data["true_y"], label="Real (6-DOF)", linewidth=2.0)
    ax_2d.plot(data["ekf_x"], data["ekf_y"], label="Estimada (EKF12)", linestyle="--", linewidth=1.6)
    ax_2d.set_title("Plano Horizontal 2D (X-Y)")
    ax_2d.set_xlabel("X [m]")
    ax_2d.set_ylabel("Y [m]")
    ax_2d.axis("equal")
    ax_2d.grid(True, linestyle=":", alpha=0.6)
    ax_2d.legend(loc="best", fontsize=8)

    # 3. Convergencia del bias del giróscopo
    ax_bg = fig.add_subplot(1, 3, 3)
    axes_names = ["x", "y", "z"]
    for idx, axis_name in enumerate(axes_names):
        line = ax_bg.plot(t, data[f"bg_{axis_name}"], label=f"bg_{axis_name} (EKF)", linewidth=1.8)[0]
        if true_bias is not None:
            ax_bg.axhline(
                true_bias[idx],
                color=line.get_color(),
                linestyle=":",
                linewidth=1.2,
                label=f"bg_{axis_name} real ({true_bias[idx]:+.3f})",
            )

    ax_bg.set_title("Convergencia del Bias del Giróscopo")
    ax_bg.set_xlabel("Tiempo t [s]")
    ax_bg.set_ylabel("Bias [rad/s]")
    ax_bg.grid(True, linestyle=":", alpha=0.6)
    ax_bg.legend(loc="best", fontsize=7.5)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)
        print(f"[+] Gráfica guardada en: {save_path}")

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grafica trayectoria 3D/2D y convergencia del bias del giróscopo desde CSV."
    )
    parser.add_argument("csv_file", nargs="?", default="vuelo.csv", help="Ruta al CSV de telemetría")
    parser.add_argument("--save", type=Path, default=None, help="Ruta opcional para guardar imagen (ej. vuelo.png)")
    parser.add_argument(
        "--ned-z",
        action="store_true",
        help="Mantiene Z con signo NED (+Z hacia abajo) en vez de graficar altitud (-Z).",
    )
    parser.add_argument(
        "--no-true-bias",
        action="store_true",
        help="Oculta las líneas de referencia del bias real inyectado.",
    )
    args = parser.parse_args()

    telemetry = load_telemetry(Path(args.csv_file))
    bias_ref = None if args.no_true_bias else (0.035, -0.025, 0.018)
    plot_telemetry(
        telemetry,
        true_bias=bias_ref,
        altitude_positive=not args.ned_z,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
pip install numpy matplotlib
python3 plot_telemetry.py vuelo.csv --save vuelo_analisis.png
python3 plot_telemetry.py telemetry_6dof.csv
