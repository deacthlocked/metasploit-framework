import argparse
import csv
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
python3 plot_telemetry.py vuelo.csv --radius 25.0 --omega-orbit 0.25 --z-ref -60.0

def reference_trajectory(
    t: np.ndarray,
    radius: float = 25.0,
    omega_orbit: float = 0.25,
    z_ref: float = -60.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_ref = radius * np.cos(omega_orbit * t)
    y_ref = radius * np.sin(omega_orbit * t)
    z_ref_arr = np.full_like(t, z_ref, dtype=float)
    return x_ref, y_ref, z_ref_arr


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


def compute_metrics(
    data: dict[str, np.ndarray],
    true_bias: tuple[float, float, float] | None,
    radius: float = 25.0,
    omega_orbit: float = 0.25,
    z_ref: float = -60.0,
) -> dict[str, object]:
    t = data["t"]
    x_ref, y_ref, z_ref_arr = reference_trajectory(t, radius=radius, omega_orbit=omega_orbit, z_ref=z_ref)

    # Error de estimación EKF: ||p_ekf - p_true||
    est_dx = data["ekf_x"] - data["true_x"]
    est_dy = data["ekf_y"] - data["true_y"]
    est_dz = data["ekf_z"] - data["true_z"]
    ekf_err = np.sqrt(est_dx * est_dx + est_dy * est_dy + est_dz * est_dz)

    # Error de seguimiento de trayectoria: ||p_true - p_ref||
    trk_dx = data["true_x"] - x_ref
    trk_dy = data["true_y"] - y_ref
    trk_dz = data["true_z"] - z_ref_arr
    track_err = np.sqrt(trk_dx * trk_dx + trk_dy * trk_dy + trk_dz * trk_dz)

    bg_final = np.array([data["bg_x"][-1], data["bg_y"][-1], data["bg_z"][-1]], dtype=float)
    metrics: dict[str, object] = {
        "x_ref": x_ref,
        "y_ref": y_ref,
        "z_ref": z_ref_arr,
        "ekf_err": ekf_err,
        "ekf_err_mean": float(np.mean(ekf_err)),
        "ekf_err_max": float(np.max(ekf_err)),
        "ekf_err_final": float(ekf_err[-1]),
        "track_err": track_err,
        "track_err_mean": float(np.mean(track_err)),
        "track_err_max": float(np.max(track_err)),
        "track_err_final": float(track_err[-1]),
        "bg_final": bg_final,
    }

    if true_bias is not None:
        bg_true_arr = np.asarray(true_bias, dtype=float)
        bg_err_final = bg_true_arr - bg_final
        metrics["bg_err_final"] = bg_err_final
        metrics["bg_err_norm_final"] = float(np.linalg.norm(bg_err_final))

    return metrics


def plot_telemetry(
    data: dict[str, np.ndarray],
    true_bias: tuple[float, float, float] | None = (0.035, -0.025, 0.018),
    altitude_positive: bool = True,
    radius: float = 25.0,
    omega_orbit: float = 0.25,
    z_ref: float = -60.0,
    save_path: Path | None = None,
) -> None:
    t = data["t"]
    z_scale = -1.0 if altitude_positive else 1.0
    z_label = "Altitud (-Z) [m]" if altitude_positive else "Z (NED) [m]"

    true_z = z_scale * data["true_z"]
    ekf_z = z_scale * data["ekf_z"]
    metrics = compute_metrics(data, true_bias, radius=radius, omega_orbit=omega_orbit, z_ref=z_ref)
    ref_z_plot = z_scale * metrics["z_ref"]
    ekf_err = metrics["ekf_err"]
    track_err = metrics["track_err"]

    fig = plt.figure(figsize=(14, 9.8))
    fig.suptitle("Telemetría 6-DOF: Trayectoria, Bias del Giróscopo y Errores", fontsize=13)

    # 1. Trayectoria 3D
    ax_3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_3d.plot(data["true_x"], data["true_y"], true_z, label="Real (6-DOF)", linewidth=2.0)
    ax_3d.plot(data["ekf_x"], data["ekf_y"], ekf_z, label="Estimada (EKF12)", linestyle="--", linewidth=1.6)
    ax_3d.plot(metrics["x_ref"], metrics["y_ref"], ref_z_plot, label="Referencia", linestyle=":", linewidth=1.5)
    ax_3d.scatter([data["true_x"][0]], [data["true_y"][0]], [true_z[0]], marker="o", s=35, label="Inicio")
    ax_3d.set_title("Trayectoria 3D")
    ax_3d.set_xlabel("X [m]")
    ax_3d.set_ylabel("Y [m]")
    ax_3d.set_zlabel(z_label)
    ax_3d.legend(loc="best", fontsize=7.5)

    # 2. Vista 2D en plano X-Y
    ax_2d = fig.add_subplot(2, 2, 2)
    ax_2d.plot(data["true_x"], data["true_y"], label="Real (6-DOF)", linewidth=2.0)
    ax_2d.plot(data["ekf_x"], data["ekf_y"], label="Estimada (EKF12)", linestyle="--", linewidth=1.6)
    ax_2d.plot(metrics["x_ref"], metrics["y_ref"], label="Referencia", linestyle=":", linewidth=1.5)
    ax_2d.set_title("Plano Horizontal 2D (X-Y)")
    ax_2d.set_xlabel("X [m]")
    ax_2d.set_ylabel("Y [m]")
    ax_2d.axis("equal")
    ax_2d.grid(True, linestyle=":", alpha=0.6)
    ax_2d.legend(loc="best", fontsize=7.5)

    # 3. Convergencia del bias del giróscopo
    ax_bg = fig.add_subplot(2, 2, 3)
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

    # 4. Comparación: error de estimación EKF vs. error de seguimiento de trayectoria
    ax_err = fig.add_subplot(2, 2, 4)
    ax_err.plot(t, ekf_err, label="Error estimación EKF ||p_ekf - p_true||", color="tab:blue", linewidth=1.8)
    ax_err.plot(t, track_err, label="Error seguimiento ||p_true - p_ref||", color="tab:red", linestyle="--", linewidth=1.8)
    ax_err.set_title("Error de Estimación EKF vs. Seguimiento de Trayectoria")
    ax_err.set_xlabel("Tiempo t [s]")
    ax_err.set_ylabel("Error de posición [m]")
    ax_err.grid(True, linestyle=":", alpha=0.6)

    summary_lines = [
        f"EKF err final/medio: {metrics['ekf_err_final']:.3f} / {metrics['ekf_err_mean']:.3f} m",
        f"Seg. err final/medio: {metrics['track_err_final']:.3f} / {metrics['track_err_mean']:.3f} m",
    ]
    if "bg_err_final" in metrics:
        err_vec = metrics["bg_err_final"]
        err_norm = metrics["bg_err_norm_final"]
        summary_lines.extend([
            f"Bias err final (x,y,z): ({err_vec[0]:+.4f}, {err_vec[1]:+.4f}, {err_vec[2]:+.4f}) rad/s",
            f"||Bias err final||: {err_norm:.4f} rad/s",
        ])

    ax_err.text(
        0.03,
        0.96,
        "\n".join(summary_lines),
        transform=ax_err.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.45},
    )
    ax_err.legend(loc="lower right", fontsize=8)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)
        print(f"[+] Gráfica guardada en: {save_path}")

    print(
        f"[*] Error EKF -> final: {metrics['ekf_err_final']:.4f} m, "
        f"medio: {metrics['ekf_err_mean']:.4f} m, máx: {metrics['ekf_err_max']:.4f} m"
    )
    print(
        f"[*] Error seguimiento -> final: {metrics['track_err_final']:.4f} m, "
        f"medio: {metrics['track_err_mean']:.4f} m, máx: {metrics['track_err_max']:.4f} m"
    )
    if "bg_err_final" in metrics:
        err_vec = metrics["bg_err_final"]
        print(
            f"[*] Error final de bias (bg_true - bg_ekf): "
            f"x={err_vec[0]:+.6f}, y={err_vec[1]:+.6f}, z={err_vec[2]:+.6f} rad/s "
            f"(norma: {metrics['bg_err_norm_final']:.6f} rad/s)"
        )

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grafica trayectoria, bias del giróscopo y error EKF vs. seguimiento de trayectoria."
    )
    parser.add_argument("csv_file", nargs="?", default="vuelo.csv", help="Ruta al CSV de telemetría")
    parser.add_argument("--save", type=Path, default=None, help="Ruta opcional para guardar imagen (ej. vuelo.png)")
    parser.add_argument("--radius", type=float, default=25.0, help="Radio de trayectoria circular [m]")
    parser.add_argument("--omega-orbit", type=float, default=0.25, help="Velocidad angular orbital [rad/s]")
    parser.add_argument("--z-ref", type=float, default=-60.0, help="Coordenada Z de referencia en NED [m]")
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
        radius=args.radius,
        omega_orbit=args.omega_orbit,
        z_ref=args.z_ref,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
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


def compute_metrics(
    data: dict[str, np.ndarray],
    true_bias: tuple[float, float, float] | None,
) -> dict[str, object]:
    dx = data["ekf_x"] - data["true_x"]
    dy = data["ekf_y"] - data["true_y"]
    dz = data["ekf_z"] - data["true_z"]
    pos_err = np.sqrt(dx * dx + dy * dy + dz * dz)

    bg_final = np.array([data["bg_x"][-1], data["bg_y"][-1], data["bg_z"][-1]], dtype=float)
    metrics: dict[str, object] = {
        "pos_err": pos_err,
        "pos_err_mean": float(np.mean(pos_err)),
        "pos_err_max": float(np.max(pos_err)),
        "pos_err_final": float(pos_err[-1]),
        "bg_final": bg_final,
    }

    if true_bias is not None:
        bg_true_arr = np.asarray(true_bias, dtype=float)
        bg_err_final = bg_true_arr - bg_final
        metrics["bg_err_final"] = bg_err_final
        metrics["bg_err_norm_final"] = float(np.linalg.norm(bg_err_final))

    return metrics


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
    metrics = compute_metrics(data, true_bias)
    pos_err = metrics["pos_err"]

    fig = plt.figure(figsize=(14, 9.5))
    fig.suptitle("Telemetría 6-DOF: Trayectoria, Bias del Giróscopo y Error EKF", fontsize=13)

    # 1. Trayectoria 3D
    ax_3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_3d.plot(data["true_x"], data["true_y"], true_z, label="Real (6-DOF)", linewidth=2.0)
    ax_3d.plot(data["ekf_x"], data["ekf_y"], ekf_z, label="Estimada (EKF12)", linestyle="--", linewidth=1.6)
    ax_3d.scatter([data["true_x"][0]], [data["true_y"][0]], [true_z[0]], marker="o", s=35, label="Inicio")
    ax_3d.set_title("Trayectoria 3D")
    ax_3d.set_xlabel("X [m]")
    ax_3d.set_ylabel("Y [m]")
    ax_3d.set_zlabel(z_label)
    ax_3d.legend(loc="best", fontsize=8)

    # 2. Vista 2D en plano X-Y
    ax_2d = fig.add_subplot(2, 2, 2)
    ax_2d.plot(data["true_x"], data["true_y"], label="Real (6-DOF)", linewidth=2.0)
    ax_2d.plot(data["ekf_x"], data["ekf_y"], label="Estimada (EKF12)", linestyle="--", linewidth=1.6)
    ax_2d.set_title("Plano Horizontal 2D (X-Y)")
    ax_2d.set_xlabel("X [m]")
    ax_2d.set_ylabel("Y [m]")
    ax_2d.axis("equal")
    ax_2d.grid(True, linestyle=":", alpha=0.6)
    ax_2d.legend(loc="best", fontsize=8)

    # 3. Convergencia del bias del giróscopo
    ax_bg = fig.add_subplot(2, 2, 3)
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

    # 4. Error de posición [m] y resumen de error final del bias
    ax_err = fig.add_subplot(2, 2, 4)
    ax_err.plot(t, pos_err, label="Error de posición ||p_ekf - p_true||", color="tab:red", linewidth=1.8)
    ax_err.set_title("Error de Posición EKF y Error Final de Bias")
    ax_err.set_xlabel("Tiempo t [s]")
    ax_err.set_ylabel("Error de posición [m]")
    ax_err.grid(True, linestyle=":", alpha=0.6)

    summary_lines = [
        f"Pos err final: {metrics['pos_err_final']:.3f} m",
        f"Pos err medio: {metrics['pos_err_mean']:.3f} m",
    ]
    if "bg_err_final" in metrics:
        err_vec = metrics["bg_err_final"]
        err_norm = metrics["bg_err_norm_final"]
        summary_lines.extend([
            f"Bias err final (x,y,z): ({err_vec[0]:+.4f}, {err_vec[1]:+.4f}, {err_vec[2]:+.4f}) rad/s",
            f"||Bias err final||: {err_norm:.4f} rad/s",
        ])

    ax_err.text(
        0.03,
        0.96,
        "\n".join(summary_lines),
        transform=ax_err.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.45},
    )
    ax_err.legend(loc="lower right", fontsize=8)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150)
        print(f"[+] Gráfica guardada en: {save_path}")

    print(f"[*] Error de posición final: {metrics['pos_err_final']:.4f} m (máx: {metrics['pos_err_max']:.4f} m)")
    if "bg_err_final" in metrics:
        err_vec = metrics["bg_err_final"]
        print(
            f"[*] Error final de bias (bg_true - bg_ekf): "
            f"x={err_vec[0]:+.6f}, y={err_vec[1]:+.6f}, z={err_vec[2]:+.6f} rad/s "
            f"(norma: {metrics['bg_err_norm_final']:.6f} rad/s)"
        )

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grafica trayectoria 3D/2D, bias del giróscopo y error de posición desde CSV."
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
