import numpy as np


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiplica dos cuaterniones [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugado de un cuaternión [w, x, y, z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """Convierte cuaternión unitario [w, x, y, z] a matriz de rotación cuerpo -> inercial."""
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=float)


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convierte ángulos de Euler (radianes, convención ZYX) a cuaternión [w, x, y, z]."""
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=float)


def quat_derivative(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Derivada temporal del cuaternión dada la velocidad angular en marco cuerpo."""
    omega_quat = np.array([0.0, omega[0], omega[1], omega[2]], dtype=float)
    return 0.5 * quat_multiply(q, omega_quat)


class AttitudePIDController:
    """Controlador PID de actitud sobre error de cuaternión y tasa angular."""

    def __init__(
        self,
        kp: np.ndarray,
        ki: np.ndarray,
        kd: np.ndarray,
        max_torque: np.ndarray,
        integral_limit: float = 2.0,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_torque = max_torque
        self.integral_limit = integral_limit
        self.integral_err = np.zeros(3, dtype=float)

    def reset(self):
        self.integral_err.fill(0.0)

    def compute_torque(
        self,
        q_current: np.ndarray,
        omega_current: np.ndarray,
        q_target: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        q_current = q_current / np.linalg.norm(q_current)
        q_target = q_target / np.linalg.norm(q_target)

        # Error de actitud: q_err = q_target * conj(q_current)
        q_err = quat_multiply(q_target, quat_conjugate(q_current))
        if q_err[0] < 0.0:
            q_err = -q_err  # Camino más corto en SO(3)

        # Error angular aproximado para ángulos pequeños/moderados
        att_error = 2.0 * q_err[1:4]

        # Integración con anti-windup simple
        self.integral_err = np.clip(
            self.integral_err + att_error * dt,
            -self.integral_limit,
            self.integral_limit,
        )

        # Término derivativo usando tasa angular negativa (evita "derivative kick")
        torque_cmd = (
            self.kp * att_error
            + self.ki * self.integral_err
            - self.kd * omega_current
        )
        return np.clip(torque_cmd, -self.max_torque, self.max_torque)


class Sim6DOF:
    """Simulador 6-DOF simplificado en marco inercial (NED: x=Norte, y=Este, z=Abajo)."""

    def __init__(self, mass: float = 12.0, inertia_diag: np.ndarray = np.array([0.4, 0.8, 0.8])):
        self.mass = mass
        self.J = np.diag(inertia_diag)
        self.J_inv = np.diag(1.0 / inertia_diag)
        self.gravity_inertial = np.array([0.0, 0.0, 9.81], dtype=float)  # +Z hacia abajo en NED

        # Estado: posición, velocidad (inercial), cuaternión, velocidad angular (cuerpo)
        self.pos = np.array([0.0, 0.0, -50.0], dtype=float)  # 50 m de altitud
        self.vel = np.array([20.0, 0.0, 0.0], dtype=float)
        self.q = rpy_to_quat(np.deg2rad(15.0), np.deg2rad(-10.0), np.deg2rad(5.0))
        self.omega = np.array([0.25, -0.20, 0.15], dtype=float)  # rad/s

    def step(self, thrust_body_x: float, ctrl_torque: np.ndarray, dt: float, step_idx: int):
        R_bi = quat_to_rot_matrix(self.q)

        # Perturbación externa periódica (ráfaga/desbalance)
        dist_torque = np.array([
            0.35 * np.sin(0.05 * step_idx),
            0.25 * np.cos(0.03 * step_idx),
            0.15 * np.sin(0.02 * step_idx),
        ])

        # Arrastre lineal sencillo proporcional a la velocidad
        drag_inertial = -0.15 * self.vel

        # Fuerza total en marco inercial
        thrust_inertial = R_bi @ np.array([thrust_body_x, 0.0, 0.0])
        accel_inertial = (thrust_inertial + drag_inertial) / self.mass + self.gravity_inertial

        # Ecuación de Euler rotacional: J * dw/dt = tau - w x (J * w)
        total_torque = ctrl_torque + dist_torque
        gyro_term = np.cross(self.omega, self.J @ self.omega)
        omega_dot = self.J_inv @ (total_torque - gyro_term)

        # Integración semi-implícita / RK2 ligera
        self.vel += accel_inertial * dt
        self.pos += self.vel * dt
        self.omega += omega_dot * dt
        self.q += quat_derivative(self.q, self.omega) * dt
        self.q /= np.linalg.norm(self.q)


def run_simulation(duration_s: float = 10.0, dt: float = 0.01):
    sim = Sim6DOF()
    controller = AttitudePIDController(
        kp=np.array([6.0, 8.0, 8.0]),
        ki=np.array([0.5, 0.8, 0.8]),
        kd=np.array([2.2, 3.0, 3.0]),
        max_torque=np.array([15.0, 15.0, 15.0]),
    )

    # Actitud objetivo: nivelada con leve viraje de 10 deg en yaw
    q_target = rpy_to_quat(np.deg2rad(0.0), np.deg2rad(0.0), np.deg2rad(10.0))
    steps = int(duration_s / dt)

    print("t(s)   | alt_m  | vx(m/s) | wx(rad/s) wy(rad/s) wz(rad/s) | |tau|(Nm)")
    print("-" * 72)

    for i in range(steps):
        t = i * dt
        torque = controller.compute_torque(sim.q, sim.omega, q_target, dt)
        # Empuje de crucero compensando arrastre y parte de sustentación/empuje axial
        thrust_x = 120.0
        sim.step(thrust_x, torque, dt, i)

        if i % int(1.0 / dt) == 0 or i == steps - 1:
            alt = -sim.pos[2]
            wx, wy, wz = sim.omega
            tau_norm = np.linalg.norm(torque)
            print(
                f"{t:6.2f} | {alt:6.1f} | {sim.vel[0]:7.2f} | "
                f"{wx:+8.3f} {wy:+8.3f} {wz:+8.3f} | {tau_norm:8.2f}"
            )


if __name__ == "__main__":
    run_simulation()
