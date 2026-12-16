#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

using Vec3 = std::array<double, 3>;
using Quat = std::array<double, 4>; // [w, x, y, z]
using Mat3 = std::array<Vec3, 3>;

constexpr double kGravity = 9.81;

inline double clamp_val(double v, double lo, double hi) {
    return std::max(lo, std::min(v, hi));
}

inline Vec3 clamp_vec(const Vec3& v, double max_abs) {
    return {
        clamp_val(v[0], -max_abs, max_abs),
        clamp_val(v[1], -max_abs, max_abs),
        clamp_val(v[2], -max_abs, max_abs),
    };
}

inline Vec3 vec_add(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline Vec3 vec_sub(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 vec_scale(const Vec3& v, double s) {
    return {v[0] * s, v[1] * s, v[2] * s};
}

inline Vec3 vec_mul_elem(const Vec3& a, const Vec3& b) {
    return {a[0] * b[0], a[1] * b[1], a[2] * b[2]};
}

inline double vec_norm(const Vec3& v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

inline Vec3 vec_cross(const Vec3& a, const Vec3& b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

inline Vec3 mat_vec_mul(const Mat3& m, const Vec3& v) {
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    };
}

inline Quat quat_normalize(const Quat& q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-12) return {1.0, 0.0, 0.0, 0.0};
    return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

inline Quat quat_conjugate(const Quat& q) {
    return {q[0], -q[1], -q[2], -q[3]};
}

inline Quat quat_multiply(const Quat& a, const Quat& b) {
    return {
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}

inline Mat3 quat_to_rot_matrix(const Quat& q_in) {
    const Quat q = quat_normalize(q_in);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {{
        {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)},
        {2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)},
        {2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)},
    }};
}

inline Quat quat_from_two_vectors(const Vec3& from_v, const Vec3& to_v) {
    const double nf = vec_norm(from_v);
    const double nt = vec_norm(to_v);
    if (nf < 1e-12 || nt < 1e-12) return {1.0, 0.0, 0.0, 0.0};

    const Vec3 u = vec_scale(from_v, 1.0 / nf);
    const Vec3 v = vec_scale(to_v, 1.0 / nt);
    const double dot = clamp_val(u[0] * v[0] + u[1] * v[1] + u[2] * v[2], -1.0, 1.0);

    if (dot > 1.0 - 1e-9) {
        return {1.0, 0.0, 0.0, 0.0};
    }
    if (dot < -1.0 + 1e-9) {
        Vec3 ortho = (std::abs(u[0]) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        Vec3 axis = vec_cross(u, ortho);
        const double na = vec_norm(axis);
        axis = vec_scale(axis, 1.0 / na);
        return quat_normalize({0.0, axis[0], axis[1], axis[2]});
    }

    const Vec3 c = vec_cross(u, v);
    return quat_normalize({1.0 + dot, c[0], c[1], c[2]});
}

inline Quat quat_derivative(const Quat& q, const Vec3& omega) {
    const Quat wq{0.0, omega[0], omega[1], omega[2]};
    const Quat dq = quat_multiply(q, wq);
    return {0.5 * dq[0], 0.5 * dq[1], 0.5 * dq[2], 0.5 * dq[3]};
}

struct TrajectorySetpoint {
    Vec3 pos_ref;
    Vec3 vel_ref;
    double yaw_ref_rad;
};

// Trayectoria circular suave a 60 m de altitud en marco NED (z negativo = arriba)
inline TrajectorySetpoint get_trajectory(double t) {
    const double radius = 25.0;
    const double omega_orbit = 0.25; // rad/s
    const double z_alt = -60.0;

    return {
        {radius * std::cos(omega_orbit * t), radius * std::sin(omega_orbit * t), z_alt},
        {-radius * omega_orbit * std::sin(omega_orbit * t), radius * omega_orbit * std::cos(omega_orbit * t), 0.0},
        omega_orbit * t + 1.57079632679,
    };
}

class PositionController {
public:
    PositionController(Vec3 kp_pos, Vec3 kp_vel, double max_thrust, double min_thrust = 0.0)
        : kp_pos_(kp_pos), kp_vel_(kp_vel), max_thrust_(max_thrust), min_thrust_(min_thrust) {}

    // Devuelve [empuje_magnitud, cuaternión_objetivo]
    std::pair<double, Quat> compute_guidance(
        const Vec3& pos,
        const Vec3& vel,
        double mass,
        double linear_drag_coeff,
        const TrajectorySetpoint& sp
    ) const {
        const Vec3 pos_err = vec_sub(sp.pos_ref, pos);
        const Vec3 vel_err = vec_sub(sp.vel_ref, vel);

        // Aceleración deseada en marco inercial (NED)
        const Vec3 accel_cmd = vec_add(vec_mul_elem(kp_pos_, pos_err), vec_mul_elem(kp_vel_, vel_err));

        // Compensación de gravedad y arrastre estimado: F_req = m * (a_cmd - g) - F_drag_est
        const Vec3 gravity_ned{0.0, 0.0, kGravity};
        const Vec3 drag_est_ned = vec_scale(vel, -linear_drag_coeff);
        const Vec3 force_req_ned = vec_sub(
            vec_scale(vec_sub(accel_cmd, gravity_ned), mass),
            drag_est_ned
        );

        const double req_norm = vec_norm(force_req_ned);
        const double thrust = clamp_val(req_norm, min_thrust_, max_thrust_);

        // Alinear eje +X del cuerpo con el vector de fuerza requerido en NED
        const Vec3 body_x{1.0, 0.0, 0.0};
        const Quat q_align = quat_from_two_vectors(body_x, force_req_ned);

        // Rotación adicional de yaw alrededor del eje Z inercial
        const double half_yaw = 0.5 * sp.yaw_ref_rad;
        const Quat q_yaw{std::cos(half_yaw), 0.0, 0.0, std::sin(half_yaw)};

        return {thrust, quat_normalize(quat_multiply(q_yaw, q_align))};
    }

private:
    Vec3 kp_pos_;
    Vec3 kp_vel_;
    double max_thrust_;
    double min_thrust_;
};

class AttitudePIDController {
public:
    AttitudePIDController(Vec3 kp, Vec3 ki, Vec3 kd, double max_torque, double i_limit = 2.0)
        : kp_(kp), ki_(ki), kd_(kd), max_torque_(max_torque), i_limit_(i_limit) {}

    Vec3 compute_torque(const Quat& q_cur_in, const Vec3& omega_cur, const Quat& q_tgt_in, double dt) {
        const Quat q_cur = quat_normalize(q_cur_in);
        const Quat q_tgt = quat_normalize(q_tgt_in);

        Quat q_err = quat_multiply(q_tgt, quat_conjugate(q_cur));
        if (q_err[0] < 0.0) {
            q_err = {-q_err[0], -q_err[1], -q_err[2], -q_err[3]};
        }

        const Vec3 att_err{2.0 * q_err[1], 2.0 * q_err[2], 2.0 * q_err[3]};
        integral_err_ = clamp_vec(vec_add(integral_err_, vec_scale(att_err, dt)), i_limit_);

        const Vec3 p_term = vec_mul_elem(kp_, att_err);
        const Vec3 i_term = vec_mul_elem(ki_, integral_err_);
        const Vec3 d_term = vec_scale(vec_mul_elem(kd_, omega_cur), -1.0);

        return clamp_vec(vec_add(vec_add(p_term, i_term), d_term), max_torque_);
    }

private:
    Vec3 kp_;
    Vec3 ki_;
    Vec3 kd_;
    double max_torque_;
    double i_limit_;
    Vec3 integral_err_{0.0, 0.0, 0.0};
};

class Sim6DOF {
public:
    Sim6DOF(double mass, Vec3 inertia_diag, double linear_drag_coeff = 0.25)
        : mass_(mass), inertia_(inertia_diag), drag_coeff_(linear_drag_coeff) {}

    void step(double thrust_body_x, const Vec3& ctrl_torque, double dt, int step_idx) {
        const Mat3 r_bi = quat_to_rot_matrix(q_);

        // Perturbación externa suave
        const Vec3 dist_torque{
            0.20 * std::sin(0.04 * step_idx),
            0.20 * std::cos(0.03 * step_idx),
            0.10 * std::sin(0.02 * step_idx),
        };

        const Vec3 thrust_ned = mat_vec_mul(r_bi, {thrust_body_x, 0.0, 0.0});
        const Vec3 drag_ned = vec_scale(vel_, -drag_coeff_);
        const Vec3 gravity_ned{0.0, 0.0, kGravity};

        const Vec3 accel_ned = vec_add(
            vec_scale(vec_add(thrust_ned, drag_ned), 1.0 / mass_),
            gravity_ned
        );

        // Ecuación de Euler rotacional: J * dw/dt = tau - w x (J * w)
        const Vec3 jw = vec_mul_elem(inertia_, omega_);
        const Vec3 gyro = vec_cross(omega_, jw);
        const Vec3 total_torque = vec_add(ctrl_torque, dist_torque);
        const Vec3 omega_dot{
            (total_torque[0] - gyro[0]) / inertia_[0],
            (total_torque[1] - gyro[1]) / inertia_[1],
            (total_torque[2] - gyro[2]) / inertia_[2],
        };

        vel_ = vec_add(vel_, vec_scale(accel_ned, dt));
        pos_ = vec_add(pos_, vec_scale(vel_, dt));
        omega_ = vec_add(omega_, vec_scale(omega_dot, dt));

        const Quat dq = quat_derivative(q_, omega_);
        q_ = quat_normalize({
            q_[0] + dq[0] * dt,
            q_[1] + dq[1] * dt,
            q_[2] + dq[2] * dt,
            q_[3] + dq[3] * dt,
        });
    }

    double mass() const { return mass_; }
    double drag_coeff() const { return drag_coeff_; }
    const Vec3& pos() const { return pos_; }
    const Vec3& vel() const { return vel_; }
    const Quat& q() const { return q_; }
    const Vec3& omega() const { return omega_; }

private:
    double mass_;
    Vec3 inertia_;
    double drag_coeff_;

    Vec3 pos_{25.0, 0.0, -50.0};
    Vec3 vel_{0.0, 5.0, 0.0};
    Quat q_{1.0, 0.0, 0.0, 0.0};
    Vec3 omega_{0.0, 0.0, 0.0};
};

int main() {
    constexpr double kDuration = 12.0;
    constexpr double kDt = 0.01;
    const int kSteps = static_cast<int>(kDuration / kDt);

    Sim6DOF sim(10.0, {0.35, 0.70, 0.70}, 0.25);
    PositionController pos_ctrl({1.8, 1.8, 2.2}, {2.4, 2.4, 2.8}, 250.0, 0.0);
    AttitudePIDController att_ctrl({7.0, 9.0, 9.0}, {0.6, 0.8, 0.8}, {2.5, 3.2, 3.2}, 20.0);

    std::cout << "t(s)   | x_m     y_m     alt_m  | pos_err_m | thrust_N\n";
    std::cout << "---------------------------------------------------------\n";

    for (int i = 0; i < kSteps; ++i) {
        const double t = i * kDt;
        const TrajectorySetpoint sp = get_trajectory(t);

        const auto [thrust_cmd, q_target] = pos_ctrl.compute_guidance(
            sim.pos(), sim.vel(), sim.mass(), sim.drag_coeff(), sp
        );
        const Vec3 torque_cmd = att_ctrl.compute_torque(sim.q(), sim.omega(), q_target, kDt);
        sim.step(thrust_cmd, torque_cmd, kDt, i);

        if (i % static_cast<int>(1.0 / kDt) == 0 || i == kSteps - 1) {
            const double err_m = vec_norm(vec_sub(sp.pos_ref, sim.pos()));
            std::cout << std::fixed << std::setprecision(2)
                      << std::setw(6) << t << " | "
                      << std::setw(7) << sim.pos()[0] << " "
                      << std::setw(7) << sim.pos()[1] << " "
                      << std::setw(6) << -sim.pos()[2] << " | "
                      << std::setw(9) << err_m << " | "
                      << std::setw(8) << thrust_cmd << "\n";
        }
    }

    return 0;
}
g++ -std=c++20 -O2 sim_6dof.cpp -o sim_6dof && ./sim_6dof
 &