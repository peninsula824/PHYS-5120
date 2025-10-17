import numpy as np
import matplotlib.pyplot as plt


def run_simulation(time_step, total_time, initial_theta, initial_omega, pendulum_length, grav_accel, m):
    """
    对非线性摆运行速度 Verlet 模拟。

    返回:
        元组: 时间矩阵、能量矩阵
    """
    num_steps = int(total_time / time_step)
    t = np.linspace(0, total_time, num_steps)
    theta = np.zeros(num_steps)
    omega = np.zeros(num_steps)

    # 设置初始状态
    theta[0] = initial_theta
    omega[0] = initial_omega

    # 速度 Verlet 积分
    for n in range(num_steps - 1):
        a_n = -(grav_accel / pendulum_length) * np.sin(theta[n])
        theta[n + 1] = theta[n] + omega[n] * time_step + 0.5 * a_n * time_step ** 2
        a_n1 = -(grav_accel / pendulum_length) * np.sin(theta[n + 1])
        omega[n + 1] = omega[n] + 0.5 * (a_n + a_n1) * time_step

    # 模拟完成后计算能量以获得效率
    kinetic_energy = 0.5 * m * (pendulum_length * omega) ** 2
    potential_energy = m * grav_accel * pendulum_length * (1 - np.cos(theta))
    total_energy = kinetic_energy + potential_energy

    return t, total_energy


def main():
    """
    Main function to set up and run the simulation, then visualize the results.
    """
    # 1. 参数和设置
    # --- Physical Parameters ---
    pendulum_length = 2.5  # 摆长 (m)
    grav_accel = 9.81  # 重力加速度 (m/s^2)
    m = 1.0  # 质量 (kg)
    init_angle_deg = 125.0  # 初始角度 (degrees)
    init_angle_rad = np.deg2rad(init_angle_deg)
    init_angular_vel = 0.0  # 初角速度 (rad/s)

    # --- 模拟 ---
    # 估计持续时间的非线性周期
    T_linear = 2 * np.pi * np.sqrt(pendulum_length / grav_accel)
    T_nonlinear_approx = T_linear * (1 + init_angle_rad ** 2 / 16)
    total_time = 15 * T_nonlinear_approx

    # 测试能量漂移的时间步骤
    base_time_step = 0.01
    time_steps = [base_time_step * factor for factor in [1, 2, 4, 8, 16, 32]]

    # --- 精确的能量计算 ---
    E_exact = m * grav_accel * pendulum_length * (1 - np.cos(init_angle_rad))

    # 2. 运行模拟并存储结果
    results = []
    print("Running simulations...")
    for time_step in time_steps:
        t, energy = run_simulation(time_step, total_time, init_angle_rad, init_angular_vel, pendulum_length, grav_accel,
                                   m)
        final_drift = (energy[-1] - E_exact) / E_exact * 100
        results.append({'time_step': time_step, 'time': t, 'energy': energy, 'drift': final_drift})
        print(f"Time step {time_step:.4f} s: Final energy drift = {final_drift:+.4f}%")
    print("-" * 40)

    # 3. 可视化
    # --- 包含两个子图的图形：时间序列，漂移 ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12), gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('Energy Conservation Analysis of Velocity Verlet for a Nonlinear Pendulum', fontsize=18)

    # ---  1: 能量与时间关系 ---
    colors = plt.cm.viridis(np.linspace(0, 1, len(time_steps)))
    for i, res in enumerate(results):
        ax1.plot(res['time'], res['energy'], label=f'time_step = {res["time_step"]:.4f} s', color=colors[i],
                 linewidth=1.5)

    ax1.axhline(y=E_exact, color='r', linestyle='--', linewidth=2, label='Exact Energy')
    ax1.set_title('Total Energy Over Time for Various Time Steps', fontsize=14)
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Energy (J)', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)

    # --- 找到全局最小/最大能量 ---
    min_energy_val = min(res['energy'].min() for res in results)
    max_energy_val = max(res['energy'].max() for res in results)
    buffer = (max_energy_val - min_energy_val) * 0.1
    y_min = min_energy_val - buffer
    y_max = max_energy_val + buffer
    ax1.set_ylim(y_min, y_max)

    # ---  2: 最终能量漂移与时间步长 ---
    time_step_values = [res['time_step'] for res in results]
    drifts = [res['drift'] for res in results]

    ax2.plot(time_step_values, drifts, 'o-', color='crimson', markersize=8)
    ax2.set_title('Final Energy Drift vs. Time Step', fontsize=14)
    ax2.set_xlabel('Time Step (s)', fontsize=12)
    ax2.set_ylabel('Energy Drift (%)', fontsize=12)
    ax2.set_xscale('log')
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_filename = 'pendulum_energy_analysis.png'
    plt.savefig(output_filename, dpi=300)
    print(f"Plot saved as '{output_filename}'")

    plt.show()


if __name__ == "__main__":
    main()