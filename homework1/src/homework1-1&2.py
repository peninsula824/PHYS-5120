import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

def run_pendulum_simulation():
    # ------------------------------------------------------------------------------
    # 物理系统参数（单摆）
    # ------------------------------------------------------------------------------
    pendulum_length = 2.5  # 摆长
    grav_accel = 9.81      # 重力加速度
    init_angle_deg = 2.5   # 初始摆角
    init_angle_rad = np.deg2rad(init_angle_deg)  # 初始摆角
    init_angular_vel = 0.0 # 初始角速度

    # ------------------------------------------------------------------------------
    # 时间离散化参数
    # ------------------------------------------------------------------------------
    theo_period = 2 * np.pi * np.sqrt(pendulum_length / grav_accel)  # 理论周期
    time_step = 0.003172                                            # 时间步长
    total_sim_time = 50 * theo_period                               # 总模拟时间
    num_time_steps = int(total_sim_time / time_step)                # 总时间步数

    # ------------------------------------------------------------------------------
    # 初始化数值解数组
    # ------------------------------------------------------------------------------
    time_array = np.linspace(0, total_sim_time, num_time_steps)  # 时间轴数组
    numerical_theta = np.zeros(num_time_steps)                   # 数值解：摆角
    angular_vel = np.zeros(num_time_steps)                       # 数值解：角速度

    # 应用初始条件
    numerical_theta[0] = init_angle_rad
    angular_vel[0] = init_angular_vel

    # ------------------------------------------------------------------------------
    # Velocity Verlet 积分算法
    # ------------------------------------------------------------------------------
    for i in range(num_time_steps - 1):
        # 当前时刻的角加速度
        current_accel = - (grav_accel / pendulum_length) * numerical_theta[i]
        # 更新下一时刻的摆角
        numerical_theta[i+1] = (
            numerical_theta[i]   # 当前摆角
            + angular_vel[i] * time_step   # 当前速度×时间步长
            + 0.5 * current_accel * time_step**2   # 0.5×当前加速度×时间步长²
        )
        # 下一时刻的角加速度
        next_accel = - (grav_accel / pendulum_length) * numerical_theta[i+1]
        # 更新下一时刻的角速度
        angular_vel[i+1] = (
            angular_vel[i]   # 当前角速度
            + 0.5 * (current_accel + next_accel) * time_step  # 0.5×（当前+下一时刻加速度）×时间步长
        )

    # ------------------------------------------------------------------------------
    # 解析解（简谐运动）
    # ------------------------------------------------------------------------------
    analytical_theta = init_angle_rad * np.cos(np.sqrt(grav_accel / pendulum_length) * time_array)

    # ------------------------------------------------------------------------------
    # 从数值解中提取周期
    # ------------------------------------------------------------------------------
    peak_indices, _ = find_peaks(numerical_theta)  # 检测摆角的峰值
    if len(peak_indices) > 2:
        peak_time_points = time_array[peak_indices]  # 峰值对应的时间点
        num_period = np.mean(np.diff(peak_time_points))  # 数值周期
    else:
        num_period = theo_period

    # 计算周期差异（用于标题和输出）
    period_diff = abs(num_period - theo_period)
    relative_error = (period_diff / theo_period) * 100  # 相对误差

    # ------------------------------------------------------------------------------
    # 数值解（Velocity Verlet）
    # ------------------------------------------------------------------------------
    plt.figure(figsize=(15, 6))
    plt.plot(
        time_array,
        np.rad2deg(numerical_theta),  # 将弧度转换为度
        label="Numerical (Velocity Verlet)",
        linewidth=1.5,
        color="#1f77b4"  # 蓝色
    )

    # 范围
    display_time = 10 * theo_period
    plt.xlim(0, display_time)
    plt.xticks(np.arange(0, display_time + 1, 2))  # x轴刻度间隔：2秒
    plt.ylim(-init_angle_deg - 0.5, init_angle_deg + 0.5)  # y轴范围

    # 图表标注
    plt.xlabel("Time (seconds)", fontsize=10)
    plt.ylabel("Angle (degrees)", fontsize=10)
    plt.title(
        "Linear Pendulum Motion: Numerical Solution (Velocity Verlet)\n"
        f"(Displaying First 10 Periods) | Numerical Period: {num_period:.6f} s\n"
        f"Theoretical Period: {theo_period:.6f} s | Difference: {period_diff:.6f} s",
        fontsize=12,
        pad=15
    )
    plt.legend(fontsize=10, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.7)  # 网格线
    plt.tight_layout()  # 自动调整布局
    plt.show()

    # ------------------------------------------------------------------------------
    # 解析解（简谐运动）
    # ------------------------------------------------------------------------------
    plt.figure(figsize=(15, 6))
    plt.plot(
        time_array,
        np.rad2deg(analytical_theta),  # 将弧度转换为度
        label="Analytical",
        linewidth=1.5,
        color="#FF8C00"  # 橙色
    )

    plt.xlim(0, display_time)
    plt.xticks(np.arange(0, display_time + 1, 2))
    plt.ylim(-init_angle_deg - 0.5, init_angle_deg + 0.5)

    # 图表标注
    plt.xlabel("Time (seconds)", fontsize=10)
    plt.ylabel("Angle (degrees)", fontsize=10)
    plt.title(
        'Linear Pendulum Motion: Analytical Solution (Simple Harmonic Motion)\n'
        f"(Displaying First 10 Periods) | Theoretical Period: {theo_period:.6f} s",
        fontsize=12,
        pad=15
    )
    plt.legend(fontsize=10, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------------------
    # 数值解与解析解的绝对误差
    # ------------------------------------------------------------------------------
    absolute_error = np.abs(numerical_theta - analytical_theta)  # 瞬时绝对误差
    max_abs_error = np.max(absolute_error)  # 最大绝对误差
    plt.figure(figsize=(15, 6))
    plt.plot(
        time_array,
        np.rad2deg(absolute_error),  # 将弧度误差转换为度
        linewidth=0.8,
        color="#FF5733"  # 橙色
    )

    plt.xlim(0, display_time)
    plt.xticks(np.arange(0, display_time + 1, 2))

    # 标注
    plt.xlabel("Time (seconds)", fontsize=10)
    plt.ylabel("Absolute Error (degrees)", fontsize=10)
    plt.title(
        'Error Between Numerical and Analytical Solutions\n'
        f"(Displaying First 10 Periods) | Max Absolute Error: {np.rad2deg(max_abs_error):.6f} Degrees\n"
        f"Relative Error (Period): {relative_error:.4f}%",
        fontsize=12,
        pad=15
    )
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------------------
    print("-" * 50)
    print("Simulation Results")
    print("-" * 50)
    print(f"Theoretical period: {theo_period:.6f} seconds")
    print(f"Numerical period (from peaks): {num_period:.6f} seconds")
    print(f"Period difference: {period_diff:.6f} seconds")
    print(f"Relative error: {relative_error:.4f}%")
    print(f"Maximum absolute error: {np.rad2deg(max_abs_error):.6f} degrees")
    print("-" * 50)


# This block ensures that the simulation runs only when the script is executed directly
if __name__ == "__main__":
    run_pendulum_simulation()