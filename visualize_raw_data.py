import os
import numpy as np
import matplotlib.pyplot as plt

def visualize_trajectory(data_dir="4.7sjusvdata1_8d", traj_id=1, dt=0.1):
    """
    可视化指定编号的 USV 状态与推力数据
    """
    state_path = os.path.join(data_dir, f"sjstate{traj_id}.npy")
    input_path = os.path.join(data_dir, f"sjinput{traj_id}.npy")

    if not os.path.exists(state_path) or not os.path.exists(input_path):
        print(f"❌ 找不到轨迹编号 {traj_id} 的数据文件！请检查路径：\n{state_path}\n{input_path}")
        return

    # 加载数据
    # states shape: (N, 8) -> [x, y, psi, u, v, r, cos_psi, sin_psi]
    # inputs shape: (N, 2) -> [T_L, T_R]
    states = np.load(state_path)
    inputs = np.load(input_path)

    # 检查数据长度是否对齐
    min_len = min(len(states), len(inputs))
    states = states[:min_len]
    inputs = inputs[:min_len]

    # 生成时间轴
    time_axis = np.arange(min_len) * dt

    # 提取物理量
    x, y, psi = states[:, 0], states[:, 1], states[:, 2]
    u, v, r = states[:, 3], states[:, 4], states[:, 5]
    t_l, t_r = inputs[:, 0], inputs[:, 1]

    # ==========================================
    # 开始绘制高规格的 2x2 多子图面板
    # ==========================================
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), facecolor='#f4f4f9')
    fig.suptitle(f"USV Raw Data Visualization (Trajectory ID: {traj_id})", fontsize=18, fontweight='bold')

    # 子图 1：X-Y 俯视轨迹图
    ax1 = axs[0, 0]
    ax1.plot(x, y, 'b-', linewidth=2, label='Path')
    ax1.scatter(x[0], y[0], c='green', s=100, marker='o', label='Start')  # 起点
    ax1.scatter(x[-1], y[-1], c='red', s=100, marker='X', label='End')    # 终点
    ax1.set_title("X-Y Spatial Trajectory", fontsize=14)
    ax1.set_xlabel("X Position (m)")
    ax1.set_ylabel("Y Position (m)")
    ax1.axis('equal')  # 保证 XY 比例一致，轨迹不变形
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # 子图 2：双发推力曲线 (T_L, T_R)
    ax2 = axs[0, 1]
    ax2.plot(time_axis, t_l, 'r-', linewidth=2, label='Left Thrust (T_L)')
    ax2.plot(time_axis, t_r, 'b--', linewidth=2, label='Right Thrust (T_R)')
    ax2.set_title("Control Inputs (Thrust) over Time", fontsize=14)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Thrust Command")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    # 子图 3：本体速度响应 (u, v, r)
    ax3 = axs[1, 0]
    ax3.plot(time_axis, u, 'g-', linewidth=2, label='Surge Vel (u)')
    ax3.plot(time_axis, v, 'm-', linewidth=2, label='Sway Vel (v)')
    
    # 因为角速度 r 的数值通常比较小，我们可以把它放大 10 倍显示，方便看趋势
    ax3.plot(time_axis, r * 10, 'k--', linewidth=2, label='Yaw Rate (r) x 10')
    
    ax3.set_title("Velocities over Time", fontsize=14)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Velocity (m/s or rad/s)")
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend()

    # 子图 4：航向角变化 (Psi)
    ax4 = axs[1, 1]
    ax4.plot(time_axis, np.degrees(psi), 'c-', linewidth=2, label='Heading Angle (Psi)')
    ax4.set_title("Heading Angle over Time", fontsize=14)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Angle (Degrees)")
    ax4.grid(True, linestyle='--', alpha=0.6)
    ax4.legend()

    plt.tight_layout()
    plt.subplots_adjust(top=0.9)  # 给主标题留出空间
    
    # 自动保存到当前目录
    save_name = f"viz_traj_{traj_id}.png"
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    print(f"✅ 成功生成可视化图片：{save_name}")
    
    # 弹出窗口展示
    plt.show()

if __name__ == "__main__":
    # 你可以在这里随意更改想看的轨迹编号 (比如看第 1 条，或者看注入的 54, 55 号直线)
    TRAJECTORY_ID_TO_CHECK = 30  
    
    visualize_trajectory(data_dir="4.9sjusvdata1_8d", traj_id=TRAJECTORY_ID_TO_CHECK, dt=0.1)
