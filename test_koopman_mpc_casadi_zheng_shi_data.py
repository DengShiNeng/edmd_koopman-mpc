"""
test_koopman_mpc_casadi.py (Hybrid MPC Version - 适配 dt=0.1 新模型)
结合 Koopman (预测水动力学 u, v, r) + CasADi (严格数学积分 x, y, psi)
"""
import os
import sys
import numpy as np
import torch
import casadi as ca
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
adapt_root = os.path.join(script_dir, "Adaptive-koopman-main")
if os.path.exists(adapt_root) and adapt_root not in sys.path:
    sys.path.insert(0, adapt_root)
from core.koopman_core_linear import KoopDNN_linear  # type: ignore   




# import os
# import torch
# import numpy as np

# # 1. 加载你的新模型
# model_path = "./runs/usv_adaptive_run6_dt01/koopman_8d_dt01.pth"
# model = torch.load(model_path, weights_only=False)
# net = model.net
# A, B, C = np.array(model.A), np.array(model.B), np.array(model.C)

# std_x, std_u = net.standardizer_x, net.standardizer_u
# mu_x, scale_x = std_x.mean_, std_x.scale_
# mu_u, scale_u = std_u.mean_, std_u.scale_

# # 2. 构造一个静止的初始状态: x, y, psi, u, v, r, cos, sin
# state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

# # 将状态映射到高维 Z 空间
# x_model = std_x.transform(state.reshape(1, -1))
# x_t = torch.from_numpy(x_model.astype(np.float32)).float()
# enc_out = net.encode_forward_(x_t).detach().numpy()
# z_curr = np.concatenate((np.ones((1, 1)), x_model[:, :8], enc_out), axis=1).reshape(-1)

# # 3. 施加极限正推力 36.5
# u_phys = np.array([36.5, 36.5])
# u_std = (u_phys - mu_u) / scale_u

# print(f"初始状态 u 速度: {state[3]} m/s")
# print(f"施加满油门推力: {u_phys}")
# print("-" * 30)

# # 前向推演 10 步 (相当于真实世界 1.0 秒)
# for i in range(1, 11):
#     z_next = A @ z_curr + B @ u_std
#     state_next_std = C @ z_next
    
#     u_pred = state_next_std[3] * scale_x[3] + mu_x[3]
#     v_pred = state_next_std[4] * scale_x[4] + mu_x[4]
    
#     print(f"第 {i} 步 (t={i*0.1:.1f}s) | 预测速度 u: {u_pred:.3f} m/s, v: {v_pred:.3f} m/s")
#     z_curr = z_next












    
print("正在加载混合 Koopman 模型...")
# 【修改 1】：指向全新的 run6_dt01 文件夹和模型文件
model_path = os.path.join(script_dir, "runs", "usv_adaptive_run6_dt01", "koopman_8d_dt01.pth") 

if not os.path.exists(model_path):
    raise FileNotFoundError(f"找不到模型文件！请检查路径: {model_path}")

model_koop_dnn = torch.load(model_path, weights_only=False)
net = model_koop_dnn.net

A = np.array(model_koop_dnn.A)
B = np.array(model_koop_dnn.B)
C = np.array(model_koop_dnn.C)

std_x = net.standardizer_x
std_u = net.standardizer_u
mu_x, scale_x = std_x.mean_, std_x.scale_
mu_u, scale_u = std_u.mean_, std_u.scale_

n_z = A.shape[0]
n_x, n_u = 8, 2

# 【修改 2】：控制步长必须严格等于训练模型时的 dt
DT = 0.1  

def lift_to_z(state_8d):
    x_model = std_x.transform(state_8d.reshape(1, -1))
    x_t = torch.from_numpy(x_model.astype(np.float32)).float()
    enc_out = net.encode_forward_(x_t).detach().numpy()
    first_obs_const = int(net.net_params.get("first_obs_const", 1))
    override_C = bool(net.net_params.get("override_C", True))
    
    if override_C:
        z = np.concatenate((np.ones((1, first_obs_const)), x_model[:, :n_x], enc_out), axis=1)
    else:
        z = np.concatenate((np.ones((1, first_obs_const)), enc_out), axis=1)
    return z.reshape(-1)

# ==========================================
# 混合 MPC 闭环控制 (Hybrid Kinematic-Koopman MPC)
# ==========================================
def test_hybrid_mpc(start_state, target_x=10.0, target_y=15.0, horizon=30, sim_steps=300):
    # 注意：因为 DT 变成了 0.1，horizon=30 意味着预测未来 3 秒！视野非常开阔
    # sim_steps=300 意味着跑 30 秒的物理时间。
    print(f"\n--- 开始 Hybrid MPC 闭环测试 (目标点 X={target_x}, Y={target_y}) ---")
    
    opti = ca.Opti()
    
    Z = opti.variable(n_z, horizon + 1)
    U_std = opti.variable(n_u, horizon)
    X_phys = opti.variable(horizon + 1)
    Y_phys = opti.variable(horizon + 1)
    Psi_phys = opti.variable(horizon + 1)
    
    Z0_param = opti.parameter(n_z)
    Pos0_param = opti.parameter(3) 
    
    opti.subject_to(Z[:, 0] == Z0_param)
    opti.subject_to(X_phys[0] == Pos0_param[0])
    opti.subject_to(Y_phys[0] == Pos0_param[1])
    opti.subject_to(Psi_phys[0] == Pos0_param[2])
    
    cost = 0
    min_thrust, max_thrust = -350.0, 350.0
    
    Q_pos = 150.0    # 进一步增大位置权重
    Q_align = 50.0   # 大幅增大对齐权重，强制朝向目标
    Q_path = 20.0    # 新增：偏离直线路径的惩罚
    Q_r = 0.05       # 进一步减小角速度惩罚
    R_delta = 2.0    # 减小控制变化率惩罚，允许快速调整
    R_thrust = 0.05  # 进一步减小推力惩罚
    Q_vel = 0.1      # 几乎不惩罚速度，但添加速度衰减策略      

    for k in range(horizon):
        opti.subject_to(Z[:, k+1] == ca.mtimes(A, Z[:, k]) + ca.mtimes(B, U_std[:, k]))
        
        U_phys = U_std[:, k] * scale_u + mu_u
        opti.subject_to(opti.bounded(min_thrust, U_phys[0], max_thrust))
        opti.subject_to(opti.bounded(min_thrust, U_phys[1], max_thrust))
        
        state_std = ca.mtimes(C, Z[:, k+1])
        u_pred = state_std[3] * scale_x[3] + mu_x[3]
        v_pred = state_std[4] * scale_x[4] + mu_x[4]
        r_pred = state_std[5] * scale_x[5] + mu_x[5]
        
        psi_next = Psi_phys[k] + r_pred * DT
        x_next = X_phys[k] + (u_pred * ca.cos(Psi_phys[k]) - v_pred * ca.sin(Psi_phys[k])) * DT
        y_next = Y_phys[k] + (u_pred * ca.sin(Psi_phys[k]) + v_pred * ca.cos(Psi_phys[k])) * DT
        
        opti.subject_to(Psi_phys[k+1] == psi_next)
        opti.subject_to(X_phys[k+1] == x_next)
        opti.subject_to(Y_phys[k+1] == y_next)
        
        dx = target_x - X_phys[k+1]
        dy = target_y - Y_phys[k+1]
        
        dist_sq = dx**2 + dy**2
        dist_safe = ca.sqrt(dist_sq + 1e-4) 
        
        cost += Q_pos * dist_sq
        # cost += 0.0 * dist_sq
        cos_theta = (ca.cos(Psi_phys[k+1]) * dx + ca.sin(Psi_phys[k+1]) * dy) / dist_safe
        # 对齐惩罚：使用平方形式，并在远距离时增强权重
        # 当距离目标较远时，更重视对齐；接近目标时，更重视位置精度
        
        align_weight = Q_align * (1.0 + dist_safe / 10.0)  # 距离越远，对齐权重越大
        cost += align_weight * (1.0 - cos_theta)**2

        # 路径偏离惩罚：计算当前位置到起点-目标点直线的距离
        path_dx = target_x - Pos0_param[0]
        path_dy = target_y - Pos0_param[1]
        path_len_sq = path_dx**2 + path_dy**2 + 1e-6
        cross = (X_phys[k+1] - Pos0_param[0]) * path_dy - (Y_phys[k+1] - Pos0_param[1]) * path_dx
        path_deviation = (cross**2) / path_len_sq
        cost += Q_path * path_deviation

        cost += R_thrust * (U_std[0, k]**2 + U_std[1, k]**2)
        if k > 0:
            cost += R_delta * ca.sumsqr(U_std[:, k] - U_std[:, k-1])

        cost += Q_r * r_pred**2
        cost += Q_vel * (u_pred**2 + v_pred**2)

    opti.minimize(cost)
    opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
    opti.solver('ipopt', opts)
    
    state_curr = start_state
    z_curr = lift_to_z(state_curr)
    
    traj_xy = []
    
    for step in range(sim_steps):
        x_curr, y_curr, psi_curr = state_curr[0], state_curr[1], state_curr[2]
        psi_curr = (psi_curr + np.pi) % (2 * np.pi) - np.pi
        traj_xy.append([x_curr, y_curr, psi_curr]) 
        
        dist = np.hypot(x_curr - target_x, y_curr - target_y)
        if dist < 0.5:
            print(f"✅ 成功到达！耗时 {step} 步 (物理时间 {step*DT:.1f} 秒)")
            break
            
        opti.set_value(Z0_param, z_curr)
        opti.set_value(Pos0_param, [x_curr, y_curr, psi_curr])
        
        try:
            sol = opti.solve()
            u_opt_std = sol.value(U_std[:, 0])
        except Exception:
            u_opt_std = opti.debug.value(U_std[:, 0])
            
        u_phys_action = u_opt_std * scale_u + mu_u

        # 速度衰减策略：距离目标越近，最大推力越小
        dist_current = np.hypot(x_curr - target_x, y_curr - target_y)
        speed_factor = min(1.0, dist_current / 5.0)  # 5米内开始减速
        u_phys_action = np.clip(u_phys_action, -350.0 * speed_factor, 350.0 * speed_factor)
        # 重新转换回标准化空间
        u_opt_std = (u_phys_action - mu_u) / scale_u

        z_next = A @ z_curr + B @ u_opt_std
        state_next_std = C @ z_next
        u_next = state_next_std[3] * scale_x[3] + mu_x[3]
        v_next = state_next_std[4] * scale_x[4] + mu_x[4]
        r_next = state_next_std[5] * scale_x[5] + mu_x[5]
        
        psi_next = psi_curr + r_next * DT
        x_next = x_curr + (u_next * np.cos(psi_curr) - v_next * np.sin(psi_curr)) * DT
        y_next = y_curr + (u_next * np.sin(psi_curr) + v_next * np.cos(psi_curr)) * DT
        
        state_curr = np.array([x_next, y_next, psi_next, u_next, v_next, r_next, np.cos(psi_next), np.sin(psi_next)], dtype=np.float32)
        z_curr = lift_to_z(state_curr)
        
        if step % 10 == 0:
            print(f"Step {step:03d} | X: {x_curr:.2f}, Y: {y_curr:.2f}, Psi: {np.degrees(psi_curr):.1f}° | Dist: {dist:.2f} | 推力: {u_phys_action[0]:.1f}, {u_phys_action[1]:.1f}")
            
    traj_xy = np.array(traj_xy)
    
    # ==========================
    # 高级可视化
    # ==========================
    # 【修改 3】：把绘图保存路径更新到新文件夹
    save_dir = "./runs/usv_adaptive_run6_dt01/val_traj_compare"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "hybrid_mpc_traj_advanced.png")
    
    if traj_xy.shape[1] == 2:
        print("警告：traj_xy 只有两维，画船需要三维数据。")
        return 
    
    x_traj = traj_xy[:, 0]
    y_traj = traj_xy[:, 1]
    psi_traj = traj_xy[:, 2]

    fig, ax = plt.subplots(figsize=(10, 10), facecolor='#f4f4f9') 
    ax.set_facecolor('#ffffff') 

    ax.plot(x_traj, y_traj, color='#1f77b4', linewidth=2.5, alpha=0.8, label='USV Trajectory')
    ax.scatter(x_traj[0], y_traj[0], c='#2ca02c', s=150, zorder=5, edgecolors='white', linewidths=2, label='Start Point')
    ax.scatter(target_x, target_y, c='#d62728', marker='*', s=350, zorder=5, edgecolors='white', linewidths=1.5, label='Target Point')

    def draw_usv(ax, x, y, psi, scale=1.0, color='#ff7f0e', alpha=0.7):
        L, W = 1.2 * scale, 0.6 * scale 
        hull = np.array([[L/2, 0], [-L/2, W/2], [-L/2, -W/2], [L/2, 0]])
        R = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi),  np.cos(psi)]])
        hull_rotated_translated = (R @ hull.T).T + np.array([x, y])
        poly = plt.Polygon(hull_rotated_translated, closed=True, facecolor=color, edgecolor='black', linewidth=1.2, alpha=alpha, zorder=4)
        ax.add_patch(poly)

    # dt 变大后，步数变少了，这里适当调密一点盖章频率
    draw_interval = max(1, len(x_traj) // 10) 
    for i in range(0, len(x_traj), draw_interval):
        draw_usv(ax, x_traj[i], y_traj[i], psi_traj[i], scale=0.8, color='#ff7f0e', alpha=0.6)
    
    draw_usv(ax, x_traj[-1], y_traj[-1], psi_traj[-1], scale=1.0, color='#d62728', alpha=0.9)

    ax.set_aspect('equal', 'box')
    ax.grid(True, linestyle='--', color='gray', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)

    ax.set_title("Hybrid Koopman MPC (dt=0.1) - USV Trajectory & Heading", fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("X Position (m)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Y Position (m)", fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight') 
    plt.close()
    print(f"\n🚀 高大上的船体姿态图已保存至: {save_path}")

if __name__ == "__main__":
    # 因为 DT 变成 0.1 了，预测 horizon 给 30（即看未来 3 秒），跑 400 步（物理 40 秒）
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    # horizon=30 表示预测未来 3 秒，给 MPC 足够的视野规划路径
    test_hybrid_mpc(start_state=start, target_x=20.0, target_y=0.0, horizon=20, sim_steps=400)
    # test_hybrid_mpc(target_x=10.0, target_y=-15.
    # test_hybrid_mpc(target_x=10.0, target_y=-15.0, horizon=20, sim_steps=250)