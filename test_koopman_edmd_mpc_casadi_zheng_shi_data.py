"""
test_koopman_mpc_casadi_zheng_shi_data.py (Hybrid MPC Version - 终极双模型版)
结合 Koopman (预测水动力学 u, v, r) + CasADi (严格数学积分 x, y, psi)
支持一键切换 Koopman DNN 模型与 EDMD 多项式模型！
"""
import os
import sys
import numpy as np
import torch
import casadi as ca
import matplotlib.pyplot as plt
import pickle

script_dir = os.path.dirname(os.path.abspath(__file__))
adapt_root = os.path.join(script_dir, "Adaptive-koopman-main")
if os.path.exists(adapt_root) and adapt_root not in sys.path:
    sys.path.insert(0, adapt_root)
from core.koopman_core_linear import KoopDNN_linear  # type: ignore   

# ==========================================
# 🚀 核心模型切换开关
# ==========================================
USE_EDMD = False  # True: 使用 EDMD 多项式模型 | False: 使用 DNN 神经网络模型

DT = 0.1  
n_x, n_u = 8, 2

print(f"正在加载混合动力学模型... (当前模式: {'EDMD 多项式' if USE_EDMD else 'DNN 神经网络'})")

if USE_EDMD:
    # ------------------------------------------
    # 加载 EDMD 模型
    # ------------------------------------------
    model_path = os.path.join(script_dir, "3.30model1", "edmdmodel.pkl") 
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到 EDMD 模型文件！请检查路径: {model_path}")
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
        
    A = model_data['A']
    B = model_data['B']
    C = model_data['C']
    exponents = model_data['exponents']
    n_z = A.shape[0]
    
    # EDMD 没有做归一化，为了兼容 CasADi 公式，设置虚拟归一化参数 (缩放比例1.0，偏移量0.0)
    mu_x = np.zeros(n_x, dtype=np.float32)
    scale_x = np.ones(n_x, dtype=np.float32)
    mu_u = np.zeros(n_u, dtype=np.float32)
    scale_u = np.ones(n_u, dtype=np.float32)
    
    # EDMD 专属的多项式升维计算函数
    def evaluate_basis_vector(x, exps):
        vals = np.empty(len(exps), dtype=float)
        for i, exp in enumerate(exps):
            v = 1.0
            for xi, p in zip(x, exp):
                if p == 0: continue
                v *= (xi ** p)
            vals[i] = v
        return vals

else:
    # ------------------------------------------
    # 加载 Koopman DNN 模型
    # ------------------------------------------
    model_path = os.path.join(script_dir, "runs", "usv_adaptive_run6_dt01", "koopman_8d_dt01.pth") 
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到 DNN 模型文件！请检查路径: {model_path}")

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


# ------------------------------------------
# 统一的升维接口函数 (兼容双模型)
# ------------------------------------------
def lift_to_z(state_8d):
    if USE_EDMD:
        # EDMD 的多项式映射
        return evaluate_basis_vector(state_8d, exponents)
    else:
        # DNN 的神经网络映射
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
# 混合 MPC 闭环控制主体 (Hybrid Kinematic-Koopman MPC)
# ==========================================
def test_hybrid_mpc(target_x=10.0, target_y=15.0, horizon=50, sim_steps=200):
#     print(f"\n--- 开始 Hybrid MPC 闭环测试 (目标点 X={target_x}, Y={target_y}) ---")
    
#     opti = ca.Opti()
    
#     Z = opti.variable(n_z, horizon + 1)
#     U_std = opti.variable(n_u, horizon)
#     X_phys = opti.variable(horizon + 1)
#     Y_phys = opti.variable(horizon + 1)
#     Psi_phys = opti.variable(horizon + 1)
    
#     Z0_param = opti.parameter(n_z)
#     Pos0_param = opti.parameter(3) 
    
#     opti.subject_to(Z[:, 0] == Z0_param)
#     opti.subject_to(X_phys[0] == Pos0_param[0])
#     opti.subject_to(Y_phys[0] == Pos0_param[1])
#     opti.subject_to(Psi_phys[0] == Pos0_param[2])
    
#     cost = 0
#     min_thrust, max_thrust = -350.0, 350.0
    
#     Q_pos = 150.0     
#     Q_align = 50.0    # 稍微降低对齐权重，避免原地打转
#     Q_r = 1.0         # 显著降低角速度惩罚，让船敢于转弯
#     R_delta = 5.0    
#     R_thrust = 0.0001 # 显著降低推力惩罚，让它敢用大推力
#     Q_vel = 0.01     

#     # 预测域计算 (CasADi 符号图)
#     for k in range(horizon):
#         # 1. 线性动力学预测
#         opti.subject_to(Z[:, k+1] == ca.mtimes(A, Z[:, k]) + ca.mtimes(B, U_std[:, k]))
        
#         U_phys = U_std[:, k] * scale_u + mu_u
#         opti.subject_to(opti.bounded(min_thrust, U_phys[0], max_thrust))
#         opti.subject_to(opti.bounded(min_thrust, U_phys[1], max_thrust))
        
#         state_std = ca.mtimes(C, Z[:, k+1])
#         u_pred = state_std[3] * scale_x[3] + mu_x[3]
#         v_pred = state_std[4] * scale_x[4] + mu_x[4]
#         r_pred = state_std[5] * scale_x[5] + mu_x[5]
        
#         # 2. 精确非线性运动学积分
#         psi_next = Psi_phys[k] + r_pred * DT
#         x_next = X_phys[k] + (u_pred * ca.cos(Psi_phys[k]) - v_pred * ca.sin(Psi_phys[k])) * DT
#         y_next = Y_phys[k] + (u_pred * ca.sin(Psi_phys[k]) + v_pred * ca.cos(Psi_phys[k])) * DT
        
#         opti.subject_to(Psi_phys[k+1] == psi_next)
#         opti.subject_to(X_phys[k+1] == x_next)
#         opti.subject_to(Y_phys[k+1] == y_next)
        
#         # 3. 代价函数计算
#         dx = target_x - X_phys[k+1]
#         dy = target_y - Y_phys[k+1]
#         dist_sq = dx**2 + dy**2
#         dist_safe = ca.sqrt(dist_sq + 1e-4) 
        
#         cost += Q_pos * dist_sq
#         cos_theta = (ca.cos(Psi_phys[k+1]) * dx + ca.sin(Psi_phys[k+1]) * dy) / dist_safe
#         cost += Q_align * dist_safe * (1.0 - cos_theta)

#         cost += R_thrust * (U_std[0, k]**2 + U_std[1, k]**2)
#         if k > 0:
#             cost += R_delta * ca.sumsqr(U_std[:, k] - U_std[:, k-1])

#         cost += Q_r * r_pred**2
#         cost += Q_vel * (u_pred**2 + v_pred**2)

    print(f"\n--- 开始 Hybrid MPC 闭环测试 (目标点 X={target_x}, Y={target_y}) ---")
    
    Q_pos = 150.0     
    Q_align = 50.0    
    Q_r = 1.0         
    R_delta = 5.0    
    R_thrust = 1e-4 
    Q_vel = 0.01      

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
    
    for k in range(horizon):
        # 1. 严格推力边界 (分开写更稳妥，防止 IPopt 忽略)
        U_phys = U_std[:, k] * scale_u + mu_u
        opti.subject_to(U_phys[0] >= min_thrust)
        opti.subject_to(U_phys[0] <= max_thrust)
        opti.subject_to(U_phys[1] >= min_thrust)
        opti.subject_to(U_phys[1] <= max_thrust)
        
        # 2. 模型演化 (完全在模型自己的反向世界里计算)
        opti.subject_to(Z[:, k+1] == ca.mtimes(A, Z[:, k]) + ca.mtimes(B, U_std[:, k]))
        
        state_model_std = ca.mtimes(C, Z[:, k+1])
        u_model = state_model_std[3] * scale_x[3] + mu_x[3] 
        v_model = state_model_std[4] * scale_x[4] + mu_x[4]
        r_model = state_model_std[5] * scale_x[5] + mu_x[5]

        # 3. 🎯 翻译官：将模型世界转换为真实的物理世界
        if not USE_EDMD:
            u_phys_pred = -u_model
            v_phys_pred = -v_model
            r_phys_pred = -r_model
        else:
            u_phys_pred = u_model
            v_phys_pred = v_model
            r_phys_pred = r_model

        # 4. 用真实的物理速度进行 CasADi 非线性积分
        psi_next = Psi_phys[k] + r_phys_pred * DT
        x_next = X_phys[k] + (u_phys_pred * ca.cos(Psi_phys[k]) - v_phys_pred * ca.sin(Psi_phys[k])) * DT
        y_next = Y_phys[k] + (u_phys_pred * ca.sin(Psi_phys[k]) + v_phys_pred * ca.cos(Psi_phys[k])) * DT
        
        opti.subject_to(Psi_phys[k+1] == psi_next)
        opti.subject_to(X_phys[k+1] == x_next)
        opti.subject_to(Y_phys[k+1] == y_next)
        
        # 5. 代价函数计算
        dx = target_x - X_phys[k+1]
        dy = target_y - Y_phys[k+1]
        dist_sq = dx**2 + dy**2
        dist_safe = ca.sqrt(dist_sq + 1e-4) 
        
        cost += Q_pos * dist_sq
        cos_theta = (ca.cos(Psi_phys[k+1]) * dx + ca.sin(Psi_phys[k+1]) * dy) / dist_safe
        cost += Q_align * dist_safe * (1.0 - cos_theta)
        cost += R_thrust * (U_std[0, k]**2 + U_std[1, k]**2)
        if k > 0:
            cost += R_delta * ca.sumsqr(U_std[:, k] - U_std[:, k-1])
            
        cost += Q_r * r_phys_pred**2  
        cost += Q_vel * (u_phys_pred**2 + v_phys_pred**2)

    opti.minimize(cost)
    opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
    opti.solver('ipopt', opts)
    
    # ------------------------------------------
    # 开始闭环仿真 (物理时间推演)
    # ------------------------------------------
    # 始终保存真实的物理状态
    state_curr_phys = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    traj_xy = []
    
    for step in range(sim_steps):
        x_curr, y_curr, psi_curr, u_curr, v_curr, r_curr = state_curr_phys[:6]
        psi_curr = (psi_curr + np.pi) % (2 * np.pi) - np.pi
        traj_xy.append([x_curr, y_curr, psi_curr]) 
        
        dist = np.hypot(x_curr - target_x, y_curr - target_y)
        if dist < 0.5:
            print(f"✅ 成功到达！耗时 {step} 步 (物理时间 {step*DT:.1f} 秒)")
            break
            
        # 🎯 翻译官：将真实的物理状态转为“模型喜欢的形式”以供升维 (Lift)
        if not USE_EDMD:
            state_model_for_lift = np.array([x_curr, y_curr, psi_curr, -u_curr, -v_curr, -r_curr, np.cos(psi_curr), np.sin(psi_curr)], dtype=np.float32)
        else:
            state_model_for_lift = state_curr_phys.copy()
            
        z_curr = lift_to_z(state_model_for_lift)
            
        opti.set_value(Z0_param, z_curr)
        opti.set_value(Pos0_param, [x_curr, y_curr, psi_curr])
        
        try:
            sol = opti.solve()
            u_opt_std = sol.value(U_std[:, 0])
        except Exception:
            # 万一求解器崩溃，我们取截断的安全值，防止仿真爆炸
            print(f"⚠️ Step {step:03d} | IPopt 求解失败，使用截断调试值维持运行。")
            u_opt_std = opti.debug.value(U_std[:, 0])
            u_opt_std = np.clip(u_opt_std, (min_thrust - mu_u)/scale_u, (max_thrust - mu_u)/scale_u)

        u_phys_action = u_opt_std * scale_u + mu_u
        
        # 将动作输入给模型，预推演下一步
        z_next = A @ z_curr + B @ u_opt_std
        state_next_model_std = C @ z_next 
        u_next_model = state_next_model_std[3] * scale_x[3] + mu_x[3]
        v_next_model = state_next_model_std[4] * scale_x[4] + mu_x[4]
        r_next_model = state_next_model_std[5] * scale_x[5] + mu_x[5]
        
        # 🎯 翻译官：把模型预测的下一步，再翻译回物理世界
        if not USE_EDMD:
            u_next_phys = -u_next_model
            v_next_phys = -v_next_model
            r_next_phys = -r_next_model
        else:
            u_next_phys = u_next_model
            v_next_phys = v_next_model
            r_next_phys = r_next_model
        
        # 进行真实的物理空间积分
        psi_next = psi_curr + r_next_phys * DT
        x_next = x_curr + (u_next_phys * np.cos(psi_curr) - v_next_phys * np.sin(psi_curr)) * DT
        y_next = y_curr + (u_next_phys * np.sin(psi_curr) + v_next_phys * np.cos(psi_curr)) * DT
        
        # 更新物理状态
        state_curr_phys = np.array([x_next, y_next, psi_next, u_next_phys, v_next_phys, r_next_phys, np.cos(psi_next), np.sin(psi_next)], dtype=np.float32)
        
        if step % 10 == 0:
            print(f"Step {step:03d} | X: {x_curr:5.2f}, Y: {y_curr:5.2f}, Psi: {np.degrees(psi_curr):6.1f}° | Dist: {dist:5.2f} | 推力: {u_phys_action[0]:6.1f}, {u_phys_action[1]:6.1f}")
            
    traj_xy = np.array(traj_xy)
    
    # ------------------------------------------
    # 可视化与保存
    # ------------------------------------------
    save_dir = "./runs/usv_adaptive_run6_dt01/val_traj_compare"
    os.makedirs(save_dir, exist_ok=True)
    
    # 图片命名加上使用的模型标签，防止互相覆盖
    model_tag = "EDMD" if USE_EDMD else "DNN"
    save_path = os.path.join(save_dir, f"hybrid_mpc_traj_advanced_{model_tag}.png")
    
    if traj_xy.shape[1] == 2:
        print("警告：traj_xy 只有两维，画船需要三维数据。")
        return 
    
    x_traj = traj_xy[:, 0]
    y_traj = traj_xy[:, 1]
    psi_traj = traj_xy[:, 2]

    fig, ax = plt.subplots(figsize=(10, 10), facecolor='#f4f4f9') 
    ax.set_facecolor('#ffffff') 

    ax.plot(x_traj, y_traj, color='#1f77b4', linewidth=2.5, alpha=0.8, label=f'USV Trajectory ({model_tag})')
    ax.scatter(x_traj[0], y_traj[0], c='#2ca02c', s=150, zorder=5, edgecolors='white', linewidths=2, label='Start Point')
    ax.scatter(target_x, target_y, c='#d62728', marker='*', s=350, zorder=5, edgecolors='white', linewidths=1.5, label='Target Point')

    def draw_usv(ax, x, y, psi, scale=1.0, color='#ff7f0e', alpha=0.7):
        L, W = 1.2 * scale, 0.6 * scale 
        hull = np.array([[L/2, 0], [-L/2, W/2], [-L/2, -W/2], [L/2, 0]])
        R = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi),  np.cos(psi)]])
        hull_rotated_translated = (R @ hull.T).T + np.array([x, y])
        poly = plt.Polygon(hull_rotated_translated, closed=True, facecolor=color, edgecolor='black', linewidth=1.2, alpha=alpha, zorder=4)
        ax.add_patch(poly)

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

    ax.set_title(f"Hybrid Koopman MPC ({model_tag}, dt=0.1) - Trajectory & Heading", fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("X Position (m)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Y Position (m)", fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight') 
    plt.close()
    print(f"\n🚀 高大上的船体姿态图已保存至: {save_path}")

if __name__ == "__main__":
    # 执行测试：因为 DT 是 0.1，预测 horizon 设为 50（看未来 5 秒），物理仿真 20 秒
    test_hybrid_mpc(target_x=10.0, target_y=15.0, horizon=15, sim_steps=300)