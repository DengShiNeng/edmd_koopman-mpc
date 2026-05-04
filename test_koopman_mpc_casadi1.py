"""
test_koopman_mpc_casadi.py (OOP Version - Multi-Model Support)
结合 Koopman/EDMD (预测水动力学 u, v, r) + CasADi (严格数学积分 x, y, psi)
"""
import os
import sys
import pickle
import numpy as np
import torch
import casadi as ca
import matplotlib.pyplot as plt

class HybridKoopmanMPC:
    def __init__(self, model_path, model_type='koopman', dt=0.1, n_x=6, n_u=2):
        """
        初始化核心模型与基础参数
        :param model_path: 模型文件路径 (.pth 或 .pkl)
        :param model_type: 'koopman' 或 'edmd'
        """
        print(f"正在加载 {model_type.upper()} 模型...\n路径: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型文件！请检查路径: {model_path}")

        self.model_type = model_type.lower()
        self.n_x = n_x
        self.n_u = n_u
        self.dt = dt
        self.mpc_initialized = False

        if self.model_type == 'koopman':
            self._load_koopman(model_path)
        elif self.model_type == 'edmd':
            self._load_edmd(model_path)
        else:
            raise ValueError("model_type 必须是 'koopman' 或 'edmd'")

        self.n_z = self.A.shape[0]
        print(f"✅ 模型加载成功！隐空间维度 n_z = {self.n_z}")

    def _load_koopman(self, model_path):
        """加载 Deep Koopman 模型"""
        self.model_koop_dnn = torch.load(model_path, weights_only=False)
        self.net = self.model_koop_dnn.net

        self.A = np.array(self.model_koop_dnn.A)
        self.B = np.array(self.model_koop_dnn.B)
        self.C = np.array(self.model_koop_dnn.C)

        self.std_x = self.net.standardizer_x
        self.std_u = self.net.standardizer_u
        self.mu_x, self.scale_x = self.std_x.mean_, self.std_x.scale_
        self.mu_u, self.scale_u = self.std_u.mean_, self.std_u.scale_

    def _load_edmd(self, model_path):
        """加载 EDMD 多项式模型"""
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            
        self.A = model_data['A']
        self.B = model_data['B']
        self.C = model_data['C']
        self.exponents = model_data['exponents']
        
        # EDMD 没有标准化器，为了不修改 MPC 方程，我们创建虚拟标准化器 (均值为0，缩放为1)
        # EDMD 训练时输出状态是 8 维的，因此 state 维度的标准化器设为 8
        state_dim = model_data.get('state_dim', 8)
        self.mu_x = np.zeros(state_dim)
        self.scale_x = np.ones(state_dim)
        self.mu_u = np.zeros(self.n_u)
        self.scale_u = np.ones(self.n_u)

    def _evaluate_basis_vector(self, x, exponents):
        """EDMD 专用的基函数映射 (与训练代码完全对齐)"""
        vals = np.empty(len(exponents), dtype=float)
        for i, exp in enumerate(exponents):
            v = 1.0
            for xi, p in zip(x, exp):
                if p == 0: continue
                v *= (xi ** p)
            vals[i] = v
        return vals

    def init_mpc_params(self, horizon=30, 
                        min_thrust=-350.0, max_thrust=350.0,
                        Q_pos=100.0, Q_align=50.0, Q_path=100.0, 
                        Q_r=5.0, R_delta=10.0, R_thrust=0.05, Q_vel=1.0):
        """单独配置 MPC 的权重与约束参数"""
        self.horizon = horizon
        self.min_thrust = min_thrust
        self.max_thrust = max_thrust
        
        self.Q_pos = Q_pos       
        self.Q_align = Q_align   
        self.Q_path = Q_path     
        self.Q_r = Q_r           
        self.R_delta = R_delta   
        self.R_thrust = R_thrust 
        self.Q_vel = Q_vel       
        
        self.mpc_initialized = True
        print("✅ MPC 参数初始化完成。")

    def lift_to_z(self, state_6d):
        """将 6 维物理状态提升到高维隐空间 (适配两种模型)"""
        if self.model_type == 'koopman':
            x_model = self.std_x.transform(state_6d.reshape(1, -1))
            x_t = torch.from_numpy(x_model.astype(np.float32)).float()
            enc_out = self.net.encode_forward_(x_t).detach().numpy()
            first_obs_const = int(self.net.net_params.get("first_obs_const", 1))
            override_C = bool(self.net.net_params.get("override_C", True))
            
            if override_C:
                z = np.concatenate((np.ones((1, first_obs_const)), x_model[:, :self.n_x], enc_out), axis=1)
            else:
                z = np.concatenate((np.ones((1, first_obs_const)), enc_out), axis=1)
            return z.reshape(-1)
            
        elif self.model_type == 'edmd':
            # EDMD 训练时是 8 维状态 [x, y, psi, u, v, r, cos(psi), sin(psi)]
            x, y, psi, u, v, r = state_6d
            state_8d = np.array([x, y, psi, u, v, r, np.cos(psi), np.sin(psi)], dtype=np.float32)
            z = self._evaluate_basis_vector(state_8d, self.exponents)
            return z

    def build_mpc(self, target_x, target_y):
        """构建 CasADi 优化器、变量、约束与代价函数"""
        if not self.mpc_initialized:
            raise ValueError("构建 MPC 前，请先调用 init_mpc_params() 初始化参数！")

        self.opti = ca.Opti()
        
        self.Z = self.opti.variable(self.n_z, self.horizon + 1)
        self.U_std = self.opti.variable(self.n_u, self.horizon)
        self.X_phys = self.opti.variable(self.horizon + 1)
        self.Y_phys = self.opti.variable(self.horizon + 1)
        self.Psi_phys = self.opti.variable(self.horizon + 1)
        
        self.Z0_param = self.opti.parameter(self.n_z)
        self.Pos0_param = self.opti.parameter(3) # [x0, y0, psi0]
        
        self.opti.subject_to(self.Z[:, 0] == self.Z0_param)
        self.opti.subject_to(self.X_phys[0] == self.Pos0_param[0])
        self.opti.subject_to(self.Y_phys[0] == self.Pos0_param[1])
        self.opti.subject_to(self.Psi_phys[0] == self.Pos0_param[2])
        
        cost = 0

        for k in range(self.horizon):
            self.opti.subject_to(self.Z[:, k+1] == ca.mtimes(self.A, self.Z[:, k]) + ca.mtimes(self.B, self.U_std[:, k]))
            
            U_phys = self.U_std[:, k] * self.scale_u + self.mu_u
            self.opti.subject_to(self.opti.bounded(self.min_thrust, U_phys[0], self.max_thrust))
            self.opti.subject_to(self.opti.bounded(self.min_thrust, U_phys[1], self.max_thrust))
            
            state_std = ca.mtimes(self.C, self.Z[:, k+1])
            # 兼容 EDMD 和 Koopman: 两者在索引 [3], [4], [5] 处都是 u, v, r
            u_pred = state_std[3] * self.scale_x[3] + self.mu_x[3]
            v_pred = state_std[4] * self.scale_x[4] + self.mu_x[4]
            r_pred = state_std[5] * self.scale_x[5] + self.mu_x[5]
            
            psi_next = self.Psi_phys[k] + r_pred * self.dt
            x_next = self.X_phys[k] + (u_pred * ca.cos(self.Psi_phys[k]) - v_pred * ca.sin(self.Psi_phys[k])) * self.dt
            y_next = self.Y_phys[k] + (u_pred * ca.sin(self.Psi_phys[k]) + v_pred * ca.cos(self.Psi_phys[k])) * self.dt
            
            self.opti.subject_to(self.Psi_phys[k+1] == psi_next)
            self.opti.subject_to(self.X_phys[k+1] == x_next)
            self.opti.subject_to(self.Y_phys[k+1] == y_next)
            
            dx = target_x - self.X_phys[k+1]
            dy = target_y - self.Y_phys[k+1]
            dist_sq = dx**2 + dy**2
            dist_safe = ca.sqrt(dist_sq + 1e-4) 
            
            cost += self.Q_pos * dist_sq
            
            cos_theta = (ca.cos(self.Psi_phys[k+1]) * dx + ca.sin(self.Psi_phys[k+1]) * dy) / dist_safe
            align_weight = self.Q_align * (1.0 + dist_safe / 10.0) 
            cost += align_weight * (1.0 - cos_theta)**2

            path_dx = target_x - self.Pos0_param[0]
            path_dy = target_y - self.Pos0_param[1]
            path_len_sq = path_dx**2 + path_dy**2 + 1e-6
            cross = (self.X_phys[k+1] - self.Pos0_param[0]) * path_dy - (self.Y_phys[k+1] - self.Pos0_param[1]) * path_dx
            path_deviation = (cross**2) / path_len_sq
            cost += self.Q_path * path_deviation

            cost += self.R_thrust * (self.U_std[0, k]**2 + self.U_std[1, k]**2)
            if k > 0:
                cost += self.R_delta * ca.sumsqr(self.U_std[:, k] - self.U_std[:, k-1])

            cost += self.Q_r * r_pred**2
            cost += self.Q_vel * (u_pred**2 + v_pred**2)

        self.opti.minimize(cost)
        opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
        self.opti.solver('ipopt', opts)
        print(f"✅ MPC 求解器构建完成 (追踪目标: X={target_x}, Y={target_y})")

    def run_simulation(self, start_state, target_x, target_y, sim_steps=400, success_dist=0.7):
        """运行闭环仿真"""
        print(f"\n--- 🚀 开始 Hybrid {self.model_type.upper()} MPC 闭环测试 ---")
        self.build_mpc(target_x, target_y)
        
        state_curr = start_state
        z_curr = self.lift_to_z(state_curr)
        traj_xy = []
        
        for step in range(sim_steps):
            x_curr, y_curr, psi_curr = state_curr[0], state_curr[1], state_curr[2]
            psi_curr = (psi_curr + np.pi) % (2 * np.pi) - np.pi
            traj_xy.append([x_curr, y_curr, psi_curr]) 
            
            dist = np.hypot(x_curr - target_x, y_curr - target_y)
            if dist < success_dist:
                print(f"🏁 成功到达！耗时 {step} 步 (物理时间 {step*self.dt:.1f} 秒)")
                break
                
            self.opti.set_value(self.Z0_param, z_curr)
            self.opti.set_value(self.Pos0_param, [x_curr, y_curr, psi_curr])
            
            try:
                sol = self.opti.solve()
                u_opt_std = sol.value(self.U_std[:, 0])
            except Exception:
                u_opt_std = self.opti.debug.value(self.U_std[:, 0])
                
            u_phys_action = u_opt_std * self.scale_u + self.mu_u

            dist_current = np.hypot(x_curr - target_x, y_curr - target_y)
            speed_factor = min(1.0, dist_current / 7.0)  
            u_phys_action = np.clip(u_phys_action, -self.max_thrust * speed_factor, self.max_thrust * speed_factor)
            u_opt_std = (u_phys_action - self.mu_u) / self.scale_u

            z_next = self.A @ z_curr + self.B @ u_opt_std
            state_next_std = self.C @ z_next
            u_next = state_next_std[3] * self.scale_x[3] + self.mu_x[3]
            v_next = state_next_std[4] * self.scale_x[4] + self.mu_x[4]
            r_next = state_next_std[5] * self.scale_x[5] + self.mu_x[5]
            
            psi_next = psi_curr + r_next * self.dt
            x_next = x_curr + (u_next * np.cos(psi_curr) - v_next * np.sin(psi_curr)) * self.dt
            y_next = y_curr + (u_next * np.sin(psi_curr) + v_next * np.cos(psi_curr)) * self.dt
            
            state_curr = np.array([x_next, y_next, psi_next, u_next, v_next, r_next], dtype=np.float32)
            z_curr = self.lift_to_z(state_curr)
            
            if step % 10 == 0:
                print(f"Step {step:03d} | X: {x_curr:.2f}, Y: {y_curr:.2f}, Psi: {np.degrees(psi_curr):.1f}° | Dist: {dist:.2f} | 推力: {u_phys_action[0]:.1f}, {u_phys_action[1]:.1f}")
                
        return np.array(traj_xy)

    def plot_trajectory(self, traj_xy, target_x, target_y, save_path):
        """绘制高级带船体姿态的轨迹图"""
        if len(traj_xy) == 0 or traj_xy.shape[1] < 3:
            print("⚠️ 警告：轨迹数据异常，跳过绘图。")
            return 
            
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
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

        ax.set_title(f"Hybrid {self.model_type.upper()} MPC (dt={self.dt}) - Trajectory", fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel("X Position (m)", fontsize=12, fontweight='bold')
        ax.set_ylabel("Y Position (m)", fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight') 
        plt.close()
        print(f"\n📊 轨迹图已保存至: {save_path}")

# ==========================================
# 调用测试
# ==========================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # ---------- 配置区：通过修改这里选择要测试的模型 ----------
    # MODEL_TYPE = 'koopman'  # 测试 PyTorch Deep Koopman 模型
    MODEL_TYPE = 'edmd'       # 测试 Pickle EDMD 多项式模型
    # ---------------------------------------------------------

    if MODEL_TYPE == 'koopman':
        adapt_root = os.path.join(script_dir, "Adaptive-koopman-main")
        if os.path.exists(adapt_root) and adapt_root not in sys.path:
            sys.path.insert(0, adapt_root)
        model_path = os.path.join(adapt_root, "saved_models", "usv", "linear", "Koop_arch3.pth") 
    else:
        # 指向刚才训练脚本保存的 EDMD 模型路径
        model_path = os.path.join(script_dir, "3.30model1", "edmdmodel.pkl")
    
    # 1. 实例化控制类，传入 model_type 进行分支控制
    usv_controller = HybridKoopmanMPC(
        model_path=model_path, 
        model_type=MODEL_TYPE, 
        dt=0.1, 
        n_x=6, 
        n_u=2
    )
    
    if MODEL_TYPE == 'koopman':
        # Koopman 用原来的标准化参数
        usv_controller.init_mpc_params(
            horizon=30, 
            Q_pos=100.0, Q_align=50.0, Q_path=100.0, 
            Q_r=5.0, R_delta=10.0, R_thrust=0.05, Q_vel=1.0
        )
    else:
        # 针对 EDMD 的稳重型配置
        usv_controller.init_mpc_params(
            horizon=20, 
            Q_pos=200.0, 
            Q_align=50.0, 
            Q_path=100.0, 
            Q_r=200.0,       # 【大幅增加】严厉惩罚原地打转 (从 5.0 加到 200)
            R_delta=0.5,     # 【回调适中】限制推力瞬间突变，防止左右剧烈差速 (从 0.001 升到 0.5)
            R_thrust=0.01, # 依然保持极低的绝对推力惩罚，让它敢给大油门
            Q_vel=5.0        # 【增加阻尼】让它在靠近目标时更早开始减速
        )
    
    # 3. 设置起点终点并运行仿真
    start_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    target_x, target_y = 20.0, 0.0
    
    traj_data = usv_controller.run_simulation(
        start_state=start_state, 
        target_x=target_x, 
        target_y=target_y, 
        sim_steps=400
    )
    
    # 4. 绘图输出
    save_file = os.path.join(script_dir, "runs", "usv_adaptive_run6_dt01", "val_traj_compare", f"oop_mpc_{MODEL_TYPE}_traj.png")
    usv_controller.plot_trajectory(traj_data, target_x, target_y, save_file)