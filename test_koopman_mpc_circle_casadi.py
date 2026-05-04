"""
hybrid_koopman_mpc.py
全封装类重构版：零散逻辑全部内聚，提供极简的外部调用接口。
"""
import os
import sys
import numpy as np
import torch
import casadi as ca
import matplotlib.pyplot as plt

# 确保能导入 Adaptive-koopman
script_dir = os.path.dirname(os.path.abspath(__file__))
adapt_root = os.path.join(script_dir, "Adaptive-koopman-main")
if os.path.exists(adapt_root) and adapt_root not in sys.path:
    sys.path.insert(0, adapt_root)
from core.koopman_core_linear import KoopDNN_linear  # type: ignore

class HybridKoopmanMPC:
    def __init__(self, model_path, horizon=50, dt=0.02, sim_steps=3000, radius=10.0, omega=0.15):
        """
        初始化混合 Koopman MPC 控制器及仿真参数
        """
        # 1. 基础配置参数
        self.horizon = horizon
        self.dt = dt
        self.sim_steps = sim_steps
        self.radius = radius
        self.omega = omega
        self.n_x = 8
        self.n_u = 2
        
        # 2. 加载模型与预处理器
        self._load_model(model_path)
        
        # 3. 初始化 CasADi 求解器 (符号图只构建一次)
        self._setup_casadi_optimizer()

    def _load_model(self, model_path):
        """内部方法：加载 PyTorch 训练好的 Koopman 模型及其参数"""
        print(f"正在加载混合 Koopman 模型: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型文件！请检查路径: {model_path}")

        model_koop_dnn = torch.load(model_path, weights_only=False)
        self.net = model_koop_dnn.net

        self.A = np.array(model_koop_dnn.A)
        self.B = np.array(model_koop_dnn.B)
        self.C = np.array(model_koop_dnn.C)
        self.n_z = self.A.shape[0]

        self.std_x = self.net.standardizer_x
        self.std_u = self.net.standardizer_u
        self.mu_x, self.scale_x = self.std_x.mean_, self.std_x.scale_
        self.mu_u, self.scale_u = self.std_u.mean_, self.std_u.scale_
        
    def _setup_casadi_optimizer(self):
        """内部方法：构建 CasADi 优化命题（符号计算图）"""
        self.opti = ca.Opti()
        
        # 定义优化变量
        self.Z = self.opti.variable(self.n_z, self.horizon + 1)
        self.U_std = self.opti.variable(self.n_u, self.horizon)
        self.X_phys = self.opti.variable(self.horizon + 1)
        self.Y_phys = self.opti.variable(self.horizon + 1)
        self.Psi_phys = self.opti.variable(self.horizon + 1)
        
        # 定义外部传入的参数
        self.Z0_param = self.opti.parameter(self.n_z)
        self.Pos0_param = self.opti.parameter(3) # [x0, y0, psi0]
        self.Ref_traj = self.opti.parameter(3, self.horizon + 1) # 目标轨迹参考
        
        # 初始状态约束
        self.opti.subject_to(self.Z[:, 0] == self.Z0_param)
        self.opti.subject_to(self.X_phys[0] == self.Pos0_param[0])
        self.opti.subject_to(self.Y_phys[0] == self.Pos0_param[1])
        self.opti.subject_to(self.Psi_phys[0] == self.Pos0_param[2])
        
        cost = 0
        min_thrust, max_thrust = -30.0, 36.5
        
        # 权重设置
        Q_pos = 50.0      
        Q_align = 200.0   
        R_thrust = 0.05   
        R_delta = 10.0    
        Q_r = 5.0         
          
        for k in range(self.horizon):
            # 1. Koopman 线性约束
            self.opti.subject_to(self.Z[:, k+1] == ca.mtimes(self.A, self.Z[:, k]) + ca.mtimes(self.B, self.U_std[:, k]))
            
            # 推力限幅
            U_phys = self.U_std[:, k] * self.scale_u + self.mu_u
            self.opti.subject_to(self.opti.bounded(min_thrust, U_phys[0], max_thrust))
            self.opti.subject_to(self.opti.bounded(min_thrust, U_phys[1], max_thrust))
            
            # 速度提取
            state_std = ca.mtimes(self.C, self.Z[:, k+1])
            u_pred = state_std[3] * self.scale_x[3] + self.mu_x[3]
            v_pred = state_std[4] * self.scale_x[4] + self.mu_x[4]
            r_pred = state_std[5] * self.scale_x[5] + self.mu_x[5]
            
            # 2. 运动学积分
            psi_next = self.Psi_phys[k] + r_pred * self.dt
            x_next = self.X_phys[k] + (u_pred * ca.cos(self.Psi_phys[k]) - v_pred * ca.sin(self.Psi_phys[k])) * self.dt
            y_next = self.Y_phys[k] + (u_pred * ca.sin(self.Psi_phys[k]) + v_pred * ca.cos(self.Psi_phys[k])) * self.dt
            
            self.opti.subject_to(self.Psi_phys[k+1] == psi_next)
            self.opti.subject_to(self.X_phys[k+1] == x_next)
            self.opti.subject_to(self.Y_phys[k+1] == y_next)
            
            # 3. 代价函数计算
            dx = self.X_phys[k+1] - self.Ref_traj[0, k+1]
            dy = self.Y_phys[k+1] - self.Ref_traj[1, k+1]
            
            cost += Q_pos * (dx**2 + dy**2)
            heading_err = self.Psi_phys[k+1] - self.Ref_traj[2, k+1]
            cost += Q_align * (1.0 - ca.cos(heading_err))
            cost += R_thrust * (self.U_std[0, k]**2 + self.U_std[1, k]**2)
            if k > 0:
                cost += R_delta * ca.sumsqr(self.U_std[:, k] - self.U_std[:, k-1])
            cost += Q_r * r_pred**2

        self.opti.minimize(cost)
        opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
        self.opti.solver('ipopt', opts)

    def _lift_to_z(self, state_8d):
        """内部方法：将物理 8维状态 映射为标准化高维 z"""
        x_model = self.std_x.transform(state_8d.reshape(1, -1))
        x_t = torch.from_numpy(x_model.astype(np.float32)).float()
        enc_out = self.net.encode_forward_(x_t).detach().numpy()
        first_obs_const = int(self.net.net_params.get("first_obs_const", 1))
        override_C = bool(self.net.net_params.get("override_C", True))
        
        if override_C:
            z = np.concatenate((np.ones((1, first_obs_const)), x_model[:, :self.n_x], enc_out), axis=1)
        else:
            z = np.concatenate((np.ones((1, first_obs_const)), enc_out), axis=1)
        return z.reshape(-1)

    def _generate_circle_ref(self, current_time):
        """内部方法：生成未来 horizon 步的圆形轨迹基准矩阵"""
        ref_matrix = np.zeros((3, self.horizon + 1))
        for k in range(self.horizon + 1):
            t_f = current_time + k * self.dt
            ref_matrix[0, k] = self.radius * np.sin(self.omega * t_f)
            ref_matrix[1, k] = self.radius * (1.0 - np.cos(self.omega * t_f))
            
            vx = self.radius * self.omega * np.cos(self.omega * t_f)
            vy = self.radius * self.omega * np.sin(self.omega * t_f)
            ref_matrix[2, k] = np.arctan2(vy, vx)
        return ref_matrix

    def _simulate_math_step(self, state_curr, u_phys_action):
        """内部方法：纯数学虚拟环境的前向推演"""
        z_curr = self._lift_to_z(state_curr)
        u_std = (u_phys_action - self.mu_u) / self.scale_u
        
        z_next = self.A @ z_curr + self.B @ u_std
        state_next_std = self.C @ z_next
        
        u_next = state_next_std[3] * self.scale_x[3] + self.mu_x[3]
        v_next = state_next_std[4] * self.scale_x[4] + self.mu_x[4]
        r_next = state_next_std[5] * self.scale_x[5] + self.mu_x[5]
        
        psi_curr = state_curr[2]
        psi_next = psi_curr + r_next * self.dt
        x_next = state_curr[0] + (u_next * np.cos(psi_curr) - v_next * np.sin(psi_curr)) * self.dt
        y_next = state_curr[1] + (u_next * np.sin(psi_curr) + v_next * np.cos(psi_curr)) * self.dt
        
        return np.array([x_next, y_next, psi_next, u_next, v_next, r_next, np.cos(psi_next), np.sin(psi_next)], dtype=np.float32)

    def get_action(self, current_state, ref_traj_matrix):
        """
        公开接口：求解 MPC 获取下一步控制输入
        """
        # 规范化当前角度
        psi_curr = current_state[2]
        psi_curr = (psi_curr + np.pi) % (2 * np.pi) - np.pi
        current_state[2] = psi_curr
        current_state[6] = np.cos(psi_curr)
        current_state[7] = np.sin(psi_curr)

        z_curr = self._lift_to_z(current_state)
        
        self.opti.set_value(self.Z0_param, z_curr)
        self.opti.set_value(self.Pos0_param, [current_state[0], current_state[1], psi_curr])
        self.opti.set_value(self.Ref_traj, ref_traj_matrix)
        
        try:
            sol = self.opti.solve()
            u_opt_std = sol.value(self.U_std[:, 0])
        except Exception:
            u_opt_std = self.opti.debug.value(self.U_std[:, 0])
            
        u_phys_action = u_opt_std * self.scale_u + self.mu_u
        return u_phys_action

    def run_simulation(self):
        """公开接口：运行整个闭环仿真与可视化"""
        print(f"\n--- 开始全封装版 MPC 闭环仿真 (圆形追踪) ---")
        print(f"参数: 半径={self.radius}m, 角速度={self.omega}rad/s, 仿真步数={self.sim_steps}")

        state_curr = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        traj_record = []
        
        for step in range(self.sim_steps):
            current_time = step * self.dt
            traj_record.append([state_curr[0], state_curr[1], state_curr[2]])
            
            # A. 生成目标参考轨迹
            ref_matrix = self._generate_circle_ref(current_time)
            
            # B. 求解 MPC 获取动作
            action = self.get_action(state_curr, ref_matrix)
            
            # C. 环境状态推演
            state_curr = self._simulate_math_step(state_curr, action)
            
            if step % 50 == 0:
                dist_err = np.hypot(state_curr[0] - ref_matrix[0,0], state_curr[1] - ref_matrix[1,0])
                print(f"Step {step:04d} | X: {state_curr[0]:.2f}, Y: {state_curr[1]:.2f} | 误差: {dist_err:.3f}m | 推力: {action[0]:.1f}, {action[1]:.1f}")
                
        self._plot_tracking_result(np.array(traj_record))

    def _plot_tracking_result(self, traj_xy, save_dir="./runs/usv_adaptive_run5/val_traj_compare"):
        """内部方法：绘制高大上轨迹图并保存"""
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "mpc_class_tracking_advanced.png")
        
        fig, ax = plt.subplots(figsize=(10, 10), facecolor='#f4f4f9')
        ax.set_facecolor('#ffffff')

        t_all = np.linspace(0, self.sim_steps * self.dt, self.sim_steps)
        ref_x = self.radius * np.sin(self.omega * t_all)
        ref_y = self.radius * (1.0 - np.cos(self.omega * t_all))
        
        ax.plot(ref_x, ref_y, color='gray', linestyle='--', linewidth=2, label='Reference Circle')
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], color='#1f77b4', linewidth=2.5, alpha=0.8, label='USV Actual Trajectory')
        
        def draw_usv(ax_obj, x, y, psi, scale=1.0, color='#ff7f0e', alpha=0.7):
            L, W = 1.2 * scale, 0.6 * scale 
            hull = np.array([[L/2, 0], [-L/2, W/2], [-L/2, -W/2], [L/2, 0]])
            R = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
            hull_rot = (R @ hull.T).T + np.array([x, y])
            poly = plt.Polygon(hull_rot, closed=True, facecolor=color, edgecolor='black', linewidth=1.2, alpha=alpha, zorder=4)
            ax_obj.add_patch(poly)

        draw_interval = max(1, len(traj_xy) // 20)
        for i in range(0, len(traj_xy), draw_interval):
            draw_usv(ax, traj_xy[i, 0], traj_xy[i, 1], traj_xy[i, 2], scale=1.2, color='#ff7f0e', alpha=0.6)
        
        draw_usv(ax, traj_xy[-1, 0], traj_xy[-1, 1], traj_xy[-1, 2], scale=1.5, color='#d62728', alpha=0.9)

        ax.set_aspect('equal', 'box')
        ax.grid(True, linestyle='--', color='gray', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        ax.set_title("Class-based Hybrid Koopman MPC", fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel("X Position (m)", fontsize=12, fontweight='bold')
        ax.set_ylabel("Y Position (m)", fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n🚀 类重构版高大上轨迹图已保存至: {save_path}")

# ==========================================
# 极简的主函数入口
# ==========================================
if __name__ == "__main__":
    # 配置模型路径
    MODEL_PATH = os.path.join(adapt_root, "saved_models", "usv", "linear", "Koop_arch3.pth")
    
    # 一行代码实例化，所有参数配置通过初始化传入
    mpc_sim = HybridKoopmanMPC(
        model_path=MODEL_PATH, 
        horizon=50, 
        dt=0.02, 
        sim_steps=3000, 
        radius=10.0, 
        omega=0.15
    )
    
    # 一行代码运行仿真与自动可视化
    mpc_sim.run_simulation()