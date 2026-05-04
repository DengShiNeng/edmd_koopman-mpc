#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚤 USV EDMD 线性化建模与评估 [适配 8维状态 x 2维控制]

- 数据来源: `sjusvdata/sjstate{i}.npy` (T×8) - 状态数据 [x, y, psi, u, v, r, cos_psi, sin_psi]
          `sjusvdata/sjinput{i}.npy` (T×2) - 控制数据 [thrust_left, thrust_right]
- 训练-测试划分: 训练多条轨迹，测试单条轨迹（可重叠可分离）
- 采样时间: dt = 0.1
- 方法: 扩展动态模式分解 (EDMD) 使用多项式基函数
- 输出: A(Φ×Φ), B(Φ×m), C(n×Φ) 及评估与可视化
- 模型保存: `sjmodel/edmdmodel.pkl`
"""

import os
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import pickle

# OpenMP 冲突规避
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ----------------------------
# 配置
# ----------------------------
DT = 0.1
STATE_DIM = 8   # [x, y, psi, u, v, r]
CTRL_DIM = 2    # [thrust_left, thrust_right]

# 多项式基函数配置
POLY_ORDER = 2 # 可调: 1/2/3（对于8维数据，order=2会产生45维基底，非常合适）
INCLUDE_CONST = True

# 数据与输出目录 (⚠️ 请确保这里的 DATA_DIR 指向了我们之前修复过的新 8 维数据集)
DATA_DIR = "4.9sjusvdata1_8d"  
SAVE_DIR = "results/usv/edmd/"
MODELS_DIR = "3.30model1"  
FIGURES_DIR = "edmdfigure"  
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ----------------------------
# 数据加载
# ----------------------------

def load_single_trajectory(trajectory_id: int):
    """
    加载单条轨迹数据
    """
    try:
        states_file = os.path.join(DATA_DIR, f'sjstate{trajectory_id}.npy')
        controls_file = os.path.join(DATA_DIR, f'sjinput{trajectory_id}.npy')
        states = np.load(states_file)  # (T, 8)
        controls = np.load(controls_file)  # (T, 2)
        print(f"  ✅ Trajectory {trajectory_id}: states {states.shape}, controls {controls.shape}")
        return states, controls
    except FileNotFoundError as e:
        print(f"  ❌ Load error for traj {trajectory_id}: {e}")
        return None, None


def load_multiple_trajectories(trajectory_ids):
    """加载多条轨迹，返回 list[states], list[controls]。"""
    all_states, all_controls = [], []
    print(f"📂 Loading {len(trajectory_ids)} training trajectories...")
    for tid in trajectory_ids:
        s, u = load_single_trajectory(tid)
        if s is None:
            return None, None
        all_states.append(s)
        all_controls.append(u)
    return all_states, all_controls

# ----------------------------
# 基函数与EDMD拟合
# ----------------------------

def generate_polynomial_basis_indices(n: int, order: int, include_const: bool):
    """生成多项式指数列表。返回 list[tuple]，每个元组为各维幂次。"""
    indices = []
    def dfs(pos, remaining, current):
        if pos == n:
            if include_const or sum(current) > 0:
                indices.append(tuple(current))
            return
        for p in range(0, remaining + 1):
            current.append(p)
            dfs(pos + 1, remaining - p, current)
            current.pop()
    for total in range(0 if include_const else 1, order + 1):
        dfs(0, total, [])
    return indices


def evaluate_basis_vector(x: np.ndarray, exponents: list):
    """对单个状态 x 评估基函数。"""
    vals = np.empty(len(exponents), dtype=float)
    for i, exp in enumerate(exponents):
        v = 1.0
        for xi, p in zip(x, exp):
            if p == 0:
                continue
            v *= (xi ** p)
        vals[i] = v
    return vals


def batch_evaluate_basis(X: np.ndarray, exponents: list):
    """对一批状态评估基函数。"""
    N = X.shape[0]
    Phi = np.empty((N, len(exponents)), dtype=float)
    for i in range(N):
        Phi[i] = evaluate_basis_vector(X[i], exponents)
    return Phi


def solve_least_squares(Phi_t: np.ndarray, U_t: np.ndarray, Phi_tp1: np.ndarray, reg: float = 0.0):
    """
    通过最小二乘求解 [A B]
    """
    X = np.hstack([Phi_t, U_t])          # (N, Φ+m)
    Y = Phi_tp1                           # (N, Φ)
    XT = X.T                              # (Φ+m, N)
    G = XT @ X                            # (Φ+m, Φ+m)
    if reg > 0:
        G = G + reg * np.eye(G.shape[0])
    W = np.linalg.solve(G, XT @ Y).T      # (Φ, Φ+m)
    A = W[:, :Phi_t.shape[1]]
    B = W[:, Phi_t.shape[1]:]
    return A, B

def solve_output_matrix_C(Phi_t: np.ndarray, X_t: np.ndarray, reg: float = 0.0):
    """
    求解 C 使 x_t ≈ C Phi_t。
    """
    XT = Phi_t.T                 # (Φ, N)
    G = XT @ Phi_t               # (Φ, Φ)
    if reg > 0:
        G = G + reg * np.eye(G.shape[0])
    C = np.linalg.solve(G, XT @ X_t).T   # (n, Φ)
    return C

# ----------------------------
# 训练数据准备
# ----------------------------

def prepare_training_pairs(train_states_list, train_controls_list):
    """
    将多条轨迹拼接为因果安全的训练对
    """
    X_list, U_list, Xn_list = [], [], []
    for states, ctrls in zip(train_states_list, train_controls_list):
        X_list.append(states[:-1])  
        U_list.append(ctrls[:-1])    
        Xn_list.append(states[1:])   
    X_t = np.vstack(X_list)
    U_t = np.vstack(U_list)
    X_tp1 = np.vstack(Xn_list)
    print(f"  ✅ Training pairs: X_t {X_t.shape}, U_t {U_t.shape}, X_tp1 {X_tp1.shape}")
    return X_t, U_t, X_tp1

# ----------------------------
# 快速测试模式相关函数
# ----------------------------

def find_latest_edmd_model(models_dir, train_trajectory_ids, test_trajectory_id):
    model_file = os.path.join(models_dir, 'edmdmodel.pkl')
    if os.path.exists(model_file):
        print(f"  📂 找到已训练EDMD模型: {model_file}")
        return model_file
    else:
        print(f"  ❌ 未找到已训练EDMD模型")
        return None

def quick_test_mode_setup(train_trajectory_ids, test_trajectory_id, models_dir):
    print(f"🚀 快速测试模式：跳过训练，直接使用已训练EDMD模型")
    model_file = find_latest_edmd_model(models_dir, train_trajectory_ids, test_trajectory_id)
    if model_file is None:
        return None, False
    try:
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        return model_data, True
    except Exception as e:
        print(f"  ❌ EDMD模型加载失败: {e}")
        return None, False

def save_edmd_prediction_data(x_pred, test_states, test_controls, t_axis, 
                             train_trajectory_ids, test_trajectory_id, 
                             exponents, poly_order, include_const, 
                             save_name, save_dir="drawdata"):
    os.makedirs(save_dir, exist_ok=True)
    edmd_data = {
        'x_pred': x_pred,
        'test_states': test_states,
        'test_controls': test_controls,
        't_axis': t_axis,
        # 更新为 8 维状态和 2 维控制标签
        'state_labels': ["X Position (m)", "Y Position (m)", "Heading (rad)", 
                        "Surge Velocity (m/s)", "Sway Velocity (m/s)", "Yaw Rate (rad/s)", 
                        "cos(Psi)", "sin(Psi)"],
        'control_labels': ["Thrust Left", "Thrust Right"],
        'dt': t_axis[1] - t_axis[0] if len(t_axis) > 1 else 0.1,
        'simulation_info': {
            'total_steps': len(t_axis),
            'simulation_time': t_axis[-1] if len(t_axis) > 0 else 0,
            'save_timestamp': np.datetime64('now'),
            'train_trajectory_ids': train_trajectory_ids,
            'test_trajectory_id': test_trajectory_id,
            'method': 'EDMD'
        },
        'model_info': {
            'exponents': exponents,
            'poly_order': poly_order,
            'include_const': include_const,
            'basis_dim': len(exponents),
            'dt': DT
        }
    }
    npz_file = os.path.join(save_dir, f"{save_name}.npz")
    np.savez(npz_file, **edmd_data)
    pkl_file = os.path.join(save_dir, f"{save_name}.pkl")
    with open(pkl_file, 'wb') as f:
        pickle.dump(edmd_data, f)
    print(f"📁 EDMD预测数据已保存至 {save_dir}")
    return npz_file, pkl_file

# ----------------------------
# 主流程
# ----------------------------

def main():
    print("🚤 Starting USV 8D EDMD Training & Evaluation")
    print("=" * 80)

    # ========= 轨迹配置 =========
    # 包含了我们之前注入的 54 和 55 号直线行驶先验数据
    train_trajectory_ids = [1,2,3,4,5,6,11,12,13,14,15,16,17,18,19,20,26,27,28,29,30,31,32,33]  # 训练数据ID列表
    test_trajectory_id = [7,8,9,10,21,22,23,24,25,34,35]
    quick_test_mode = False
    train = not quick_test_mode 
    
    save_data = False 
    data_save_name = f"edmd_train_8d_results"  
    drawdata_dir = "drawdata"  

    # 检查可用轨迹
    import glob
    state_files = glob.glob(os.path.join(DATA_DIR, 'sjstate*.npy'))
    available_trajectories = sorted([int(os.path.basename(f).replace('sjstate', '').replace('.npy', '')) 
                                     for f in state_files])
    
    missing_train = [tid for tid in train_trajectory_ids if tid not in available_trajectories]
    if missing_train:
        print(f"⚠️  警告: 以下训练轨迹ID不存在并已被忽略: {missing_train}")
        train_trajectory_ids = [tid for tid in train_trajectory_ids if tid in available_trajectories]
    
    if test_trajectory_id not in available_trajectories:
        print(f"⚠️  警告: 测试轨迹ID {test_trajectory_id} 不存在")
        if available_trajectories:
            test_trajectory_id = available_trajectories[-1]

    # 加载数据
    train_states_list, train_controls_list = load_multiple_trajectories(train_trajectory_ids)
    if train_states_list is None: return
    test_states, test_controls = load_single_trajectory(test_trajectory_id)
    if test_states is None: return

    actual_state_dim = train_states_list[0].shape[1]
    actual_ctrl_dim = train_controls_list[0].shape[1]
    
    print(f"📊 检测到的数据维度: 状态={actual_state_dim}, 控制={actual_ctrl_dim}")
    train_ids_str = f"1_to_{len(train_trajectory_ids)}"
    
    if quick_test_mode:
        model_data, success = quick_test_mode_setup(train_trajectory_ids, test_trajectory_id, MODELS_DIR)
        if not success: return
        A, B, C = model_data['A'], model_data['B'], model_data['C']
        exponents = model_data['exponents']
        poly_order = model_data.get('poly_order', POLY_ORDER)
        include_const = model_data.get('include_const', INCLUDE_CONST)
        saved_state_dim = model_data.get('state_dim', STATE_DIM) 
        if saved_state_dim != actual_state_dim:
            print("❌ 错误: 模型维度不匹配")
            return
        
    elif train:
        print(f"\n🚀 Starting 8D EDMD training...")
        X_t, U_t, X_tp1 = prepare_training_pairs(train_states_list, train_controls_list)
        exponents = generate_polynomial_basis_indices(actual_state_dim, POLY_ORDER, INCLUDE_CONST)
        Phi_dim = len(exponents)
        print(f"  🔢 Basis size (Φ): {Phi_dim} (order={POLY_ORDER}, include_const={INCLUDE_CONST}, state_dim={actual_state_dim})")

        Phi_t = batch_evaluate_basis(X_t, exponents)
        Phi_tp1 = batch_evaluate_basis(X_tp1, exponents)

        print("  🔧 Solving for A, B via least squares (ridge)")
        A, B = solve_least_squares(Phi_t, U_t, Phi_tp1, reg=1e-6)

        print("  🔧 Solving for C")
        C = solve_output_matrix_C(Phi_t, X_t, reg=1e-6)

        model_file = os.path.join(MODELS_DIR, 'edmdmodel.pkl')
        model_data = {
            'A': A, 'B': B, 'C': C,
            'exponents': exponents, 'dt': DT,
            'poly_order': POLY_ORDER, 'include_const': INCLUDE_CONST,
            'state_dim': actual_state_dim, 'ctrl_dim': actual_ctrl_dim,
            'train_trajectory_ids': train_trajectory_ids, 'test_trajectory_id': test_trajectory_id
        }
        with open(model_file, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"  💾 Model saved: {model_file}")
        poly_order, include_const = POLY_ORDER, INCLUDE_CONST

    # ----------------------------
    # 评估：测试轨迹预测
    # ----------------------------
    selected_test_steps = min(50, len(test_states))  
    test_states_T = test_states[:selected_test_steps]     
    test_controls_T = test_controls[:selected_test_steps-1]  

    x0 = test_states_T[0]
    z0 = evaluate_basis_vector(x0, exponents)               

    x_pred = np.zeros((selected_test_steps, actual_state_dim))
    x_pred[0] = x0
    z_t = z0.copy()
    for i in range(selected_test_steps - 1):
        z_t = A @ z_t + B @ test_controls_T[i]
        x_pred[i+1] = C @ z_t

    err = np.linalg.norm(x_pred - test_states_T, axis=1)
    rmse = math.sqrt(np.mean(err**2))
    print(f"  📊 Prediction RMSE ({selected_test_steps} steps): {rmse:.4f}")
    T_selected = np.linspace(0, (selected_test_steps - 1) * DT, selected_test_steps)
    
    if save_data:
        save_edmd_prediction_data(x_pred, test_states_T, test_controls_T, T_selected,
                                  train_trajectory_ids, test_trajectory_id, 
                                  exponents, poly_order, include_const, data_save_name, drawdata_dir)

    # ==================================
    # 绘图部分 (适配 8 维数据修复)
    # ==================================
    default_labels = ["X (m)", "Y (m)", "Heading Psi (rad)",
                     "Surge Vel u (m/s)", "Sway Vel v (m/s)", "Yaw Rate r (rad/s)",
                     "cos(Psi)", "sin(Psi)"]
    state_labels = default_labels[:actual_state_dim] if actual_state_dim <= len(default_labels) else \
                   default_labels + [f"State {i+1}" for i in range(len(default_labels), actual_state_dim)]

    # 1) 状态时间序列对比
    n_cols = 2
    n_rows = (actual_state_dim + n_cols - 1) // n_cols  # 修复了硬编码导致 8维越界报错的问题！
    plt.figure(figsize=(20, 4*n_rows))
    for i in range(actual_state_dim):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.plot(T_selected, test_states_T[:, i], 'g-', label='Ground Truth', linewidth=2.0)
        plt.plot(T_selected, x_pred[:, i], 'r--', label='EDMD Prediction', linewidth=2.0)
        plt.xlabel('Time (s)')
        plt.ylabel(state_labels[i])
        plt.title(f'State {i+1}: {state_labels[i]}')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig1_path = os.path.join(FIGURES_DIR, f'usv_edmd_8d_test_{test_trajectory_id}_states.png')
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.show()

    # 2) 轨迹路径与误差
    position_rmse = math.sqrt(np.mean((x_pred[:, 0] - test_states_T[:, 0])**2 + (x_pred[:, 1] - test_states_T[:, 1])**2))
    state_rmse = [math.sqrt(np.mean((x_pred[:, i] - test_states_T[:, i])**2)) for i in range(actual_state_dim)]

    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.plot(test_states_T[:, 0], test_states_T[:, 1], 'g-', label='Ground Truth', linewidth=3.0)
    plt.plot(x_pred[:, 0], x_pred[:, 1], 'r--', label='EDMD Prediction', linewidth=2.0)
    plt.plot(test_states_T[0, 0], test_states_T[0, 1], 'ko', markersize=8, label='Start')
    plt.plot(test_states_T[-1, 0], test_states_T[-1, 1], 'ro', markersize=8, label=f'End (t={selected_test_steps*DT:.1f}s)')
    plt.xlabel('X (m)'); plt.ylabel('Y (m)')
    plt.title(f'Trajectory Comparison ({selected_test_steps} steps)')
    plt.legend(); plt.grid(True, alpha=0.3); plt.axis('equal')

    plt.subplot(2, 2, 2)
    plt.plot(test_states_T[:, 0], test_states_T[:, 1], 'g-', linewidth=3.0)
    plt.plot(x_pred[:, 0], x_pred[:, 1], 'r--', linewidth=2.0)
    plt.plot(test_states_T[0, 0], test_states_T[0, 1], 'mo', markersize=8, label='Start Point')
    plt.plot(test_states_T[-1, 0], test_states_T[-1, 1], 'ro', markersize=8, label='End Point')
    plt.xlabel('X (m)'); plt.ylabel('Y (m)')
    plt.title(f'Detail\nPos RMSE: {position_rmse:.4f}m')
    plt.legend(); plt.grid(True, alpha=0.3); plt.axis('equal')

    plt.subplot(2, 2, 3)
    plt.plot(T_selected, err, 'r-', linewidth=2)
    plt.xlabel('Time (s)'); plt.ylabel('Error')
    plt.title('Prediction Error vs Time')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 4)
    state_short_labels = ["X","Y","ψ","u","v","r","cosψ","sinψ"]
    bar_labels = [state_short_labels[i] if i < len(state_short_labels) else f"S{i+1}" for i in range(actual_state_dim)]
    colors = ['b','g','r','c','m','y','orange','purple']
    bars = plt.bar(bar_labels, state_rmse, color=colors)
    plt.ylabel('RMSE'); plt.title('State RMSE Comparison')
    plt.xticks(rotation=45); plt.grid(True, alpha=0.3)
    if len(state_rmse) > 0:
        for bar, rmse_val in zip(bars, state_rmse):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(state_rmse)*0.01,
                     f'{rmse_val:.3f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    fig2_path = os.path.join(FIGURES_DIR, f'usv_edmd_8d_test_{test_trajectory_id}_analysis.png')
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.show()

    print("\n🎉 8D USV EDMD Training & Evaluation Completed!")
    print(f"  🔢 Basis size Φ: {Phi_dim}, order={poly_order}, const={include_const}")
    print(f"  ✅ RMSE: {rmse:.4f}, Position RMSE: {position_rmse:.4f}m")

if __name__ == "__main__":
    main()