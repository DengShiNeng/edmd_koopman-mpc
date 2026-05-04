import os
import numpy as np
import torch
import pickle
import matplotlib.pyplot as plt
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
adapt_root = os.path.join(script_dir, "Adaptive-koopman-main")
if os.path.exists(adapt_root) and adapt_root not in sys.path:
    sys.path.insert(0, adapt_root)
from core.koopman_core_linear import KoopDNN_linear  # type: ignore 
# ==========================================
# ⚙️ 配置与路径 (请根据实际情况微调)
# ==========================================
DT = 0.1
STEPS = 50
# 给定一个显著的差分推力：左舷 300，右舷 100
# 理论物理现象：船应该【向右转】，航向角 Psi 应该【减小】
TEST_THRUST = np.array([300.0, 100.0], dtype=np.float32)

script_dir = os.path.dirname(os.path.abspath(__file__))
dnn_path = os.path.join(script_dir, "runs", "usv_adaptive_run6_dt01", "koopman_8d_dt01.pth")
edmd_path = os.path.join(script_dir, "3.30model1", "edmdmodel.pkl")

def run_diagnostic(model_type="DNN"):
    print(f"\n--- 正在诊断 {model_type} 模型 ---")
    
    # 1. 加载模型与参数
    if model_type == "DNN":
        model_dnn = torch.load(dnn_path, weights_only=False)
        net = model_dnn.net
        A, B, C = np.array(model_dnn.A), np.array(model_dnn.B), np.array(model_dnn.C)
        mu_x, scale_x = net.standardizer_x.mean_, net.standardizer_x.scale_
        mu_u, scale_u = net.standardizer_u.mean_, net.standardizer_u.scale_
    else:
        with open(edmd_path, 'rb') as f:
            data = pickle.load(f)
        A, B, C, exponents = data['A'], data['B'], data['C'], data['exponents']
        # EDMD 通常不带归一化
        mu_x, scale_x = np.zeros(8), np.ones(8)
        mu_u, scale_u = np.zeros(2), np.ones(2)

    # 2. 初始化状态 [x, y, psi, u, v, r, cos, sin]
    # 初始朝向 0 度 (指向 X 轴正方向)
    state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    
    def lift(s):
        if model_type == "DNN":
            s_std = (s.reshape(1, -1) - mu_x) / scale_x
            s_t = torch.from_numpy(s_std.astype(np.float32))
            enc = net.encode_forward_(s_t).detach().numpy()
            return np.concatenate(([1.0], s_std[0, :8], enc[0, :]))
        else:
            # EDMD 升维
            vals = np.ones(len(exponents))
            for i, exp in enumerate(exponents):
                for si, p in zip(s, exp):
                    if p > 0: vals[i] *= (si ** p)
            return vals

    z = lift(state)
    u_std = (TEST_THRUST - mu_u) / scale_u
    
    history = []

    # 3. 仿真循环
    print(f"输入恒定推力: T_L={TEST_THRUST[0]}, T_R={TEST_THRUST[1]}")
    print(f"{'Step':<5} | {'X':<6} | {'Y':<6} | {'Psi(deg)':<10} | {'r(rad/s)':<10}")
    print("-" * 50)

    for i in range(STEPS):
        # 存入历史数据
        history.append(state.copy())
        
        # 动力学演化
        z = A @ z + B @ u_std
        # 观测状态 (标准化空间)
        obs_std = C @ z
        # 反标准化得到物理速度 u, v, r
        u_p = obs_std[3] * scale_x[3] + mu_x[3]
        v_p = obs_std[4] * scale_x[4] + mu_x[4]
        r_p = obs_std[5] * scale_x[5] + mu_x[5]
        
        # 运动学更新 (使用你反馈的数学坐标系: 右转时 Psi 减小)
        x, y, psi = state[0], state[1], state[2]
        psi_next = psi + r_p * DT
        x_next = x + (u_p * np.cos(psi) - v_p * np.sin(psi)) * DT
        y_next = y + (u_p * np.sin(psi) + v_p * np.cos(psi)) * DT
        
        # 更新状态向量用于下一步
        state = np.array([x_next, y_next, psi_next, u_p, v_p, r_p, np.cos(psi_next), np.sin(psi_next)])
        
        if i % 10 == 0:
            print(f"{i:<5} | {x:6.2f} | {y:6.2f} | {np.degrees(psi):10.2f} | {r_p:10.4f}")

    return np.array(history)

# 运行两个模型的诊断
hist_dnn = run_diagnostic("DNN")
hist_edmd = run_diagnostic("EDMD")

# 可视化对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(hist_dnn[:, 0], hist_dnn[:, 1], label='DNN Path')
ax1.plot(hist_edmd[:, 0], hist_edmd[:, 1], label='EDMD Path')
ax1.set_title("X-Y Trajectory (Constant T_L > T_R)")
ax1.legend()

ax2.plot(np.degrees(hist_dnn[:, 2]), label='DNN Psi')
ax2.plot(np.degrees(hist_edmd[:, 2]), label='EDMD Psi')
ax2.set_title("Heading Psi (Degrees)")
ax2.set_ylabel("Degrees")
ax2.legend()
plt.show()