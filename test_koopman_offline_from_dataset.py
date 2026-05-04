import os
import sys
import numpy as np
import torch

# 1) 读取训练的 Koopman 模型（含 net/标准化器）
script_dir = os.path.dirname(os.path.abspath(__file__))
adapt_root = os.path.join(script_dir, "Adaptive-koopman-main")
if adapt_root not in sys.path:
    sys.path.insert(0, adapt_root)

# model_path_candidates = [
#     os.path.join(script_dir, "runs", "usv_adaptive_run5", "Koop_arch3.pth"),
#     os.path.join(adapt_root, "saved_models", "usv", "linear", "Koop_arch3.pth"),
# ]
# model_path = next((p for p in model_path_candidates if os.path.exists(p)), None)
# if model_path is None:
#     raise FileNotFoundError("找不到 Koopman 模型文件，请先运行 train_usv_adaptive_koopman.py")

model_path = os.path.join(script_dir, "runs", "usv_adaptive_run6_dt01", "koopman_8d_dt01.pth") 
if not os.path.exists(model_path):
    raise FileNotFoundError(f"找不到 DNN 模型文件！请检查路径: {model_path}")

print("加载 Koopman 模型:", model_path)
model = torch.load(model_path, weights_only=False)
net = model.net
A = np.array(model.A)
B = np.array(model.B)
C = np.array(model.C)

std_x = net.standardizer_x
std_u = net.standardizer_u
mu_x, scale_x = std_x.mean_, std_x.scale_
mu_u, scale_u = std_u.mean_, std_u.scale_

first_obs_const = int(net.net_params.get("first_obs_const", 1))
override_C = bool(net.net_params.get("override_C", True))
state_dim = int(net.net_params.get("state_dim", 8))

# 2) 读取一个轨迹数据
traj_id = 8
X_path = os.path.join(script_dir, f"sjstate{traj_id}.npy")
U_path = os.path.join(script_dir, f"sjinput{traj_id}.npy")
X = np.load(X_path).astype(np.float64)
U = np.load(U_path).astype(np.float64)

# 与训练时一致：翻转 y 轴、unwrap psi
X[:, 1] = -X[:, 1]
X[:, 2] = np.unwrap(X[:, 2])

# 8D 数据（如果原文件已包含 cos/sin，则直接使用）
if X.shape[1] != 8:
    raise ValueError(f"期待 X 维度为 8, 但实际 {X.shape}")
X8 = X.copy()

# 3) 预测（开环统一标准化）
N = len(X8)
z_dim = A.shape[0]

# 函数：从单步 x8->z
def x8_to_z(x8):
    x_std = std_x.transform(x8.reshape(1, -1))
    x_t = torch.from_numpy(x_std.astype(np.float32)).float()
    enc = net.encode_forward_(x_t).detach().numpy().reshape(-1)

    if override_C:
        # 常数+原始状态+编码
        z = np.concatenate((np.ones(first_obs_const), x_std.reshape(-1)[:state_dim], enc), axis=0)
    else:
        z = np.concatenate((np.ones(first_obs_const), enc), axis=0)
    return z

# 准备输入标准化（对每步 U做）
U_std = std_u.transform(U)

z = x8_to_z(X8[0])
X_pred = np.zeros((N, state_dim), dtype=np.float64)

for k in range(N):
    # 推回原空间 y = C z
    x_pred_std = C @ z
    X_pred[k] = x_pred_std * scale_x + mu_x
    if k < N - 1:
        z = A @ z + B @ U_std[k]

# 4) 对比轨迹（xy、psi）及 RMSE
err = X_pred - X8
rmse = np.sqrt(np.mean(err**2, axis=0))
print("RMSE per 8D state:", rmse)
print("整体 RMSE:", np.sqrt(np.mean(err**2)))

import matplotlib.pyplot as plt
plt.figure(figsize=(6, 5))
plt.plot(X8[:, 0], X8[:, 1], 'b-', label='True')
plt.plot(X_pred[:, 0], X_pred[:, 1], 'r--', label='Pred')
plt.axis('equal')
plt.legend()
plt.title('XY trajectory offline: true vs koopman')
plt.xlabel('X'), plt.ylabel('Y')
plt.grid(True)
plt.show()

# 5) 结果存文件
np.save(os.path.join(script_dir, 'X_pred_8d.npy'), X_pred)
print('写入：X_pred_8d.npy')
