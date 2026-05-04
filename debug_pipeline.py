import os
import numpy as np
import torch
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
adapt_root = os.path.join(script_dir, "Adaptive-koopman-main")
if os.path.exists(adapt_root) and adapt_root not in sys.path:
    sys.path.insert(0, adapt_root)
from core.koopman_core_linear import KoopDNN_linear  # type: ignore

print("=== 第一关：查验新生成的数据集是否真的翻转了 ===")
state_path = "3.29sjusvdata3_8d/sjstate1.npy"
input_path = "3.29sjusvdata3_8d/sjinput1.npy"

if not os.path.exists(state_path):
    print("❌ 找不到 3.29sjusvdata3_8d 文件夹！")
else:
    st = np.load(state_path)
    inp = np.load(input_path)
    print(f"数据输入 T_L={inp[0,0]:.1f}, T_R={inp[0,1]:.1f}")
    print(f"数据状态 u = {st[0, 3]:.4f}")
    if st[0, 3] > 0:
        print("✅ 数据翻转成功！(u 变成了正数)")
    else:
        print("❌ 数据翻转失败！(u 依然是负数，说明之前生成数据的脚本没保存或没覆盖)")

print("\n=== 第二关：查验新训练的模型，给满油门预测结果是什么 ===")
model_path = "./runs/usv_adaptive_run6_dt01/koopman_8d_dt01.pth"
if not os.path.exists(model_path):
    print("❌ 找不到模型文件！")
else:
    model = torch.load(model_path, weights_only=False)
    net = model.net
    A, B, C = np.array(model.A), np.array(model.B), np.array(model.C)
    std_x, std_u = net.standardizer_x, net.standardizer_u
    mu_x, scale_x = std_x.mean_, std_x.scale_
    mu_u, scale_u = std_u.mean_, std_u.scale_

    # 构造静止状态 [x, y, psi, u, v, r, cos(0), sin(0)]
    state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    x_model = std_x.transform(state.reshape(1, -1))
    x_t = torch.from_numpy(x_model.astype(np.float32)).float()
    enc_out = net.encode_forward_(x_t).detach().numpy()
    z_curr = np.concatenate((np.ones((1, 1)), x_model[:, :8], enc_out), axis=1).reshape(-1)

    # 施加满载正推力 [350, 350]
    u_phys = np.array([350.0, 350.0])
    u_std = (u_phys - mu_u) / scale_u

    z_next = A @ z_curr + B @ u_std
    state_next_std = C @ z_next
    u_pred = state_next_std[3] * scale_x[3] + mu_x[3]
    
    print(f"施加推力: [350.0, 350.0]")
    print(f"模型预测的纵向速度 u: {u_pred:.4f} m/s")
    
    if u_pred > 0:
        print("✅ 模型物理正常！(踩油门往前走)")
    else:
        print("❌ 模型物理崩溃！(踩油门往后退)")