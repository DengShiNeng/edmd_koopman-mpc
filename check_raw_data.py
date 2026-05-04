import numpy as np
import os

# 读取第一条轨迹的前 20 行数据看看
input_path = "3.29sjusvdata3_8d/sjinput1.npy"
state_path = "3.29sjusvdata3_8d/sjstate1.npy"

if not os.path.exists(input_path) or not os.path.exists(state_path):
    print("找不到文件，请随便换一个存在的 sjinput.npy 和 sjstate.npy 的编号")
else:
    inputs = np.load(input_path)
    states = np.load(state_path)

    print("=== 原始真实数据抽查 (前 15 步) ===")
    print(f"{'步数':<5} | {'左推力(T_L)':<12} | {'右推力(T_R)':<12} | {'纵向速度(u)':<12} | {'X坐标':<10}")
    print("-" * 60)
    for i in range(15):
        t_l = inputs[i, 0]
        t_r = inputs[i, 1]
        u_vel = states[i, 3]  # u 速度
        x_pos = states[i, 0]  # x 坐标
        print(f"{i:<7} | {t_l:<14.2f} | {t_r:<14.2f} | {u_vel:<14.4f} | {x_pos:<10.4f}")