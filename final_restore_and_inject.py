import os
import numpy as np
import shutil

def main():
    # 指向你最原始的 6 维数据文件夹 (3.29sjusvdata3)
    input_dir = "3.29sjusvdata3"
    # 我们生成一个新的最终版数据集文件夹
    output_dir = "3.29sjusvdata3_8d_温和注入"
    os.makedirs(output_dir, exist_ok=True)

    print("=== 开始生成【最终修正版】8 维数据集 (修复推力接反 + 注入直线温和动态) ===")
    
    success_count = 0
    # 第一步：修复真实的 1-53 号数据 (只取反推力，传感器数据绝对不取反！)
    for i in range(1, 54):
        state_path = os.path.join(input_dir, f"sjstate{i}.npy")
        input_path = os.path.join(input_dir, f"sjinput{i}.npy")
        
        if not os.path.exists(state_path) or not os.path.exists(input_path):
            continue
            
        states = np.load(state_path)
        inputs = np.load(input_path)
        
        # A. 状态量：只解包角度，绝对不取反！（保留真实的物理运动学）
        states[:, 2] = np.unwrap(states[:, 2])
        cos_psi = np.cos(states[:, 2]).reshape(-1, 1)
        sin_psi = np.sin(states[:, 2]).reshape(-1, 1)
        # 生成 8 维状态: [x, y, psi, u, v, r, cos_psi, sin_psi]
        states_8d = np.hstack((states, cos_psi, sin_psi))
        
        # B. 控制量：【核心修正】把原始推力取反！纠正电机指令反向的问题
        inputs_fixed = -1.0 * inputs
        
        np.save(os.path.join(output_dir, f"sjstate{i}.npy"), states_8d)
        np.save(os.path.join(output_dir, f"sjinput{i}.npy"), inputs_fixed)
        success_count += 1

    print(f"✅ 成功修复并转换 {success_count} 条轨迹的物理逻辑！")

    # 第二步：注入【温和的】合成直线加速数据 (弥补低速盲区)
    # 这能教网络：正推力产生温和的正加速度，而不是无限大的速度。
    dt = 0.1
    steps = 200
    
    # 合成数据 1：ID 54 (中等推力直线行驶 [50, 50])
    inp_54 = np.full((steps, 2), 50.0, dtype=np.float32)
    st_54 = np.zeros((steps, 8), dtype=np.float32)
    u_vel, x_pos = 0.0, 0.0
    for i in range(steps):
        # 温和加速，最高速度 0.3 m/s
        u_vel = min(0.3, u_vel + (50.0 / 1000.0) * dt)
        x_pos += u_vel * dt
        # [x, y, psi, u, v, r, cos_psi, sin_psi]
        st_54[i] = [x_pos, 0.0, 0.0, u_vel, 0.0, 0.0, 1.0, 0.0]
    
    np.save(os.path.join(output_dir, "sjinput54.npy"), inp_54)
    np.save(os.path.join(output_dir, "sjstate54.npy"), st_54)

    # 合成数据 2：ID 55 (满油门温和加速行驶 [350, 350])
    # 模拟真实船的阻力，最高速度在 1.2 m/s 左右
    inp_55 = np.full((steps, 2), 350.0, dtype=np.float32)
    st_55 = np.zeros((steps, 8), dtype=np.float32)
    u_vel, x_pos = 0.0, 0.0
    for i in range(steps):
        # 满载加速，最高速度 1.2 m/s
        u_vel = min(1.2, u_vel + (350.0 / 800.0) * dt)
        x_pos += u_vel * dt
        st_55[i] = [x_pos, 0.0, 0.0, u_vel, 0.0, 0.0, 1.0, 0.0]

    np.save(os.path.join(output_dir, "sjinput55.npy"), inp_55)
    np.save(os.path.join(output_dir, "sjstate55.npy"), st_55)
    print("✅ 成功注入 54、55 号合成直线加速物理数据(温和版)！")
    print(f"\n🎉 完美物理先验数据集已存入: {output_dir}")

if __name__ == "__main__":
    main()