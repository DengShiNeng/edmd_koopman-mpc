import os
import numpy as np

def main():
    # 指向你最原始的 6 维数据文件夹
    input_dir = "3.29sjusvdata3"
    # 我们生成一个全新的最终版数据集文件夹
    output_dir = "3.29sjusvdata3_8d_FINAL"
    os.makedirs(output_dir, exist_ok=True)

    print("=== 开始生成最终版 8 维数据集 (修复推力反转 + 注入直线先验) ===")
    
    success_count = 0
    # 1. 修复真实的 1-53 号数据
    for i in range(1, 54):
        state_path = os.path.join(input_dir, f"sjstate{i}.npy")
        input_path = os.path.join(input_dir, f"sjinput{i}.npy")
        
        if not os.path.exists(state_path) or not os.path.exists(input_path):
            continue
            
        states = np.load(state_path)
        inputs = np.load(input_path)
        
        # A. 状态量：只解包角度，绝对不改变正负号！（保留真实的物理运动学）
        states[:, 2] = np.unwrap(states[:, 2])
        cos_psi = np.cos(states[:, 2]).reshape(-1, 1)
        sin_psi = np.sin(states[:, 2]).reshape(-1, 1)
        states_8d = np.hstack((states, cos_psi, sin_psi))
        
        # B. 控制量：【核心修正】把推力取反！纠正电机接反的问题
        inputs_fixed = -1.0 * inputs
        
        np.save(os.path.join(output_dir, f"sjstate{i}.npy"), states_8d)
        np.save(os.path.join(output_dir, f"sjinput{i}.npy"), inputs_fixed)
        success_count += 1

    print(f"✅ 成功修复并转换 {success_count} 条真实轨迹！")

    # 2. 注入 54、55 号合成直线数据 (弥补低速直线盲区)
    dt = 0.1
    steps = 200
    
    # 54号：中等推力直线 [200, 200]
    inp_54 = np.full((steps, 2), 200.0, dtype=np.float32)
    st_54 = np.zeros((steps, 8), dtype=np.float32)
    u_vel, x_pos = 0.0, 0.0
    for i in range(steps):
        u_vel = min(1.5, u_vel + (200.0 / 500.0) * dt)
        x_pos += u_vel * dt
        st_54[i] = [x_pos, 0.0, 0.0, u_vel, 0.0, 0.0, 1.0, 0.0]
    
    np.save(os.path.join(output_dir, "sjinput54.npy"), inp_54)
    np.save(os.path.join(output_dir, "sjstate54.npy"), st_54)

    # 55号：满载推力直线 [350, 350]
    inp_55 = np.full((steps, 2), 350.0, dtype=np.float32)
    st_55 = np.zeros((steps, 8), dtype=np.float32)
    u_vel, x_pos = 0.0, 0.0
    for i in range(steps):
        u_vel = min(3.0, u_vel + (350.0 / 300.0) * dt)
        x_pos += u_vel * dt
        st_55[i] = [x_pos, 0.0, 0.0, u_vel, 0.0, 0.0, 1.0, 0.0]

    np.save(os.path.join(output_dir, "sjinput55.npy"), inp_55)
    np.save(os.path.join(output_dir, "sjstate55.npy"), st_55)
    print("✅ 成功注入 54、55 号直线加速物理先验数据！")
    print(f"\n🎉 完美数据集已存入: {output_dir}")

if __name__ == "__main__":
    main()