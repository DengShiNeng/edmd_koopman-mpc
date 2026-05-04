import os
import numpy as np

def main():
    output_dir = "3.29sjusvdata3_8d"
    
    if not os.path.exists(output_dir):
        print(f"❌ 找不到文件夹 {output_dir}，请确认路径。")
        return
        
    print("=== 开始向数据集中注入【直线加速】的物理先验 ===")
    
    # 假设你的 traj_length 是 199 (即 200 行)
    # 我们生成 200 步的完美直线加速数据
    steps = 200
    dt = 0.1
    
    # ------------------------------------------------
    # 注入数据 1：中等油门直线前进 [200, 200]
    # ------------------------------------------------
    inp_54 = np.full((steps, 2), 200.0, dtype=np.float32)
    st_54 = np.zeros((steps, 8), dtype=np.float32)
    
    u_vel = 0.0
    x_pos = 0.0
    for i in range(steps):
        # 模拟物理：中等油门下，速度逐渐增加，最高到 1.5m/s
        u_vel = u_vel + (200.0 / 500.0) * dt  # 简单加速度假设
        if u_vel > 1.5: u_vel = 1.5
        x_pos += u_vel * dt
        
        # [x, y, psi, u, v, r, cos_psi, sin_psi]
        st_54[i] = [x_pos, 0.0, 0.0, u_vel, 0.0, 0.0, 1.0, 0.0]
        
    np.save(os.path.join(output_dir, "sjinput54.npy"), inp_54)
    np.save(os.path.join(output_dir, "sjstate54.npy"), st_54)
    print("✅ 成功生成 54 号数据：中等油门直线行驶")

    # ------------------------------------------------
    # 注入数据 2：满油门暴力直线前进 [350, 350]
    # ------------------------------------------------
    inp_55 = np.full((steps, 2), 350.0, dtype=np.float32)
    st_55 = np.zeros((steps, 8), dtype=np.float32)
    
    u_vel = 0.0
    x_pos = 0.0
    for i in range(steps):
        # 模拟物理：满油门下，速度快速增加，最高到 3.0m/s
        u_vel = u_vel + (350.0 / 300.0) * dt
        if u_vel > 3.0: u_vel = 3.0
        x_pos += u_vel * dt
        
        st_55[i] = [x_pos, 0.0, 0.0, u_vel, 0.0, 0.0, 1.0, 0.0]

    np.save(os.path.join(output_dir, "sjinput55.npy"), inp_55)
    np.save(os.path.join(output_dir, "sjstate55.npy"), st_55)
    print("✅ 成功生成 55 号数据：满油门直线行驶")
    
    print("\n🎉 物理先验注入完毕！")
    print("现在请去修改 train_usv_adaptive_koopman.py:")
    print("将 'train_ids' 改为 '1-55'（包含新注入的数据），然后重新训练！")

if __name__ == "__main__":
    main()