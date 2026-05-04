# import os
# import numpy as np
# import shutil

# def main():
#     # 1. 定义原数据文件夹和新的 8维数据文件夹
#     input_dir = "4.7sjusvdata1"
#     output_dir = "4.7sjusvdata1_8d"

#     # 如果新文件夹不存在，则自动创建
#     os.makedirs(output_dir, exist_ok=True)

#     print(f"开始将 {input_dir} 下的 6 维数据转换为 8 维...")
#     print(f"生成的新数据将保存在: {output_dir}\n")

#     success_count = 0

#     # 2. 遍历文件编号 1 到 53
#     for i in range(1, 54):
#         state_filename = f"sjstate{i}.npy"
#         input_filename = f"sjinput{i}.npy"

#         state_path = os.path.join(input_dir, state_filename)
#         input_path = os.path.join(input_dir, input_filename)
        
#         out_state_path = os.path.join(output_dir, state_filename)
#         out_input_path = os.path.join(output_dir, input_filename)

#         # 检查原始状态文件是否存在
#         if not os.path.exists(state_path):
#             print(f"⚠️ 警告: 找不到文件 {state_path}，跳过该编号。")
#             continue

#         try:
#             # ==========================================
#             # 核心转换逻辑
#             # ==========================================
#             # 加载 6 维状态数据: [x, y, psi, u, v, r]
#             states = np.load(state_path)
            
#             # 校验一下确保读进来的是 6 维
#             if states.ndim != 2 or states.shape[1] != 6:
#                 print(f"⚠️ 警告: {state_filename} 形状异常 {states.shape}，跳过。")
#                 continue

#             # (关键防爆处理) 强制对 psi 航向角进行连续化解包
#             states[:, 2] = np.unwrap(states[:, 2])

#             # 【必须要加的修正！把反向的物理世界翻转回正常】
#             # states[:, 0] = -states[:, 0]  # X 取反
#             # states[:, 1] = -states[:, 1]  # Y 取反
#             # states[:, 3] = -states[:, 3]  # u (纵向速度) 取反
#             # states[:, 4] = -states[:, 4]  # v (横向速度) 取反
#             # states[:, 2] = states[:, 2] + np.pi # 航向角掉转 180 度

            
#             # 提取解包后的 psi 并计算三角函数特征
#             psi_array = states[:, 2]
#             cos_psi = np.cos(psi_array).reshape(-1, 1)
#             sin_psi = np.sin(psi_array).reshape(-1, 1)

#             # 沿列方向拼接，生成 8 维状态: [x, y, psi, u, v, r, cos_psi, sin_psi]
#             states_8d = np.hstack((states, cos_psi, sin_psi))

#             # 保存新的 8 维状态文件
#             np.save(out_state_path, states_8d)

#             # ==========================================
#             # 保持数据对齐：同步拷贝输入文件
#             # ==========================================
#             if os.path.exists(input_path):
#                 shutil.copy2(input_path, out_input_path)
#             else:
#                 print(f"⚠️ 警告: 找不到对应的输入文件 {input_path}，仅生成了状态文件。")

#             success_count += 1
#             print(f"✅ 成功处理: {state_filename:<12} -> 形状变为 {states_8d.shape}")

#         except Exception as e:
#             print(f"❌ 处理 {state_filename} 时发生错误: {e}")

#     print(f"\n🎉 转换完成！共成功处理 {success_count} 条轨迹。")
#     print(f"下一步建议: 将你的训练代码 (train_usv_adaptive_koopman.py) 中的 'data_dir' 修改为 '{output_dir}'")
#     print(f"并设置 'train_ids': '1-45', 'val_ids': '46-53' 进行训练！")

# if __name__ == "__main__":
#     main()


import os
import numpy as np
import shutil

def main():
    # 1. 定义原数据文件夹和新的 8维数据文件夹
    input_dir = "4.16sjusvdata1"
    output_dir = "4.16sjusvdata1_8d"

    # 如果新文件夹不存在，则自动创建
    os.makedirs(output_dir, exist_ok=True)

    print(f"开始将 {input_dir} 下的 6 维数据转换为 8 维...")
    print(f"生成的新数据将保存在: {output_dir}\n")

    success_count = 0

    # 2. 遍历文件编号 1 到 53
    for i in range(1, 54):
        state_filename = f"sjstate{i}.npy"
        input_filename = f"sjinput{i}.npy"

        state_path = os.path.join(input_dir, state_filename)
        input_path = os.path.join(input_dir, input_filename)
        
        out_state_path = os.path.join(output_dir, state_filename)
        out_input_path = os.path.join(output_dir, input_filename)

        # 检查原始状态文件是否存在
        if not os.path.exists(state_path):
            print(f"⚠️ 警告: 找不到文件 {state_path}，跳过该编号。")
            continue

        try:
            # ==========================================
            # 核心转换逻辑
            # ==========================================
            # 加载 6 维状态数据: [x, y, psi, u, v, r]
            states = np.load(state_path)
            
            # 校验一下确保读进来的是 6 维
            if states.ndim != 2 or states.shape[1] != 6:
                print(f"⚠️ 警告: {state_filename} 形状异常 {states.shape}，跳过。")
                continue

            # (关键防爆处理) 强制对 psi 航向角进行连续化解包
            states[:, 2] = np.unwrap(states[:, 2])

            # 【必须要加的修正！把反向的物理世界翻转回正常】
            # states[:, 0] = -states[:, 0]  # X 取反
            # states[:, 1] = -states[:, 1]  # Y 取反
            # states[:, 3] = -states[:, 3]  # u (纵向速度) 取反
            # states[:, 4] = -states[:, 4]  # v (横向速度) 取反
            # states[:, 2] = states[:, 2] + np.pi # 航向角掉转 180 度

            
            # 提取解包后的 psi 并计算三角函数特征
            psi_array = states[:, 2]
            cos_psi = np.cos(psi_array).reshape(-1, 1)
            sin_psi = np.sin(psi_array).reshape(-1, 1)

            # 沿列方向拼接，生成 8 维状态: [x, y, psi, u, v, r, cos_psi, sin_psi]
            states_8d = np.hstack((states, cos_psi, sin_psi))

            # 保存新的 8 维状态文件
            np.save(out_state_path, states_8d)

            # ==========================================
            # 保持数据对齐：处理 sjinput 文件，交换第一列和第二列
            # ==========================================
            if os.path.exists(input_path):
                # 读取输入数据
                input_data = np.load(input_path)
                # 交换第一列和第二列（索引 0 和 1）
                input_data_swapped = input_data.copy()
                # input_data_swapped[:, [0, 1]] = input_data_swapped[:, [1, 0]]  # 核心交换代码
                # 保存交换后的数据
                np.save(out_input_path, input_data_swapped)
                print(f"🔄 已交换 {input_filename} 的第一列和第二列")
            else:
                print(f"⚠️ 警告: 找不到对应的输入文件 {input_path}，仅生成了状态文件。")

            success_count += 1
            print(f"✅ 成功处理: {state_filename:<12} -> 形状变为 {states_8d.shape}")

        except Exception as e:
            print(f"❌ 处理 {state_filename} 时发生错误: {e}")

    print(f"\n🎉 转换完成！共成功处理 {success_count} 条轨迹。")
    print(f"下一步建议: 将你的训练代码 (train_usv_adaptive_koopman.py) 中的 'data_dir' 修改为 '{output_dir}'")
    print(f"并设置 'train_ids': '1-45', 'val_ids': '46-53' 进行训练！")

if __name__ == "__main__":
    main()