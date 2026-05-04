#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 shijiusvdata 文件夹中的 parquet 文件提取状态和控制数据
- 按745行分割每个文件
- 提取状态变量：x, y, yaw, vx, vy, wz (6维)
- 提取控制变量：thrust_left, thrust_right, steering_left, steering_right (4维)
- 保存为 .npy 格式到 sjusvdata 文件夹
"""

import pandas as pd
import numpy as np
import os

# 配置参数
SEGMENT_LENGTH = 200  # 每段数据长度（以文件4的行数为准）
INPUT_DIR = '4.16data'  # 输入文件夹
OUTPUT_DIR = '4.17sjusvdata1'  # 输出文件夹
CONTROL_SCALE_FACTOR = 1  # 控制输入缩放系数（控制输入的每个值都会乘以这个常数）

# 状态变量列名（6维）
STATE_COLUMNS = ['x', 'y','yaw', 'vx', 'vy','wz']
# 控制变量列名（4维）
CONTROL_COLUMNS = ['thrust_left', 'thrust_right']

# 输入文件列表
INPUT_FILES = ['1.csv','2.csv','3.csv','4.csv','5.csv','6.csv', '7.csv', '8.csv', '9.csv', '10.csv', '11.csv', '12.csv', '13.csv', '14.csv']
def extract_and_save_data():
    """提取并保存数据"""
    
    # 创建输出文件夹
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"📁 创建输出文件夹: {OUTPUT_DIR}")
    
    # 计数器（用于文件命名）
    file_counter = 1
    
    # 处理每个输入文件
    for input_file in INPUT_FILES:
        file_path = os.path.join(INPUT_DIR, input_file)
        
        if not os.path.exists(file_path):
            print(f"⚠️  警告: 文件不存在 {file_path}，跳过")
            continue
        
        print(f"\n📂 处理文件: {input_file}")
        
        # 读取parquet文件
        #df = pd.read_parquet(file_path)
        df = pd.read_csv(file_path)
        total_rows = len(df)
        print(f"   总行数: {total_rows}")
        
        # 检查必要的列是否存在
        missing_state_cols = [col for col in STATE_COLUMNS if col not in df.columns]
        missing_control_cols = [col for col in CONTROL_COLUMNS if col not in df.columns]
        
        if missing_state_cols:
            print(f"   ❌ 错误: 缺少状态列: {missing_state_cols}")
            continue
        
        if missing_control_cols:
            print(f"   ❌ 错误: 缺少控制列: {missing_control_cols}")
            continue
        
        # 计算可以提取多少个完整的745行段
        num_segments = total_rows // SEGMENT_LENGTH
        print(f"   可提取段数: {num_segments}")
        print(f"   剩余行数: {total_rows % SEGMENT_LENGTH} (将被丢弃)")
        
        # 按段提取数据
        for segment_idx in range(num_segments):
            start_idx = segment_idx * SEGMENT_LENGTH
            end_idx = start_idx + SEGMENT_LENGTH
            
            # 提取该段数据
            segment_df = df.iloc[start_idx:end_idx]
            
            # 提取状态数据（6维）
            state_data = segment_df[STATE_COLUMNS].values.astype(np.float32)
            #state_data[:, 2] = -state_data[:, 2]
            # 提取控制数据（4维）
            control_data = segment_df[CONTROL_COLUMNS].values.astype(np.float32)
            # 将控制输入数据乘以缩放系数
            control_data = control_data * CONTROL_SCALE_FACTOR
            
            # 验证数据形状
            assert state_data.shape == (SEGMENT_LENGTH, 6), f"状态数据形状错误: {state_data.shape}"
            assert control_data.shape == (SEGMENT_LENGTH, 2), f"控制数据形状错误: {control_data.shape}"
            
            # 保存状态数据
            state_filename = f'sjstate{file_counter}.npy'
            state_path = os.path.join(OUTPUT_DIR, state_filename)
            np.save(state_path, state_data)
            
            # 保存控制数据
            control_filename = f'sjinput{file_counter}.npy'
            control_path = os.path.join(OUTPUT_DIR, control_filename)
            np.save(control_path, control_data)
            
            print(f"   ✅ 段 {segment_idx + 1}: 保存 {state_filename} ({state_data.shape}) 和 {control_filename} ({control_data.shape})")
            
            file_counter += 1
    
    print(f"\n🎉 完成！共生成 {file_counter - 1} 对文件（状态+控制）")
    print(f"📁 输出文件夹: {OUTPUT_DIR}")
    
    # 验证生成的文件
    print(f"\n📊 验证生成的文件:")
    state_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.startswith('sjstate') and f.endswith('.npy')])
    control_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.startswith('sjinput') and f.endswith('.npy')])
    
    print(f"   状态文件数量: {len(state_files)}")
    print(f"   控制文件数量: {len(control_files)}")
    
    if len(state_files) > 0:
        # 检查第一个文件验证数据
        sample_state = np.load(os.path.join(OUTPUT_DIR, state_files[0]))
        sample_control = np.load(os.path.join(OUTPUT_DIR, control_files[0]))
        print(f"\n   示例文件验证:")
        print(f"   {state_files[0]}: shape={sample_state.shape}, dtype={sample_state.dtype}")
        print(f"   {control_files[0]}: shape={sample_control.shape}, dtype={sample_control.dtype}")

if __name__ == '__main__':
    extract_and_save_data()
