import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

import sys

_HERE = Path(__file__).resolve().parent
_ADAPT_ROOT = _HERE / "Adaptive-koopman-main"
if _ADAPT_ROOT.exists():
    sys.path.insert(0, str(_ADAPT_ROOT))

import torch
from sklearn.preprocessing import StandardScaler

from core.koopman_core_linear import KoopmanNetCtrl_linear, KoopDNN_linear  # type: ignore
from core.util import fit_standardizer  # type: ignore
import matplotlib.pyplot as plt


STATE_NAMES = ["x", "y", "psi", "u", "v", "r", "cos_psi", "sin_psi"]
INPUT_NAMES = ["T_L", "T_R"]

"""
========================
使用 Adaptive-koopman 训练无人船 Koopman 模型
========================

运行：
    python train_usv_adaptive_koopman.py

你只需要改 CONFIG 里的参数。
"""

CONFIG: Dict[str, object] = {
    # 无人船数据目录（sjstate*.npy / sjinput*.npy）
    "data_dir": str(_HERE),
    "dt": 0.02,

    # 轨迹编号：可以用字符串 "1-20,25" 或 list[int]
    "train_ids": "1-10",
    "val_ids": "11-13",

    # 每条轨迹参与训练/验证的长度（步数，<= 4000）
    # Adaptive 原论文里 num_snaps 通常是几百到一千，太长训练会很慢
    "traj_length": 299,

    # 输出目录
    "out_dir": str(_HERE / "runs" / "usv_adaptive_run5"),
    "model_path": "saved_models/usv/linear/Koop_arch3.pth",

    # 网络与训练超参数（参考 Planar_Quadrotor_Linear_Adaptive_Koopman_MPC.py）
    "state_dim": 8,
    "ctrl_dim": 2,
    "encoder_hidden_width": 64,
    "encoder_hidden_depth": 2,
    "encoder_output_dim": 16,
    "activation_type": "tanh",   # 'relu' / 'tanh' / 'elu' / 'sigmoid'

    "optimizer": "adam",
    "lr": 1e-4,
    "epochs": 200,      
    "batch_size": 64,

    "lifted_loss_penalty": 0.3,  # alpha
    "l2_reg": 1e-3,
    "l1_reg": 0.0,

    # Override C: 让原状态 x 直接拼进 lifted state（和 Adaptive 一致，强烈建议 True）
    "first_obs_const": True,
    "override_C": True,

    # 是否打印每个 epoch 的 train/val loss
    "print_epoch": True,

    # =============================
    # 可视化：用验证集某条轨迹的输入做开环推进
    # =============================
    "enable_val_visualize": True,
    # 优先用 val_vis_id（真实轨迹编号）；如果为 None，则用 val_vis_index
    "val_vis_id": 11,  # 例如 21
    # val_vis_index 是 val_ids 解析后的索引（0-based）
    "val_vis_index": 0,
}


def _parse_id_list(spec: str) -> List[int]:
    if spec is None or spec == "":
        return []
    out: List[int] = []
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            a_i, b_i = int(a), int(b)
            if b_i < a_i:
                a_i, b_i = b_i, a_i
            out.extend(list(range(a_i, b_i + 1)))
        else:
            out.append(int(chunk))
    seen = set()
    uniq: List[int] = []
    for i in out:
        if i not in seen:
            uniq.append(i)
            seen.add(i)
    return uniq


def _load_usv_pair(data_dir: Path, idx: int) -> Tuple[np.ndarray, np.ndarray]:
    x_path = data_dir / f"sjstate{idx}.npy"
    u_path = data_dir / f"sjinput{idx}.npy"
    if not x_path.exists():
        raise FileNotFoundError(x_path)
    if not u_path.exists():
        raise FileNotFoundError(u_path)
    X = np.load(x_path).astype(np.float64, copy=False)
    U = np.load(u_path).astype(np.float64, copy=False)
    # X[:, 1] = -X[:, 1]  # 翻转 y 轴
    if X.ndim != 2 or X.shape[1] != 8:
        raise ValueError(f"{x_path} expected shape (T,8), got {X.shape}")
    if U.ndim != 2 or U.shape[1] != 2:
        raise ValueError(f"{u_path} expected shape (T,2), got {U.shape}")
    if X.shape[0] != U.shape[0]:
        raise ValueError(f"length mismatch: {x_path} {X.shape[0]} vs {u_path} {U.shape[0]}")
    if not np.isfinite(X).all() or not np.isfinite(U).all():
        raise ValueError(f"non-finite values in traj {idx}")
    return X, U


def _unwrap_psi_inplace(X: np.ndarray, psi_col: int = 2) -> None:
    X[:, psi_col] = np.unwrap(X[:, psi_col])


def _lift_from_x_model_batch(model_koop_dnn: KoopDNN_linear, x_model_batch: np.ndarray) -> np.ndarray:
    """
    将标准化空间的 x_model_batch (N, state_dim) lift 到 z 空间 (N, n_z)。
    """
    net = model_koop_dnn.net
    net_params = net.net_params
    first_obs_const = int(net_params["first_obs_const"])
    override_C = bool(net_params["override_C"])
    n = int(net_params["state_dim"])

    x_t = torch.from_numpy(x_model_batch.astype(np.float32, copy=False)).float()
    enc_out = net.encode_forward_(x_t).detach().numpy()  # (N, encoder_output_dim)

    if override_C:
        z = np.concatenate(
            (np.ones((x_model_batch.shape[0], first_obs_const)), x_model_batch[:, :n], enc_out),
            axis=1,
        )
    else:
        z = np.concatenate(
            (np.ones((x_model_batch.shape[0], first_obs_const)), enc_out),
            axis=1,
        )
    return z


def _simulate_open_loop_on_one_traj(
    model_koop_dnn: KoopDNN_linear,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    standardizer_x: StandardScaler,
    standardizer_u: StandardScaler,
    x_traj_phys: np.ndarray,
    u_traj_phys: np.ndarray,
) -> np.ndarray:
    """
    用离散动力学（标准化空间）开环推进：
      z_{k+1} = A z_k + B u_k
      x_{k+1} = C z_{k+1}
    返回物理空间预测轨迹，与 x_traj_phys 同 shape：(T+1, 6)
    """
    x_traj_phys = np.asarray(x_traj_phys, dtype=float)
    u_traj_phys = np.asarray(u_traj_phys, dtype=float)
    T = u_traj_phys.shape[0]

    x_model = standardizer_x.transform(x_traj_phys)  # (T+1, n)
    u_model = standardizer_u.transform(u_traj_phys)  # (T, m)

    z_curr = _lift_from_x_model_batch(model_koop_dnn, x_model[0:1]).reshape(-1)  # (n_z,)
    x_pred_model = np.zeros_like(x_model)
    x_pred_model[0, :] = (C @ z_curr).reshape(-1)

    for k in range(T):
        z_next = A @ z_curr + B @ u_model[k, :]
        x_pred_model[k + 1, :] = (C @ z_next).reshape(-1)
        z_curr = z_next

    x_pred_phys = standardizer_x.inverse_transform(x_pred_model)
    return x_pred_phys


def build_quad_format_dataset(
    data_dir: Path,
    traj_ids: Sequence[int],
    traj_length: int,
    unwrap_psi: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造与 planar quad 训练相同格式的数据：
      X: (num_traj, traj_length+1, state_dim)
      U: (num_traj, traj_length,   ctrl_dim)
    """
    traj_ids = list(traj_ids)
    num_traj = len(traj_ids)
    if num_traj == 0:
        raise ValueError("no trajectory ids")

    X_all = np.empty((num_traj, traj_length + 1, 8), dtype=np.float64)
    U_all = np.empty((num_traj, traj_length, 2), dtype=np.float64)

    for k, idx in enumerate(traj_ids):
        X, U = _load_usv_pair(data_dir, idx)
        if unwrap_psi:
            _unwrap_psi_inplace(X, psi_col=2)
        if X.shape[0] < traj_length + 1:
            raise ValueError(f"traj {idx} length {X.shape[0]} < traj_length+1={traj_length+1}")
        X_all[k, :, :] = X[: traj_length + 1, :]
        U_all[k, :, :] = U[:traj_length, :]

    return X_all, U_all


def main() -> None:
    data_dir = Path(str(CONFIG["data_dir"]))
    out_dir = Path(str(CONFIG["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    dt = float(CONFIG.get("dt", 0.01))
    traj_length = int(CONFIG.get("traj_length", 500))

    train_ids = _parse_id_list(CONFIG["train_ids"])
    val_ids = _parse_id_list(CONFIG["val_ids"])
    if not train_ids or not val_ids:
        raise ValueError("train_ids / val_ids 不能为空")
    if set(train_ids) & set(val_ids):
        raise ValueError(f"train_ids 与 val_ids 有重叠: {sorted(set(train_ids)&set(val_ids))}")

    # 构造训练/验证数据，形状与 Adaptive 原项目一致
    xs_train, us_train = build_quad_format_dataset(data_dir, train_ids, traj_length, unwrap_psi=True)
    xs_val, us_val = build_quad_format_dataset(data_dir, val_ids, traj_length, unwrap_psi=True)

    num_train, _, num_states = xs_train.shape
    _, _, num_inputs = us_train.shape
    print(f"Train X shape: {xs_train.shape}, U shape: {us_train.shape}")
    print(f"Val   X shape: {xs_val.shape}, U shape: {us_val.shape}")

    # 标准化（与原 planar 代码一致：把所有轨迹展成二维后拟合 scaler）
    standardizer_x = fit_standardizer(xs_train, StandardScaler(), flattened=False)
    standardizer_u = fit_standardizer(us_train, StandardScaler(), flattened=False)

    # 网络参数
    net_params = {
        "state_dim": int(CONFIG["state_dim"]),
        "ctrl_dim": int(CONFIG["ctrl_dim"]),
        "encoder_hidden_width": int(CONFIG["encoder_hidden_width"]),
        "encoder_hidden_depth": int(CONFIG["encoder_hidden_depth"]),
        "encoder_output_dim": int(CONFIG["encoder_output_dim"]),
        "optimizer": str(CONFIG["optimizer"]),
        "activation_type": str(CONFIG["activation_type"]),
        "lr": float(CONFIG["lr"]),
        "epochs": int(CONFIG["epochs"]),
        "batch_size": int(CONFIG["batch_size"]),
        "lifted_loss_penalty": float(CONFIG["lifted_loss_penalty"]),
        "l2_reg": float(CONFIG["l2_reg"]),
        "l1_reg": float(CONFIG["l1_reg"]),
        "first_obs_const": bool(CONFIG.get("first_obs_const", True)),
        "override_C": bool(CONFIG.get("override_C", True)),
        "dt": dt,
    }

    # 构建网络与训练器
    net = KoopmanNetCtrl_linear(net_params, standardizer_x=standardizer_x, standardizer_u=standardizer_u)
    model_koop_dnn = KoopDNN_linear(net)
    model_koop_dnn.set_datasets(xs_train, u_train=us_train, x_val=xs_val, u_val=us_val)

    print("Start training Adaptive Koopman (linear, with control) on USV data ...")
    model_koop_dnn.model_pipeline(net_params, print_epoch=bool(CONFIG.get("print_epoch", True)))
    model_koop_dnn.construct_koopman_model()

    # =============================
    # 可视化验证集某条轨迹的开环预测效果
    # =============================
    if bool(CONFIG.get("enable_val_visualize", False)):
        enable = True
        val_vis_id = CONFIG.get("val_vis_id", None)
        val_vis_index = int(CONFIG.get("val_vis_index", 0))

        if val_vis_id is not None:
            val_vis_id = int(val_vis_id)
            if val_vis_id not in val_ids:
                raise ValueError(f"val_vis_id={val_vis_id} 不在 val_ids={val_ids}")
            vis_idx = val_ids.index(val_vis_id)
        else:
            vis_idx = max(0, min(val_vis_index, len(val_ids) - 1))

        x_true = xs_val[vis_idx]  # (T+1, 6)
        u_true = us_val[vis_idx]  # (T, 2)

        A = np.array(model_koop_dnn.A, dtype=float)
        B = np.array(model_koop_dnn.B, dtype=float)
        C = np.array(model_koop_dnn.C, dtype=float)

        x_pred = _simulate_open_loop_on_one_traj(
            model_koop_dnn=model_koop_dnn,
            A=A,
            B=B,
            C=C,
            standardizer_x=standardizer_x,
            standardizer_u=standardizer_u,
            x_traj_phys=x_true,
            u_traj_phys=u_true,
        )

        err = x_pred - x_true
        rmse_each = np.sqrt(np.mean(err * err, axis=0))
        rmse_total = float(np.sqrt(np.mean(err * err)))

        print("\n=== Val trajectory open-loop compare ===")
        print(f"  visualizing val_vis_index={vis_idx}, val_traj_id={val_ids[vis_idx]}")
        print(f"  RMSE_total = {rmse_total:.6f}")
        print(f"  RMSE_each  = {rmse_each}")

        t_axis = dt * np.arange(traj_length + 1, dtype=float)
        vis_dir = out_dir / "val_traj_compare"
        vis_dir.mkdir(parents=True, exist_ok=True)
        traj_name = f"id{val_ids[vis_idx]}_idx{vis_idx}"

        # XY 平面轨迹对比
        plt.figure(figsize=(7.5, 6.5))
        plt.plot(x_true[:, 0], x_true[:, 1], "b--", linewidth=2.0, label="true")
        plt.plot(x_pred[:, 0], x_pred[:, 1], "r-", linewidth=2.0, label="pred")
        plt.plot([x_true[0, 0]], [x_true[0, 1]], "ko", label="start")
        plt.plot([x_true[-1, 0]], [x_true[-1, 1]], "gx", markersize=10, mew=2, label="end")
        plt.axis("equal")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title(f"USV Val Trajectory, RMSE={rmse_total:.4f}, {traj_name}")
        plt.tight_layout()
        plt.savefig(vis_dir / f"traj_xy_{traj_name}.png", dpi=300)
        plt.close()

        # 8 维状态对比
        plt.figure(figsize=(15, 7))
        for i in range(8):
            plt.subplot(2, 4, i + 1)
            plt.plot(t_axis, x_true[:, i], "b--", linewidth=1.8, label="true")
            plt.plot(t_axis, x_pred[:, i], "r-", linewidth=1.8, label="pred")
            plt.ylabel(STATE_NAMES[i])
            plt.grid(True, alpha=0.2)
            if i == 0:
                plt.legend()
        plt.xlabel("t (s)")
        plt.suptitle(f"State comparison, {traj_name}")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(vis_dir / f"state_{traj_name}.png", dpi=300)
        plt.close()

    # 保存 torch 模型（与原项目一致）
    model_save_path = _ADAPT_ROOT / CONFIG["model_path"]
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model_koop_dnn, model_save_path)

    # 同时在 out_dir 下也保存一份矩阵 A,B,C 和配置，方便你直接使用
    A = np.array(model_koop_dnn.A)
    B = np.array(model_koop_dnn.B) if model_koop_dnn.B is not None else None
    C = np.array(model_koop_dnn.C)
    np.save(out_dir / "A.npy", A)
    if B is not None:
        np.save(out_dir / "B.npy", B)
    np.save(out_dir / "C.npy", C)

    import pickle

    summary = {
        "dt": dt,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "traj_length": traj_length,
        "net_params": net_params,
        "STATE_NAMES": STATE_NAMES,
        "INPUT_NAMES": INPUT_NAMES,
        "model_save_path": str(model_save_path),
        "A_shape": A.shape,
        "B_shape": None if B is None else B.shape,
        "C_shape": C.shape,
    }
    with open(out_dir / "run_summary.pkl", "wb") as f:
        pickle.dump(summary, f)

    print("\n=== Done (Adaptive Koopman training on USV) ===")
    print("Saved torch model to:", model_save_path)
    print("Saved A/B/C and summary to:", out_dir)


if __name__ == "__main__":
    main()

