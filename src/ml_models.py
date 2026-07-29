"""機器學習預測模組 - 傳統 ML + 深度學習"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from .utils import NUM_COUNT, DRAW_SIZE
from .feature_engineering import build_ml_dataset, build_sequence_dataset
from .crawler import get_numbers_array


# ---------------------------------------------------------------------------
# 模型定義
# ---------------------------------------------------------------------------

def get_traditional_models(params: dict | None = None) -> dict:
    """取得所有傳統 ML 模型"""
    params = params or {}

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=params.get("lr_C", 1.0),
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=params.get("rf_n_estimators", 100),
            max_depth=params.get("rf_max_depth", 10),
            random_state=42,
            n_jobs=-1,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=params.get("knn_n_neighbors", 5),
        ),
    }

    # SVM - 較慢，可選擇性啟用
    if params.get("enable_svm", True):
        models["SVM (RBF)"] = SVC(
            kernel="rbf",
            probability=True,
            C=params.get("svm_C", 1.0),
            random_state=42,
        )

    # XGBoost
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=params.get("xgb_n_estimators", 100),
            max_depth=params.get("xgb_max_depth", 6),
            learning_rate=params.get("xgb_lr", 0.1),
            random_state=42,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )
    except ImportError:
        pass

    # LightGBM
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=params.get("lgbm_n_estimators", 100),
            max_depth=params.get("lgbm_max_depth", 6),
            learning_rate=params.get("lgbm_lr", 0.1),
            random_state=42,
            verbose=-1,
        )
    except ImportError:
        pass

    return models


# ---------------------------------------------------------------------------
# 深度學習模型 (PyTorch)
# ---------------------------------------------------------------------------

def _get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLPModel:
    """多層感知器"""

    def __init__(self, input_dim: int, hidden_dims: list[int] | None = None):
        import torch
        import torch.nn as nn

        self.device = _get_device()
        hidden_dims = hidden_dims or [128, 64, 32]

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.Dropout(0.3)])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers).to(self.device)
        self.scaler = StandardScaler()

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 50, batch_size: int = 512):
        import torch
        import torch.nn as nn

        X_scaled = self.scaler.fit_transform(X)
        X_t = torch.FloatTensor(X_scaled).to(self.device)
        y_t = torch.FloatTensor(y).unsqueeze(1).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.BCELoss()

        self.model.train()
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for _ in range(epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                pred = self.model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled).to(self.device)
        self.model.eval()
        with torch.no_grad():
            probs = self.model(X_t).cpu().numpy().flatten()
        return probs


class LSTMModel:
    """LSTM 序列模型"""

    def __init__(self, input_dim: int = NUM_COUNT, hidden_dim: int = 128, n_layers: int = 2):
        import torch
        import torch.nn as nn

        self.device = _get_device()
        self.hidden_dim = hidden_dim

        class _LSTM(nn.Module):
            def __init__(self_m):
                super().__init__()
                self_m.lstm = nn.LSTM(input_dim, hidden_dim, n_layers, batch_first=True, dropout=0.3)
                self_m.fc = nn.Sequential(
                    nn.Linear(hidden_dim, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, input_dim),
                    nn.Sigmoid(),
                )

            def forward(self_m, x):
                lstm_out, _ = self_m.lstm(x)
                return self_m.fc(lstm_out[:, -1, :])

        self.model = _LSTM().to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30, batch_size: int = 32):
        import torch
        import torch.nn as nn

        X_t = torch.FloatTensor(X).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.BCELoss()

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        for _ in range(epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                pred = self.model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch
        X_t = torch.FloatTensor(X).to(self.device)
        self.model.eval()
        with torch.no_grad():
            return self.model(X_t).cpu().numpy()


class TransformerModel:
    """Transformer 序列模型"""

    def __init__(self, input_dim: int = NUM_COUNT, d_model: int = 64, nhead: int = 4, n_layers: int = 2):
        import torch
        import torch.nn as nn

        self.device = _get_device()

        class _Transformer(nn.Module):
            def __init__(self_m):
                super().__init__()
                self_m.input_proj = nn.Linear(input_dim, d_model)
                self_m.pos_encoding = nn.Parameter(torch.randn(1, 100, d_model) * 0.1)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dim_feedforward=128,
                    dropout=0.3, batch_first=True,
                )
                self_m.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
                self_m.fc = nn.Sequential(
                    nn.Linear(d_model, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, input_dim),
                    nn.Sigmoid(),
                )

            def forward(self_m, x):
                seq_len = x.size(1)
                x = self_m.input_proj(x) + self_m.pos_encoding[:, :seq_len, :]
                x = self_m.encoder(x)
                return self_m.fc(x[:, -1, :])

        self.model = _Transformer().to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30, batch_size: int = 32):
        import torch
        import torch.nn as nn

        X_t = torch.FloatTensor(X).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.BCELoss()

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        for _ in range(epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                pred = self.model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch
        X_t = torch.FloatTensor(X).to(self.device)
        self.model.eval()
        with torch.no_grad():
            return self.model(X_t).cpu().numpy()


# ---------------------------------------------------------------------------
# 訓練 & 評估
# ---------------------------------------------------------------------------

def auc_null_z(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """計算 AUC 及其對 H0: AUC = 0.5 的 z 值

    不能用「跨 fold 的 AUC 標準差」來估誤差 —— TimeSeriesSplit 的訓練集是逐步
    成長且互相嵌套的，fold 之間高度相關，標準差會嚴重低估真實抽樣誤差。
    （實測 Logistic Regression 的 fold 間 std 只有 0.0007，會把 AUC=0.5038
    誤判成 z=9.4 的「顯著」訊號，正好犯下本模組想避免的雜訊放大。）

    正確做法是用 Mann-Whitney U 統計量在虛無假設下的精確標準誤：
        SE0 = sqrt((n_pos + n_neg + 1) / (12 * n_pos * n_neg))
    這是 AUC=0.5 時的理論標準誤，與樣本數直接掛鉤。

    Returns:
        (auc, z)
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0
    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        return 0.5, 0.0
    se0 = np.sqrt((n_pos + n_neg + 1) / (12.0 * n_pos * n_neg))
    return auc, float((auc - 0.5) / se0) if se0 > 0 else 0.0


def draw_level_splits(n_rows: int, n_splits: int):
    """以「期」為單位做 walk-forward 切分

    X 的排列是每期連續 49 列。直接對列索引做 TimeSeriesSplit 會讓切點落在
    某一期的 49 個號碼中間，把同一期的號碼分到 train 和 val 兩側 —— 同期洩漏。
    這裡先對「期」切分，再展開成列索引。
    """
    n_draws = n_rows // NUM_COUNT
    offsets = np.arange(NUM_COUNT)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    for tr_draws, va_draws in tscv.split(np.arange(n_draws)):
        tr_rows = (tr_draws[:, None] * NUM_COUNT + offsets).ravel()
        va_rows = (va_draws[:, None] * NUM_COUNT + offsets).ravel()
        yield tr_rows, va_rows


def train_traditional_models(
    df: pd.DataFrame,
    model_params: dict | None = None,
    n_splits: int = 3,
    progress_callback=None,
) -> dict:
    """訓練所有傳統 ML 模型

    Returns:
        dict with model_name -> {model, metrics, feature_importances, probabilities}
        probabilities 是「下一期」49 個號碼的預測機率（非最新已開出的一期）。
    """
    X, y, X_next = build_ml_dataset(df)
    if len(X) == 0:
        return {}

    models = get_traditional_models(model_params)

    results = {}
    total_models = len(models)

    for idx, (name, model) in enumerate(models.items()):
        if progress_callback:
            progress_callback(idx, total_models, f"訓練 {name}...")

        try:
            cv_aucs = []
            cv_f1s = []
            oof_y, oof_p = [], []  # 蒐集 out-of-fold 預測，用來算整體顯著性

            for train_idx, val_idx in draw_level_splits(len(X), n_splits):
                # scaler 只能看訓練集。原本在 CV 之前就 fit_transform 全部資料，
                # 等於把驗證集的分佈資訊洩漏進標準化參數。
                fold_scaler = StandardScaler()
                X_train = fold_scaler.fit_transform(X[train_idx])
                X_val = fold_scaler.transform(X[val_idx])
                y_train, y_val = y[train_idx], y[val_idx]

                model.fit(X_train, y_train)

                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_val)[:, 1]
                else:
                    y_prob = model.decision_function(X_val)

                fold_auc, _ = auc_null_z(y_val, y_prob)
                cv_aucs.append(fold_auc)
                oof_y.append(y_val)
                oof_p.append(y_prob)
                y_pred = (y_prob > 0.5).astype(int)
                cv_f1s.append(f1_score(y_val, y_pred, zero_division=0))

            # 用全部資料重新訓練（scaler 也在此重新 fit）
            final_scaler = StandardScaler()
            X_scaled = final_scaler.fit_transform(X)
            model.fit(X_scaled, y)

            # 預測「下一期」：用 X_next，不是 X 的最後 49 列
            next_scaled = final_scaler.transform(X_next)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(next_scaled)[:, 1]
            else:
                probs = model.decision_function(next_scaled)
                probs = 1 / (1 + np.exp(-probs))  # sigmoid

            # 特徵重要性
            feat_imp = None
            if hasattr(model, "feature_importances_"):
                feat_imp = model.feature_importances_
            elif hasattr(model, "coef_"):
                feat_imp = np.abs(model.coef_).flatten()

            n_folds = max(len(cv_aucs), 1)
            pooled_auc, pooled_z = auc_null_z(
                np.concatenate(oof_y), np.concatenate(oof_p)
            )
            results[name] = {
                "model": model,
                "scaler": final_scaler,
                "metrics": {
                    "auc_roc": float(np.mean(cv_aucs)),
                    "f1": float(np.mean(cv_f1s)),
                    "cv_auc_std": float(np.std(cv_aucs)),
                    "n_folds": n_folds,
                    "oof_auc": pooled_auc,
                    "auc_z": pooled_z,
                },
                "feature_importances": feat_imp,
                "probabilities": probs,
            }
        except Exception as e:
            results[name] = {
                "model": None,
                "error": str(e),
                "metrics": {"auc_roc": 0, "f1": 0, "cv_auc_std": 0, "n_folds": 0},
                "probabilities": np.ones(NUM_COUNT) / NUM_COUNT,
            }

    if progress_callback:
        progress_callback(total_models, total_models, "傳統模型訓練完成！")

    return results


def train_deep_learning_models(
    df: pd.DataFrame,
    epochs: int = 30,
    progress_callback=None,
) -> dict:
    """訓練深度學習模型 (MLP, LSTM, Transformer)"""
    results = {}
    dl_models = ["MLP", "LSTM", "Transformer"]
    total = len(dl_models)

    # MLP 使用 tabular 資料
    if progress_callback:
        progress_callback(0, total, "訓練 MLP...")

    try:
        X, y, X_next = build_ml_dataset(df)
        if len(X) > 0:
            # 切點對齊到「期」的邊界，避免同一期的 49 個號碼被切開
            split = (int(len(X) * 0.8) // NUM_COUNT) * NUM_COUNT
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

            mlp = MLPModel(input_dim=X.shape[1])
            mlp.fit(X_train, y_train, epochs=epochs)

            val_probs = mlp.predict_proba(X_val)
            auc, auc_z = auc_null_z(y_val, val_probs)

            # 預測下一期（X_next，不是 X 的最後 49 列）
            probs = mlp.predict_proba(X_next)

            results["MLP"] = {
                "model": mlp,
                "metrics": {
                    "auc_roc": auc, "oof_auc": auc, "auc_z": auc_z,
                    "cv_auc_std": 0.0, "n_folds": 1,
                },
                "probabilities": probs,
            }
    except Exception as e:
        results["MLP"] = {
            "model": None,
            "error": str(e),
            "metrics": {"auc_roc": 0},
            "probabilities": np.ones(NUM_COUNT) / NUM_COUNT,
        }

    # LSTM
    if progress_callback:
        progress_callback(1, total, "訓練 LSTM...")

    try:
        X_seq, y_seq, X_seq_next = build_sequence_dataset(df, seq_len=20)
        if len(X_seq) > 0:
            split = int(len(X_seq) * 0.8)
            X_train, X_val = X_seq[:split], X_seq[split:]
            y_train, y_val = y_seq[:split], y_seq[split:]

            lstm = LSTMModel()
            lstm.fit(X_train, y_train, epochs=epochs)

            val_probs = lstm.predict_proba(X_val)
            auc, auc_z = auc_null_z(y_val, val_probs)

            # 預測下一期（X_seq_next 的視窗涵蓋到最新一期；X_seq[-1] 只到前一期）
            probs = lstm.predict_proba(X_seq_next).flatten()

            results["LSTM"] = {
                "model": lstm,
                "metrics": {
                    "auc_roc": auc, "oof_auc": auc, "auc_z": auc_z,
                    "cv_auc_std": 0.0, "n_folds": 1,
                },
                "probabilities": probs,
            }
    except Exception as e:
        results["LSTM"] = {
            "model": None,
            "error": str(e),
            "metrics": {"auc_roc": 0},
            "probabilities": np.ones(NUM_COUNT) / NUM_COUNT,
        }

    # Transformer
    if progress_callback:
        progress_callback(2, total, "訓練 Transformer...")

    try:
        X_seq, y_seq, X_seq_next = build_sequence_dataset(df, seq_len=20)
        if len(X_seq) > 0:
            split = int(len(X_seq) * 0.8)
            X_train, X_val = X_seq[:split], X_seq[split:]
            y_train, y_val = y_seq[:split], y_seq[split:]

            transformer = TransformerModel()
            transformer.fit(X_train, y_train, epochs=epochs)

            val_probs = transformer.predict_proba(X_val)
            auc, auc_z = auc_null_z(y_val, val_probs)

            probs = transformer.predict_proba(X_seq_next).flatten()

            results["Transformer"] = {
                "model": transformer,
                "metrics": {
                    "auc_roc": auc, "oof_auc": auc, "auc_z": auc_z,
                    "cv_auc_std": 0.0, "n_folds": 1,
                },
                "probabilities": probs,
            }
    except Exception as e:
        results["Transformer"] = {
            "model": None,
            "error": str(e),
            "metrics": {"auc_roc": 0},
            "probabilities": np.ones(NUM_COUNT) / NUM_COUNT,
        }

    if progress_callback:
        progress_callback(total, total, "深度學習模型訓練完成！")

    return results


def auc_significance(metrics: dict) -> float:
    """取出模型 AUC 顯著高於 0.5 的 z 值（由 auc_null_z 在驗證集上算出）"""
    return float(metrics.get("auc_z", 0.0))


def ensemble_predictions(
    model_results: dict,
    weights: dict | None = None,
    z_threshold: float = 2.0,
    return_info: bool = False,
):
    """Ensemble：加權平均所有模型預測

    權重規則（取代原本的 `max(auc - 0.45, 0.05)`）：
      原公式會把 AUC 0.52 給 0.07 權重、0.48 給 0.05 權重。但當真實 AUC 就是
      0.5 時，這些差異全是抽樣雜訊 —— 等於在放大雜訊，還讓使用者以為模型有優劣。

      改為：只有 CV AUC 顯著高於 0.5（z > z_threshold）的模型才依 (auc-0.5) 加權。
      若沒有任何模型達標，代表沒有證據能區分模型好壞，此時退回等權平均。

    Args:
        return_info: True 時回傳 (probs, info)，info 含各模型 z 值與是否有顯著模型

    Returns:
        機率向量 (49,)；return_info=True 時為 (probs, info)
    """
    uniform = np.ones(NUM_COUNT) / NUM_COUNT
    info = {"per_model": {}, "any_significant": False, "scheme": "uniform"}

    if not model_results:
        return (uniform, info) if return_info else uniform

    names, all_probs, zs = [], [], []
    for name, result in model_results.items():
        probs = result.get("probabilities")
        if probs is None or len(probs) != NUM_COUNT:
            continue
        metrics = result.get("metrics", {})
        z = auc_significance(metrics)
        names.append(name)
        all_probs.append(np.asarray(probs, dtype=float))
        zs.append(z)
        info["per_model"][name] = {
            "auc": metrics.get("auc_roc", 0.5),
            "z": z,
            "significant": z > z_threshold,
        }

    if not all_probs:
        return (uniform, info) if return_info else uniform

    all_probs = np.array(all_probs)
    zs = np.array(zs)

    if weights:
        w = np.array([weights.get(n, 1.0) for n in names], dtype=float)
        info["scheme"] = "manual"
    elif (zs > z_threshold).any():
        # 只採信顯著優於隨機的模型
        aucs = np.array([info["per_model"][n]["auc"] for n in names])
        w = np.where(zs > z_threshold, np.maximum(aucs - 0.5, 0.0), 0.0)
        info["any_significant"] = True
        info["scheme"] = "significance_weighted"
    else:
        # 沒有證據顯示任何模型優於隨機 → 等權
        w = np.ones(len(names))
        info["scheme"] = "equal_no_evidence"

    if w.sum() <= 0:
        w = np.ones(len(names))
        info["scheme"] = "equal_no_evidence"
    w = w / w.sum()

    ensemble = np.average(all_probs, axis=0, weights=w)
    info["weights"] = dict(zip(names, w.tolist()))
    return (ensemble, info) if return_info else ensemble


def select_numbers(probabilities: np.ndarray, n_main: int = 6, n_special: int = 1) -> dict:
    """根據機率選出推薦號碼

    Returns:
        {"main": [6 numbers], "special": [1 number], "main_probs": [...], "special_prob": float}
    """
    ranked = np.argsort(probabilities)[::-1]

    main_numbers = sorted((ranked[:n_main] + 1).tolist())
    main_probs = [probabilities[n - 1] for n in main_numbers]

    # 特別號：從剩餘中選機率最高的
    remaining = ranked[n_main:]
    special = int(remaining[0] + 1)
    special_prob = float(probabilities[special - 1])

    return {
        "main": main_numbers,
        "special": special,
        "main_probs": main_probs,
        "special_prob": special_prob,
    }
