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

def train_traditional_models(
    df: pd.DataFrame,
    model_params: dict | None = None,
    n_splits: int = 3,
    progress_callback=None,
) -> dict:
    """訓練所有傳統 ML 模型

    Returns:
        dict with model_name -> {model, metrics, feature_importances, probabilities}
    """
    X, y = build_ml_dataset(df)
    if len(X) == 0:
        return {}

    models = get_traditional_models(model_params)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    results = {}
    total_models = len(models)

    for idx, (name, model) in enumerate(models.items()):
        if progress_callback:
            progress_callback(idx, total_models, f"訓練 {name}...")

        try:
            # Time-series cross-validation
            tscv = TimeSeriesSplit(n_splits=n_splits)
            cv_aucs = []
            cv_f1s = []

            for train_idx, val_idx in tscv.split(X_scaled):
                X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]

                model.fit(X_train, y_train)

                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_val)[:, 1]
                else:
                    y_prob = model.decision_function(X_val)

                try:
                    cv_aucs.append(roc_auc_score(y_val, y_prob))
                except ValueError:
                    cv_aucs.append(0.5)
                y_pred = (y_prob > 0.5).astype(int)
                cv_f1s.append(f1_score(y_val, y_pred, zero_division=0))

            # 用全部資料重新訓練
            model.fit(X_scaled, y)

            # 預測最新一期的機率
            # 取最後 49 筆 (最新一期的 49 個號碼)
            last_X = X_scaled[-NUM_COUNT:]
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(last_X)[:, 1]
            else:
                probs = model.decision_function(last_X)
                probs = 1 / (1 + np.exp(-probs))  # sigmoid

            # 特徵重要性
            feat_imp = None
            if hasattr(model, "feature_importances_"):
                feat_imp = model.feature_importances_
            elif hasattr(model, "coef_"):
                feat_imp = np.abs(model.coef_).flatten()

            results[name] = {
                "model": model,
                "scaler": scaler,
                "metrics": {
                    "auc_roc": np.mean(cv_aucs),
                    "f1": np.mean(cv_f1s),
                    "cv_auc_std": np.std(cv_aucs),
                },
                "feature_importances": feat_imp,
                "probabilities": probs,
            }
        except Exception as e:
            results[name] = {
                "model": None,
                "error": str(e),
                "metrics": {"auc_roc": 0, "f1": 0},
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
        X, y = build_ml_dataset(df)
        if len(X) > 0:
            split = int(len(X) * 0.8)
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

            mlp = MLPModel(input_dim=X.shape[1])
            mlp.fit(X_train, y_train, epochs=epochs)

            val_probs = mlp.predict_proba(X_val)
            try:
                auc = roc_auc_score(y_val, val_probs)
            except ValueError:
                auc = 0.5

            # 預測
            last_X = X[-NUM_COUNT:]
            probs = mlp.predict_proba(last_X)

            results["MLP"] = {
                "model": mlp,
                "metrics": {"auc_roc": auc},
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
        X_seq, y_seq = build_sequence_dataset(df, seq_len=20)
        if len(X_seq) > 0:
            split = int(len(X_seq) * 0.8)
            X_train, X_val = X_seq[:split], X_seq[split:]
            y_train, y_val = y_seq[:split], y_seq[split:]

            lstm = LSTMModel()
            lstm.fit(X_train, y_train, epochs=epochs)

            val_probs = lstm.predict_proba(X_val)
            try:
                auc = roc_auc_score(y_val.flatten(), val_probs.flatten())
            except ValueError:
                auc = 0.5

            probs = lstm.predict_proba(X_seq[-1:]).flatten()

            results["LSTM"] = {
                "model": lstm,
                "metrics": {"auc_roc": auc},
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
        X_seq, y_seq = build_sequence_dataset(df, seq_len=20)
        if len(X_seq) > 0:
            split = int(len(X_seq) * 0.8)
            X_train, X_val = X_seq[:split], X_seq[split:]
            y_train, y_val = y_seq[:split], y_seq[split:]

            transformer = TransformerModel()
            transformer.fit(X_train, y_train, epochs=epochs)

            val_probs = transformer.predict_proba(X_val)
            try:
                auc = roc_auc_score(y_val.flatten(), val_probs.flatten())
            except ValueError:
                auc = 0.5

            probs = transformer.predict_proba(X_seq[-1:]).flatten()

            results["Transformer"] = {
                "model": transformer,
                "metrics": {"auc_roc": auc},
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


def ensemble_predictions(model_results: dict, weights: dict | None = None) -> np.ndarray:
    """Stacking Ensemble：加權平均所有模型預測"""
    if not model_results:
        return np.ones(NUM_COUNT) / NUM_COUNT

    all_probs = []
    all_weights = []

    for name, result in model_results.items():
        probs = result.get("probabilities")
        if probs is not None and len(probs) == NUM_COUNT:
            w = 1.0
            if weights and name in weights:
                w = weights[name]
            else:
                # 用 AUC 作為權重
                auc = result.get("metrics", {}).get("auc_roc", 0.5)
                w = max(auc - 0.45, 0.05)  # 至少 0.05 權重

            all_probs.append(probs)
            all_weights.append(w)

    if not all_probs:
        return np.ones(NUM_COUNT) / NUM_COUNT

    all_probs = np.array(all_probs)
    all_weights = np.array(all_weights)
    all_weights = all_weights / all_weights.sum()

    ensemble = np.average(all_probs, axis=0, weights=all_weights)
    return ensemble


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
