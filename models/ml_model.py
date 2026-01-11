import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from typing import Tuple


class RandomForestLagModel:
    def __init__(self, n_lags: int = 10):
        self.n_lags = n_lags
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_fitted = False

    def _create_lag_features(self, series: pd.Series) -> pd.DataFrame:
        """Создаёт датафрейм с лагами."""
        df = pd.DataFrame({"target": series})
        for lag in range(1, self.n_lags + 1):
            df[f"lag_{lag}"] = df["target"].shift(lag)
        df.dropna(inplace=True)
        return df

    def fit(self, series: pd.Series) -> None:
        df = self._create_lag_features(series)
        X = df[[f"lag_{i}" for i in range(1, self.n_lags + 1)]]
        y = df["target"]

        # Разделим на train/test (80/20)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        self.X_test = X_test
        self.y_test = y_test

        self.model.fit(X_train, y_train)
        self.is_fitted = True

    def evaluate(self) -> dict:
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        y_pred = self.model.predict(self.X_test)
        y_true = self.y_test

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100  # в процентах

        return {
            "model_name": "RandomForestLag",
            "rmse": rmse,
            "mape": mape,
            "y_pred": y_pred,
            "y_true": y_true,
        }

    def forecast(self, last_values: np.ndarray, steps: int = 30) -> np.ndarray:
        """
        Рекурсивный прогноз на `steps` шагов вперёд.
        last_values: последние n_lags значений (в порядке от старых к новым).
        """
        if len(last_values) != self.n_lags:
            raise ValueError(
                f"Ожидалось {self.n_lags} последних значений, получено {len(last_values)}"
            )

        predictions = []
        current_input = last_values.copy()

        for _ in range(steps):
            pred = self.model.predict(current_input.reshape(1, -1))[0]
            predictions.append(pred)
            # Сдвигаем окно: убираем самое старое, добавляем прогноз
            current_input = np.roll(current_input, -1)
            current_input[-1] = pred

        return np.array(predictions)
