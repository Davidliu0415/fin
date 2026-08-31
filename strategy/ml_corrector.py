# strategy/ml_corrector.py — 基于历史复盘数据的 ML 修正因子（v1.0）
#
# 原理:
#   用历史已复盘记录（因子快照 + 次日实际盈亏）训练 GradientBoosting 分类器，
#   预测当日候选股"次日盈利"的概率，作为额外修正分叠加到综合评分上。
#
# 依赖: scikit-learn  (pip install scikit-learn)
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

# ── 特征列（与 daily_recommendations 表字段名对应）──────────
FEATURE_COLS = [
    'score_momentum',
    'score_volume',
    'score_technical',
    'score_moneyflow',
    'score_mv',
    'score_pe',
    'score_news',
    'pct_chg',
    'rsi_14',
    'macd_hist',
    'news_sentiment',
    'net_mf_today',
    'turnover_rate',
    'volume_ratio',
]

# 至少需要这么多已复盘样本才启动 ML
MIN_TRAIN_SAMPLES = 10


# ============================================================
# MLCorrector 类
# ============================================================

class MLCorrector:
    """
    基于历史复盘数据训练的 GradientBoosting 修正器。

    使用方式:
        corrector = MLCorrector()
        if corrector.train(history_df):          # history_df 来自 db_manager
            df['score_ml'] = corrector.predict(df)
    """

    def __init__(self):
        self.model:        GradientBoostingClassifier | None = None
        self.scaler:       StandardScaler | None = None
        self.feature_cols: list[str] = []
        self.trained:      bool = False
        self.train_samples: int = 0
        self.cv_accuracy:  float | None = None

    # ── 训练 ─────────────────────────────────────────────────

    def train(self, history_df: pd.DataFrame) -> bool:
        """
        从历史复盘记录训练模型。

        history_df : get_all_reviewed_records() 返回的 DataFrame，
                     必须含 pnl_pct 列（目标变量）和 FEATURE_COLS 中的部分列
        返回        : 是否成功训练
        """
        if not SKLEARN_OK:
            print("  [ML] scikit-learn 未安装，跳过 ML 修正因子")
            print("       请执行: pip install scikit-learn")
            return False

        if history_df is None or len(history_df) < MIN_TRAIN_SAMPLES:
            n = len(history_df) if history_df is not None else 0
            print(f"  [ML] 历史复盘样本不足（{n} / {MIN_TRAIN_SAMPLES}），跳过 ML 修正")
            print(f"       已积累 {n} 条，运行 {MIN_TRAIN_SAMPLES - n} 次后将自动启用")
            return False

        # 取可用特征列
        avail = [c for c in FEATURE_COLS if c in history_df.columns]
        if not avail:
            print("  [ML] 特征列不足，跳过 ML 修正")
            return False

        X = history_df[avail].fillna(0).values.astype(float)
        y = (history_df['pnl_pct'] > 0).astype(int).values   # 二分类: 盈利=1

        if len(np.unique(y)) < 2:
            print("  [ML] 历史样本全盈或全亏，暂无法训练分类器，跳过")
            return False

        try:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)

            self.model = GradientBoostingClassifier(
                n_estimators=120,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                min_samples_leaf=2,
                random_state=42,
            )
            self.model.fit(X_scaled, y)

            # 交叉验证评估准确率
            n_splits = min(5, max(2, len(X) // 5))
            if len(X) >= n_splits * 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                cv_scores = cross_val_score(
                    GradientBoostingClassifier(
                        n_estimators=80, max_depth=3,
                        learning_rate=0.05, random_state=42
                    ),
                    X_scaled, y, cv=cv, scoring='accuracy'
                )
                self.cv_accuracy = float(cv_scores.mean())
            else:
                self.cv_accuracy = None

            self.feature_cols  = avail
            self.trained       = True
            self.train_samples = len(X)

            acc_str = (f"  CV准确率: {self.cv_accuracy:.2%}"
                       if self.cv_accuracy is not None else "")
            win_rate = float(y.mean() * 100)
            print(
                f"  [ML] 模型训练完成  样本: {self.train_samples} 条  "
                f"历史胜率: {win_rate:.1f}%{acc_str}"
            )
            self._print_feature_importance()
            return True

        except Exception as e:
            print(f"  [ML] 训练失败: {e}")
            return False

    # ── 预测 ─────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """
        对当日候选股预测次日盈利概率。

        df     : 含 score_* 和其他指标列的候选股 DataFrame
        返回    : pd.Series，值为 [0, 1]，越高表示模型认为越可能盈利；
                  未训练时返回 0.5（中性，不影响排序）
        """
        if not self.trained or self.model is None:
            return pd.Series(0.5, index=df.index, dtype=float)

        avail = [c for c in self.feature_cols if c in df.columns]
        if not avail:
            return pd.Series(0.5, index=df.index, dtype=float)

        try:
            X = df[avail].fillna(0).values.astype(float)
            X_scaled = self.scaler.transform(X)
            proba = self.model.predict_proba(X_scaled)[:, 1]   # 盈利概率
            return pd.Series(proba, index=df.index, dtype=float)
        except Exception as e:
            print(f"  [ML] 预测失败: {e}，使用中性分")
            return pd.Series(0.5, index=df.index, dtype=float)

    # ── 辅助 ─────────────────────────────────────────────────

    def _print_feature_importance(self) -> None:
        if self.model is None:
            return
        importance = sorted(
            zip(self.feature_cols, self.model.feature_importances_),
            key=lambda x: x[1], reverse=True
        )
        top5 = importance[:5]
        parts = [f"{name}({imp:.3f})" for name, imp in top5]
        print(f"  [ML] 特征重要性 TOP5: {' | '.join(parts)}")

    def summary(self) -> str:
        if not self.trained:
            return "ML修正: 未启用（样本不足或未安装sklearn）"
        acc = (f"  CV准确率 {self.cv_accuracy:.1%}"
               if self.cv_accuracy is not None else "")
        return (f"ML修正: 已启用  训练样本 {self.train_samples} 条{acc}")
