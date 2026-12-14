
"""
スパースモデリングのサンプルコード
  1. Lasso回帰（L1正則化）で「効いている特徴量」だけを選ぶ
  2. ISTA（反復縮小閾値法）でLassoを自前で解く
  3. 圧縮センシング：観測数 < 未知数 でもスパース信号を復元

必要なもの: numpy, scikit-learn, matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, LinearRegression, Ridge, LassoCV

rng = np.random.default_rng(0)

# ---------------------------------------------------------------
# 1. Lassoによる変数選択
# ---------------------------------------------------------------
n_samples, n_features, n_nonzero = 100, 50, 5
X = rng.standard_normal((n_samples, n_features))
w_true = np.zeros(n_features)
idx = rng.choice(n_features, n_nonzero, replace=False)
w_true[idx] = rng.uniform(1, 3, n_nonzero) * rng.choice([-1, 1], n_nonzero)
y = X @ w_true + 0.5 * rng.standard_normal(n_samples)

ols = LinearRegression().fit(X, y)
ridge = Ridge(alpha=1.0).fit(X, y)
lasso_cv = LassoCV(cv=5, random_state=0).fit(X, y)   # 交差検証でλを自動選択

print("=== 1. 変数選択 ===")
print(f"真の非ゼロ係数の位置 : {sorted(idx.tolist())}")
print(f"Lassoが選んだ位置    : {np.flatnonzero(lasso_cv.coef_).tolist()}")
print(f"選ばれたλ(alpha)     : {lasso_cv.alpha_:.4f}")
for name, m in [("OLS", ols), ("Ridge", ridge), ("Lasso", lasso_cv)]:
    nz = np.sum(np.abs(m.coef_) > 1e-6)
    err = np.linalg.norm(m.coef_ - w_true)
    print(f"{name:6s} 非ゼロ数={nz:2d}  係数誤差={err:.3f}")

# ---------------------------------------------------------------
# 2. ISTAでLassoを解く（中身の理解用）
#    min_w  (1/2n)||y - Xw||^2 + λ||w||_1
# ---------------------------------------------------------------
def soft_threshold(z, t):
    """L1ノルムの近接写像：小さい値を0に潰し、残りをtだけ縮める"""
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)

def ista(X, y, lam, n_iter=2000):
    n = X.shape[0]
    L = np.linalg.norm(X, 2) ** 2 / n          # 勾配のリプシッツ定数
    w = np.zeros(X.shape[1])
    for _ in range(n_iter):
        grad = X.T @ (X @ w - y) / n           # 二乗誤差の勾配
        w = soft_threshold(w - grad / L, lam / L)
    return w

lam = lasso_cv.alpha_
w_ista = ista(X, y, lam)
w_sk = Lasso(alpha=lam, fit_intercept=False).fit(X, y).coef_
print("\n=== 2. ISTA ===")
print(f"ISTAとscikit-learnの係数差: {np.max(np.abs(w_ista - w_sk)):.2e}")

# ---------------------------------------------------------------
# 3. 圧縮センシング：長さ200の信号を60回の観測から復元
# ---------------------------------------------------------------
N, M, K = 200, 60, 8                            # 信号長, 観測数, 非ゼロ数
x_true = np.zeros(N)
x_true[rng.choice(N, K, replace=False)] = rng.standard_normal(K) * 2
A = rng.standard_normal((M, N)) / np.sqrt(M)    # ランダム観測行列
b = A @ x_true + 0.01 * rng.standard_normal(M)

x_l2 = np.linalg.pinv(A) @ b                    # 最小ノルム解（L2）
x_l1 = Lasso(alpha=1e-3, fit_intercept=False, max_iter=50000).fit(A, b).coef_

print("\n=== 3. 圧縮センシング ===")
print(f"観測数 {M} / 未知数 {N}")
print(f"L2(擬似逆行列) 相対誤差: {np.linalg.norm(x_l2 - x_true) / np.linalg.norm(x_true):.3f}")
print(f"L1(Lasso)      相対誤差: {np.linalg.norm(x_l1 - x_true) / np.linalg.norm(x_true):.3f}")

# ---------------------------------------------------------------
# 図
# ---------------------------------------------------------------
plt.rcParams["font.family"] = "DejaVu Sans"
fig, axes = plt.subplots(3, 1, figsize=(9, 10))

# (a) 係数の比較
ax = axes[0]
ax.stem(w_true, linefmt="k-", markerfmt="ko", basefmt=" ", label="True")
ax.plot(ols.coef_, "x", color="tab:gray", label="OLS")
ax.plot(lasso_cv.coef_, "o", mfc="none", color="tab:red", label="Lasso")
ax.set_title("(a) Coefficients: OLS vs Lasso")
ax.legend()

# (b) 正則化パス：λを大きくすると係数が次々に0になる
ax = axes[1]
alphas = np.logspace(-3, 0.5, 60)
path = np.array([Lasso(alpha=a, max_iter=10000).fit(X, y).coef_ for a in alphas])
ax.plot(alphas, path, lw=1)
ax.set_xscale("log")
ax.axvline(lasso_cv.alpha_, ls="--", color="k", lw=1)
ax.set_title("(b) Lasso path (dashed: CV-selected lambda)")
ax.set_xlabel("lambda (alpha)")

# (c) 圧縮センシングの復元結果
ax = axes[2]
ax.stem(x_true, linefmt="k-", markerfmt="ko", basefmt=" ", label="True")
ax.plot(x_l2, color="tab:gray", lw=1, label="L2 (pinv)")
ax.plot(x_l1, "o", mfc="none", color="tab:red", ms=5, label="L1 (Lasso)")
ax.set_title(f"(c) Compressed sensing: {M} measurements, {N} unknowns")
ax.legend()

plt.tight_layout()
plt.savefig("sparse_modeling_demo.png", dpi=120)
print("\n図を sparse_modeling_demo.png に保存しました")
