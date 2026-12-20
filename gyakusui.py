"""
ローレンツ方程式をスパースモデリング（SINDy）で逆推定する

データ生成は sekimoto-lab「Data-driven-numerical-analysis」Lorentz.html の
Section 1 と同じ設定:
    dx/dt = σ(y − x),  dy/dt = x(ρ − z) − y,  dz/dt = xy − βz
    σ = 10, ρ = 33.5, β = 8/3, 初期値 (1, 1, 1), dt = 0.01, t = 0〜50, RK4

手順
  1. RK4で時系列 (x, y, z) を作る（＝「観測データ」）
  2. 時系列から微分 dX/dt を数値的に求める
  3. 候補関数ライブラリ Θ(X) = [1, x, y, z, x², xy, ..., z³] を作る
  4. dX/dt ≈ Θ(X) Ξ をスパース回帰で解く
       - STLSQ（逐次閾値付き最小二乗：SINDyの標準手法）
       - Lasso（前回のサンプルと同じL1正則化）
  5. 推定した式をもう一度積分して、元の軌道と比べる
  6. 観測ノイズを加えた場合も試す

必要なもの: numpy, scipy, scikit-learn, matplotlib
"""
import itertools
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SIGMA, RHO, BETA = 10.0, 33.5, 8.0 / 3.0
DT, T_END = 0.01, 50.0
X0 = np.array([1.0, 1.0, 1.0])
VARS = ["x", "y", "z"]


# ---------------------------------------------------------------
# 1. データ生成（ページと同じRK4）
# ---------------------------------------------------------------
def lorenz(s):
    x, y, z = s
    return np.array([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def rk4(f, x0, dt, n_steps):
    traj = np.empty((n_steps + 1, len(x0)))
    traj[0] = x = x0
    for i in range(n_steps):
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        traj[i + 1] = x
    return traj


n_steps = int(round(T_END / DT))
t = np.arange(n_steps + 1) * DT
X = rk4(lorenz, X0, DT, n_steps)


# ---------------------------------------------------------------
# 2. 候補関数ライブラリ（3次までの多項式）
# ---------------------------------------------------------------
def poly_library(X, degree=3):
    cols, names = [np.ones(len(X))], ["1"]
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(X.shape[1]), d):
            cols.append(np.prod(X[:, combo], axis=1))
            names.append("".join(VARS[i] for i in combo))   # 例: "xz", "yyz"
    return np.column_stack(cols), names


def pretty(name):
    """'xxz' → 'x²z' のように表示用に整える"""
    if name == "1":
        return "1"
    sup = {2: "²", 3: "³"}
    out = ""
    for v in VARS:
        c = name.count(v)
        if c:
            out += v + sup.get(c, "")
    return out


# ---------------------------------------------------------------
# 3. スパース回帰
# ---------------------------------------------------------------
def stlsq(Theta, dX, threshold=0.1, n_iter=10):
    """Sequentially Thresholded Least Squares (Brunton et al., PNAS 2016)
    最小二乗 → 小さい係数を0にする → 残った項だけで最小二乗、を繰り返す"""
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    for _ in range(n_iter):
        small = np.abs(Xi) < threshold
        Xi[small] = 0.0
        for k in range(dX.shape[1]):
            big = ~small[:, k]
            if big.any():
                Xi[big, k] = np.linalg.lstsq(Theta[:, big], dX[:, k], rcond=None)[0]
    return Xi


def lasso_fit(Theta, dX, alpha, refit=True):
    """列ごとにスケールが大きく違う（1 と z³ など）ので、正規化してからLasso。
    L1は係数を全体的に小さく偏らせるので、refit=True なら
    Lassoで選ばれた項だけで最小二乗をやり直す（relaxed Lasso）"""
    scale = np.linalg.norm(Theta, axis=0)
    Th = Theta / scale
    Xi = np.zeros((Theta.shape[1], dX.shape[1]))
    for k in range(dX.shape[1]):
        m = Lasso(alpha=alpha, fit_intercept=False, max_iter=100000, tol=1e-8)
        Xi[:, k] = m.fit(Th, dX[:, k]).coef_ / scale
        if refit:
            sup = np.abs(Xi[:, k]) > 1e-3
            Xi[:, k] = 0.0
            Xi[sup, k] = np.linalg.lstsq(Theta[:, sup], dX[:, k], rcond=None)[0]
    return Xi


def deriv4(X, dt):
    """4次精度の中心差分（両端2点ずつは使わない）"""
    d = np.full_like(X, np.nan)
    d[2:-2] = (-X[4:] + 8 * X[3:-1] - 8 * X[1:-3] + X[:-4]) / (12 * dt)
    return d


def show_equations(Xi, names, title, tol=1e-6):
    print(f"\n--- {title} ---")
    for k, v in enumerate(VARS):
        terms = [f"{c:+.4f} {pretty(n)}" if n != "1" else f"{c:+.4f}"
                 for c, n in zip(Xi[:, k], names) if abs(c) > tol]
        print(f"d{v}/dt = " + (" ".join(terms) if terms else "0"))
    print(f"非ゼロ項の数: {int(np.sum(np.abs(Xi) > tol))}")


def true_coefficients(names):
    Xi = np.zeros((len(names), 3))
    idx = {n: i for i, n in enumerate(names)}
    Xi[idx["x"], 0], Xi[idx["y"], 0] = -SIGMA, SIGMA
    Xi[idx["x"], 1], Xi[idx["y"], 1], Xi[idx["xz"], 1] = RHO, -1.0, -1.0
    Xi[idx["xy"], 2], Xi[idx["z"], 2] = 1.0, -BETA
    return Xi


def identified_model(Xi, degree=3):
    def f(s):
        th, _ = poly_library(s[None, :], degree)
        return (th @ Xi)[0]
    return f


# ---------------------------------------------------------------
# 4. ノイズなしデータで推定
# ---------------------------------------------------------------
burn = 100                                   # 初期の過渡部分を少し捨てる
dX = deriv4(X, DT)                           # 4次精度の中心差分
Xs, dXs = X[burn:-2], dX[burn:-2]
Theta, names = poly_library(Xs, degree=3)
Xi_true = true_coefficients(names)

print("=" * 60)
print("真の式:")
print(f"dx/dt = -{SIGMA} x + {SIGMA} y")
print(f"dy/dt = {RHO} x - 1 y - 1 xz")
print(f"dz/dt = -{BETA:.4f} z + 1 xy")
print(f"候補関数: {len(names)} 個 → {[pretty(n) for n in names]}")
print("=" * 60)
print("[ノイズなし]")

Xi_ols = np.linalg.lstsq(Theta, dXs, rcond=None)[0]
show_equations(Xi_ols, names, "普通の最小二乗（比較用）")

Xi_stlsq = stlsq(Theta, dXs, threshold=0.1)
show_equations(Xi_stlsq, names, "STLSQ (threshold=0.1)")

Xi_lasso = lasso_fit(Theta, dXs, alpha=1e-5)
show_equations(Xi_lasso, names, "Lasso (alpha=1e-5) + 選ばれた項で再フィット")


# ---------------------------------------------------------------
# 5. ノイズありデータで推定
# ---------------------------------------------------------------
rng = np.random.default_rng(0)
noise_level = 0.5                            # 各成分に標準偏差0.5のノイズ
X_noisy = X + noise_level * rng.standard_normal(X.shape)

# そのまま差分を取るとノイズが大きく増幅されるので、
# Savitzky–Golayフィルタで平滑化しながら微分する
win, order = 21, 3
X_smooth = savgol_filter(X_noisy, win, order, axis=0)
dX_noisy = savgol_filter(X_noisy, win, order, deriv=1, delta=DT, axis=0)

Theta_n, _ = poly_library(X_smooth[burn:-burn], degree=3)
Xi_noisy = stlsq(Theta_n, dX_noisy[burn:-burn], threshold=0.5)

print("\n" + "=" * 60)
print(f"[観測ノイズあり σ_noise = {noise_level}]")
show_equations(Xi_noisy, names, "Savitzky–Golay微分 + STLSQ (threshold=0.5)")


# ---------------------------------------------------------------
# 6. 推定した式で再シミュレーションして比較
# ---------------------------------------------------------------
X_id = rk4(identified_model(Xi_stlsq), X0, DT, n_steps)
X_id_n = rk4(identified_model(Xi_noisy), X0, DT, n_steps)

def rel_err(Xi):
    return np.linalg.norm(Xi - Xi_true) / np.linalg.norm(Xi_true)

print("\n" + "=" * 60)
print("係数の相対誤差 ||Ξ - Ξ_true|| / ||Ξ_true||")
print(f"  最小二乗     : {rel_err(Xi_ols):.2e}")
print(f"  STLSQ        : {rel_err(Xi_stlsq):.2e}")
print(f"  Lasso        : {rel_err(Xi_lasso):.2e}")
print(f"  STLSQ(ノイズ): {rel_err(Xi_noisy):.2e}")

# カオス系なので、係数がわずかに違うだけでも軌道はいずれ離れていく
# どの時刻まで元の軌道と一致しているかを見る
def diverge_time(A, B, tol=5.0):
    d = np.linalg.norm(A - B, axis=1)
    over = np.flatnonzero(d > tol)
    return t[over[0]] if len(over) else t[-1]

print(f"\n元の軌道とのずれ（距離）が5を超える時刻: "
      f"ノイズなし t={diverge_time(X, X_id):.2f}, ノイズあり t={diverge_time(X, X_id_n):.2f}")


# ---------------------------------------------------------------
# 図
# ---------------------------------------------------------------
fig = plt.figure(figsize=(14, 10))

ax = fig.add_subplot(2, 3, 1, projection="3d")
ax.plot(*X.T, lw=0.4, color="k")
ax.set_title("True (RK4 data)")

ax = fig.add_subplot(2, 3, 2, projection="3d")
ax.plot(*X_id.T, lw=0.4, color="tab:red")
ax.set_title("Identified (noise-free, STLSQ)")

ax = fig.add_subplot(2, 3, 3, projection="3d")
ax.plot(*X_noisy.T, lw=0.2, color="tab:gray", alpha=0.5)
ax.plot(*X_id_n.T, lw=0.4, color="tab:blue")
ax.set_title(f"Noisy data (gray) / identified (blue)")

ax = fig.add_subplot(2, 3, (4, 5))
ax.plot(t, X[:, 0], "k", lw=1, label="True")
ax.plot(t, X_id[:, 0], "--", color="tab:red", lw=1, label="Identified (noise-free)")
ax.plot(t, X_id_n[:, 0], ":", color="tab:blue", lw=1, label="Identified (noisy)")
ax.set_xlim(0, 20)
ax.set_xlabel("t")
ax.set_ylabel("x(t)")
ax.set_title("x(t): identified models track the truth, then diverge (chaos)")
ax.legend(loc="lower left", fontsize=8)

ax = fig.add_subplot(2, 3, 6)
im = ax.imshow(np.abs(Xi_stlsq) > 1e-6, aspect="auto", cmap="Greys")
ax.set_yticks(range(len(names)))
ax.set_yticklabels([pretty(n) for n in names], fontsize=7)
ax.set_xticks(range(3))
ax.set_xticklabels(["dx/dt", "dy/dt", "dz/dt"])
ax.set_title("Selected terms (black = nonzero)")

plt.tight_layout()
plt.savefig("lorenz_sindy.png", dpi=110)
print("\n図を lorenz_sindy.png に保存しました")
