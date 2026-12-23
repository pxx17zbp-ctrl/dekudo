"""
ローレンツモデルをスパースモデリング（SINDy）で逆推定する
 
  SINDy = Sparse Identification of Nonlinear Dynamics (Brunton et al., PNAS 2016)
 
  手順
    1. ローレンツ方程式から時系列 x(t), y(t), z(t) を作る（＝観測データ）
    2. 時系列から微分 dX/dt を数値的に求める
    3. 候補関数ライブラリ Θ(X) = [1, x, y, z, x^2, xy, ..., z^3] を作る
    4. dX/dt ≈ Θ(X) Ξ をスパース回帰で解き、係数行列 Ξ のほとんどを 0 にする
       → 残った項が「方程式」になる
 
  パラメータは sekimoto-lab のページと同じ σ=10, ρ=33.5, β=8/3
 
必要なもの: numpy, scipy, scikit-learn, matplotlib
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
from sklearn.linear_model import Lasso
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
 
SIGMA, RHO, BETA = 10.0, 33.5, 8.0 / 3.0
VARS = ["x", "y", "z"]
 
 
def lorenz(t, X, s=SIGMA, r=RHO, b=BETA):
    x, y, z = X
    return [s * (y - x), x * (r - z) - y, x * y - b * z]
 
 
# ---------------------------------------------------------------
# 1. 観測データを作る
# ---------------------------------------------------------------
dt = 0.002
t = np.arange(0, 20, dt)
sol = solve_ivp(lorenz, (t[0], t[-1]), [1.0, 1.0, 1.0], t_eval=t,
                method="LSODA", rtol=1e-10, atol=1e-10)
X_clean = sol.y.T                                   # 形 (時刻数, 3)
 
 
# ---------------------------------------------------------------
# 2. 候補関数ライブラリ（3次までの多項式 → 20項）
# ---------------------------------------------------------------
def build_library(X, degree=3):
    n = X.shape[0]
    cols, names = [np.ones(n)], ["1"]
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(3), d):
            cols.append(np.prod(X[:, combo], axis=1))
            names.append("".join(VARS[i] for i in combo))   # 例: "xy", "zz"
    return np.column_stack(cols), names
 
 
def pretty(name):
    if name == "1":
        return "1"
    return "".join(f"{v}^{name.count(v)}" if name.count(v) > 1 else v
                   for v in VARS if v in name)
 
 
# ---------------------------------------------------------------
# 3. スパース回帰
#    STLSQ（逐次閾値付き最小二乗）: 最小二乗 → 小さい係数を0に → 残りで再推定 を反復
# ---------------------------------------------------------------
def stlsq(Theta, dX, threshold=0.1, n_iter=10):
    # 列ごとの大きさを揃えてから解く（z^3 などは値が大きいため）
    norms = np.linalg.norm(Theta, axis=0)
    Th = Theta / norms
    Xi = np.linalg.lstsq(Th, dX, rcond=None)[0]
    for _ in range(n_iter):
        Xi_real = Xi / norms[:, None]
        small = np.abs(Xi_real) < threshold
        Xi[small] = 0.0
        for k in range(dX.shape[1]):
            big = ~small[:, k]
            if big.any():
                Xi[big, k] = np.linalg.lstsq(Th[:, big], dX[:, k], rcond=None)[0]
    return Xi / norms[:, None]
 
 
def lasso_fit(Theta, dX, alpha):
    norms = np.linalg.norm(Theta, axis=0)
    Th = Theta / norms * np.sqrt(Theta.shape[0])
    Xi = np.column_stack([
        Lasso(alpha=alpha, fit_intercept=False, max_iter=100000, tol=1e-8)
        .fit(Th, dX[:, k]).coef_ for k in range(dX.shape[1])])
    return Xi / norms[:, None] * np.sqrt(Theta.shape[0])
 
 
def print_equations(Xi, names, title):
    print(f"\n--- {title} ---")
    for k, v in enumerate(VARS):
        terms = [f"{c:+.3f} {pretty(n)}" for c, n in zip(Xi[:, k], names) if c != 0]
        print(f"d{v}/dt = " + " ".join(terms))
 
 
# 真の係数行列（答え合わせ用）
Theta_clean, names = build_library(X_clean)
Xi_true = np.zeros((len(names), 3))
idx = {n: i for i, n in enumerate(names)}
Xi_true[idx["x"], 0], Xi_true[idx["y"], 0] = -SIGMA, SIGMA
Xi_true[idx["x"], 1], Xi_true[idx["y"], 1], Xi_true[idx["xz"], 1] = RHO, -1, -1
Xi_true[idx["xy"], 2], Xi_true[idx["z"], 2] = 1, -BETA
print(f"候補関数 {len(names)} 個: {[pretty(n) for n in names]}")
print_equations(Xi_true, names, "真の方程式")
 
 
# ---------------------------------------------------------------
# ケースA：ノイズなし（微分は中心差分）
# ---------------------------------------------------------------
dX_clean = np.gradient(X_clean, dt, axis=0)
Xi_A = stlsq(Theta_clean, dX_clean, threshold=0.1)
print_equations(Xi_A, names, "A. ノイズなし + STLSQ")
 
# 比較：普通の最小二乗（スパース化なし）
Xi_ls = np.linalg.lstsq(Theta_clean, dX_clean, rcond=None)[0]
print(f"\n（参考）普通の最小二乗: 非ゼロ係数 {np.sum(np.abs(Xi_ls) > 1e-6)} / {Xi_ls.size} 個"
      " → どの項が本物か分からない")
 
# 比較：Lasso
Xi_L = lasso_fit(Theta_clean, dX_clean, alpha=0.005)
Xi_L[np.abs(Xi_L) < 1e-3] = 0
print_equations(Xi_L, names, "A'. ノイズなし + 素のLasso (alpha=0.005)")
print("   ※ 候補関数どうしが強く相関（x と xz^2 など）しているため、素の Lasso は\n"
      "     余計な項を拾い、係数も縮む。SINDy で STLSQ が標準なのはこのため")
 
 
# ---------------------------------------------------------------
# ケースB：観測ノイズあり（標準偏差 0.1）→ 平滑化してから微分
# ---------------------------------------------------------------
noise = 1.0
X_noisy = X_clean + noise * np.random.default_rng(0).standard_normal(X_clean.shape)
X_smooth = savgol_filter(X_noisy, window_length=51, polyorder=3, axis=0)
dX_noisy = savgol_filter(X_noisy, window_length=51, polyorder=3, deriv=1,
                         delta=dt, axis=0)
Theta_noisy, _ = build_library(X_smooth)
Xi_B = stlsq(Theta_noisy, dX_noisy, threshold=0.5)
print_equations(Xi_B, names, f"B. ノイズあり(σ_noise={noise}) + 平滑化 + STLSQ")
 
# 平滑化しないとどうなるか
dX_raw = np.gradient(X_noisy, dt, axis=0)
Theta_raw, _ = build_library(X_noisy)
Xi_raw = stlsq(Theta_raw, dX_raw, threshold=0.5)
print_equations(Xi_raw, names, "（参考）同じノイズで平滑化せずに差分を取ると")
print("   ※ 差分はノイズを 1/dt 倍に増幅するので、微分の推定が SINDy の一番の難所")
 
 
# ---------------------------------------------------------------
# 推定した方程式でシミュレーションし直す
# ---------------------------------------------------------------
def make_model(Xi):
    def rhs(t, X):
        Th, _ = build_library(np.asarray(X)[None, :])
        return (Th @ Xi).ravel()
    return rhs
 
t_sim = np.arange(0, 20, 0.01)
X0_test = [-8.0, 7.0, 27.0]                       # 学習に使っていない初期値
ref = solve_ivp(lorenz, (0, 20), X0_test, t_eval=t_sim, rtol=1e-10, atol=1e-10).y.T
simA = solve_ivp(make_model(Xi_A), (0, 20), X0_test, t_eval=t_sim, rtol=1e-10, atol=1e-10).y.T
simB = solve_ivp(make_model(Xi_B), (0, 20), X0_test, t_eval=t_sim, rtol=1e-10, atol=1e-10).y.T
 
 
# ---------------------------------------------------------------
# 図
# ---------------------------------------------------------------
fig = plt.figure(figsize=(14, 10))
 
ax = fig.add_subplot(2, 3, 1, projection="3d")
ax.plot(*X_noisy[::5].T, lw=0.3, color="tab:gray")
ax.set_title("Observed data (with noise)")
 
ax = fig.add_subplot(2, 3, 2, projection="3d")
ax.plot(*ref.T, lw=0.5, color="k")
ax.set_title("True model (new initial value)")
 
ax = fig.add_subplot(2, 3, 3, projection="3d")
ax.plot(*simB.T, lw=0.5, color="tab:red")
ax.set_title("Identified model B (from noisy data)")
 
# 係数行列のヒートマップ
labels = [pretty(n) for n in names]
for j, (Xi, title) in enumerate([(Xi_true, "True coefficients"),
                                 (Xi_B, "SINDy (noisy data)")]):
    ax = fig.add_subplot(2, 3, 4 + j)
    vmax = np.abs(Xi_true).max()
    im = ax.imshow(Xi, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xticks(range(3), ["dx/dt", "dy/dt", "dz/dt"])
    for (i, k), c in np.ndenumerate(Xi):
        if c != 0:
            ax.text(k, i, f"{c:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(c) > 0.6 * vmax else "black")
    ax.set_title(title)
 
ax = fig.add_subplot(2, 3, 6)
ax.plot(t_sim, ref[:, 0], "k", lw=1, label="True")
ax.plot(t_sim, simA[:, 0], "--", color="tab:blue", lw=1, label="SINDy A (clean)")
ax.plot(t_sim, simB[:, 0], ":", color="tab:red", lw=1.2, label="SINDy B (noisy)")
ax.set_xlabel("t")
ax.set_ylabel("x")
ax.set_title("x(t): prediction from a new initial value")
ax.legend(fontsize=8)
 
plt.tight_layout()
plt.savefig("lorenz_sindy.png", dpi=110)
print("\n図を lorenz_sindy.png に保存しました")
 
plt.tight_layout()
plt.savefig("lorenz_sindy.png", dpi=110)
print("\n図を lorenz_sindy.png に保存しました")
