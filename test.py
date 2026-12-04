
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.linear_model import SGDRegressor

from ml_from_scratch import (
    compute_cost, compute_gradient, LinearRegression, zscore_normalize,
    sigmoid, compute_cost_logistic, compute_gradient_logistic, LogisticRegression,
)

SHOW_PLOTS = True   # grafikleri görmek istemezsen False yap


def make_data(m=100, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, size=(m, 2))
    true_w = np.array([3.0, -2.0])
    true_b = 5.0
    y = X @ true_w + true_b + rng.normal(0, 1, size=m)
    return X, y


def make_class_data(m=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(m, 2))
    p = 1 / (1 + np.exp(-(X @ np.array([2.0, -1.0]) + 0.5)))
    y = (rng.uniform(size=m) < p).astype(float)
    return X, y


def section(title):
    print("\n" + "=" * 10 + f" {title} " + "=" * 10)


# ------------------------------------------------------------
section("Adım 1: compute_cost")
X = np.array([[1.0], [2.0], [3.0]])
y = np.array([2.0, 4.0, 6.0])
print("cost:", compute_cost(X, y, np.array([2.0]), 0.0))   # 0.0
print("cost:", compute_cost(X, y, np.array([0.0]), 0.0))   # 9.3333

X2, y2 = make_data()
print("cost (gerçek parametreler):",
      compute_cost(X2, y2, np.array([3.0, -2.0]), 5.0))    # ~0.5

# ------------------------------------------------------------
section("Adım 2: compute_gradient")
print("grad:", compute_gradient(X, y, np.array([2.0]), 0.0))  # ([0.], 0.0)
print("grad:", compute_gradient(X, y, np.array([0.0]), 0.0))  # ([-9.3333], -4.0)

# ------------------------------------------------------------
section("Adım 3: LinearRegression")
X, y = make_data()
model = LinearRegression(alpha=0.01, num_iters=10000).fit(X, y)
print("w:", model.w, "b:", model.b)                        # ~[2.99, -1.99]  ~4.83
print("son cost:", model.cost_history[-1])                  # ~0.61
print("w shape:", model.w.shape)                            # (2,)
print("predict:", model.predict(np.array([[1.0, 1.0]])))   # ~[5.8]

if SHOW_PLOTS:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(model.cost_history)
    ax1.set_yscale("log")
    ax1.set_title("Ham veri, alpha=0.01 (yakınsıyor)")
    ax1.set_xlabel("iterasyon")
    ax1.set_ylabel("cost")

    with np.errstate(over="ignore", invalid="ignore"):
        for alpha in [0.01, 0.03, 0.05]:
            m_ = LinearRegression(alpha=alpha, num_iters=100).fit(X, y)
            ax2.plot(m_.cost_history, label=f"alpha={alpha}")
            print(f"ham veri alpha={alpha:<5} cost @ iter 0/5/30/99: "
                  f"{np.round(np.array(m_.cost_history)[[0, 5, 30, 99]], 1)}")
    ax2.set_yscale("log")
    ax2.set_ylim(0.3, 1e6)
    ax2.set_title("Ham veri, ilk 100 iterasyon")
    ax2.set_xlabel("iterasyon")
    ax2.legend()
    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------
section("Adım 4: zscore_normalize")
X_norm, mu, sigma = zscore_normalize(X)
print("mu:", mu, "sigma:", sigma)                  # ~[5.42, 5.38]  ~[2.95, 3.08]
print("yeni ort:", X_norm.mean(axis=0))            # ~[0, 0]
print("yeni std:", X_norm.std(axis=0))             # [1, 1]

model_norm = LinearRegression(alpha=0.1, num_iters=100).fit(X_norm, y)
print("son cost:", model_norm.cost_history[-1])    # ~0.61 (100 iterasyonda)
print("w_norm:", model_norm.w, "b_norm:", model_norm.b)   # ~[8.82, -6.12]  ~10.36

x_new = np.array([[1.0, 1.0]])
print("predict (ham veri, YANLIŞ):", model_norm.predict(x_new))
print("predict (normalize, DOĞRU):", model_norm.predict((x_new - mu) / sigma))  # ~[5.8]

if SHOW_PLOTS:
    plt.figure(figsize=(8, 4))
    with np.errstate(over="ignore", invalid="ignore"):
        for alpha in [0.1, 0.5, 1.0, 1.5, 2.5]:
            m_ = LinearRegression(alpha=alpha, num_iters=30).fit(X_norm, y)
            print(f"normalize alpha={alpha:<4} ilk 6 cost: {np.round(m_.cost_history[:6], 2)}")
            plt.plot(m_.cost_history, label=f"alpha={alpha}", marker="o", markersize=3)
    plt.yscale("log")
    plt.ylim(0.3, 1e4)
    plt.xlabel("iterasyon")
    plt.ylabel("cost")
    plt.title("Normalize veri: farklı alpha değerleri")
    plt.legend()
    plt.show()

# ------------------------------------------------------------
section("Adım 5: sklearn ile karşılaştırma")
sk = SkLinearRegression().fit(X, y)
print("Benim w:   ", model.w, " b:", model.b)
print("sklearn w: ", sk.coef_, " b:", sk.intercept_)
print("w aynı mı?", np.allclose(model.w, sk.coef_, atol=0.01))
print("b aynı mı?", np.allclose(model.b, sk.intercept_, atol=0.01))
print("predict aynı mı?", np.allclose(model.predict(X), sk.predict(X), atol=0.01))

sgd = SGDRegressor(max_iter=1000, random_state=0).fit(X_norm, y)
print("Benim (norm) w:", model_norm.w, " b:", model_norm.b)
print("SGD w:         ", sgd.coef_, " b:", sgd.intercept_)   # ~[8.80, -6.12]  ~10.32
print("SGD kaç epoch'ta durdu:", sgd.n_iter_)

# ------------------------------------------------------------
section("Adım 6: LogisticRegression")
print("sigmoid:", sigmoid(np.array([-100.0, 0.0, 100.0])))      # [~0, 0.5, ~1]

X = np.array([[1.0], [2.0], [3.0]])
y = np.array([0.0, 1.0, 1.0])
print("cost:", compute_cost_logistic(X, y, np.array([0.0]), 0.0))       # 0.6931
print("grad:", compute_gradient_logistic(X, y, np.array([0.0]), 0.0))   # ([-0.6667], -0.1667)

X, y = make_class_data()
clf = LogisticRegression(alpha=0.1, num_iters=5000).fit(X, y)
print("w:", clf.w, "b:", clf.b)                       # ~[2.47, -1.24]  ~0.48
print("son cost:", clf.cost_history[-1])              # ~0.384
print("accuracy:", np.mean(clf.predict(X) == y))      # 0.835

sk_clf = SkLogisticRegression(C=np.inf).fit(X, y)     # C=inf -> regularization kapalı
print("sklearn w:", sk_clf.coef_[0], "b:", sk_clf.intercept_[0])
print("w aynı mı?", np.allclose(clf.w, sk_clf.coef_[0], atol=0.01))
print("b aynı mı?", np.allclose(clf.b, sk_clf.intercept_[0], atol=0.01))


# ============================================================
# Adım 7: Regularization
# ============================================================
from sklearn.linear_model import Ridge

section("Adım 7a: regularized cost & gradient")
X = np.array([[1.0], [2.0], [3.0]])
y = np.array([2.0, 4.0, 6.0])
print("cost λ=1:", compute_cost(X, y, np.array([2.0]), 0.0, lambda_=1.0))      # 0.6667
print("grad λ=1:", compute_gradient(X, y, np.array([2.0]), 0.0, lambda_=1.0))  # ([0.6667], 0.0)

y = np.array([0.0, 1.0, 1.0])
print("log cost λ=1:", compute_cost_logistic(X, y, np.array([1.0]), 0.0, lambda_=1.0))      # 0.6629
print("log grad λ=1:", compute_gradient_logistic(X, y, np.array([1.0]), 0.0, lambda_=1.0))  # ([0.4501], 0.1881)

section("Adım 7b: sklearn Ridge / LogisticRegression(C=1/λ) ile karşılaştırma")
X, y = make_data()
X_norm, mu, sigma = zscore_normalize(X)
for lam in [10.0, 100.0]:
    mine = LinearRegression(alpha=0.1, num_iters=2000, lambda_=lam).fit(X_norm, y)
    ridge = Ridge(alpha=lam).fit(X_norm, y)          # sklearn'de Ridge'in alpha'sı = bizim λ
    print(f"λ={lam:<5} benim w: {mine.w}  Ridge w: {ridge.coef_}")
    print("        aynı mı?", np.allclose(mine.w, ridge.coef_, atol=0.01))
# λ=10 → ~[8.08, -5.66]   λ=100 → ~[4.61, -3.37]   (λ=0'da [8.82, -6.12] idi)

X, y = make_class_data()
clf = LogisticRegression(alpha=0.1, num_iters=5000, lambda_=10.0).fit(X, y)
sk_clf = SkLogisticRegression(C=1 / 10.0).fit(X, y)  # C = 1/λ
print("benim w:", clf.w, " sklearn w:", sk_clf.coef_[0])          # ~[1.34, -0.64]
print("aynı mı?", np.allclose(clf.w, sk_clf.coef_[0], atol=0.01))

section("Adım 7c: Overfitting deneyi (polinom, derece 10)")


def make_poly_data(m=15, seed=1):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-3, 3, m))
    y = 0.5 * x**2 - x + 2 + rng.normal(0, 1, m)   # gerçek ilişki: 2. derece
    return x, y


def poly_features(x, degree):
    # x: (m,)  →  (m, degree): [x, x², x³, ..., x^degree]
    return np.column_stack([x**k for k in range(1, degree + 1)])


DEGREE = 10
x_train, y_train = make_poly_data(m=15, seed=1)     # az veri → overfit'e açık
x_test, y_test = make_poly_data(m=200, seed=2)      # modelin hiç görmediği veri

P_train, mu_p, sigma_p = zscore_normalize(poly_features(x_train, DEGREE))
P_test = (poly_features(x_test, DEGREE) - mu_p) / sigma_p   # eğitimin mu/sigma'sı!

x_plot = np.linspace(-3, 3, 300)
P_plot = (poly_features(x_plot, DEGREE) - mu_p) / sigma_p

if SHOW_PLOTS:
    plt.figure(figsize=(9, 5))
    plt.scatter(x_train, y_train, color="black", zorder=3, label="train (15 nokta)")
    plt.plot(x_plot, 0.5 * x_plot**2 - x_plot + 2, "k--", alpha=0.4, label="gerçek fonksiyon")

for lam in [0.0, 0.1, 1.0, 10.0]:
    mdl = LinearRegression(alpha=0.1, num_iters=100000, lambda_=lam).fit(P_train, y_train)
    tr = compute_cost(P_train, y_train, mdl.w, mdl.b)    # λ'sız cost ile ölçüyoruz
    te = compute_cost(P_test, y_test, mdl.w, mdl.b)
    print(f"λ={lam:<5} train cost: {tr:.3f}   test cost: {te:.3f}   max|w|: {np.abs(mdl.w).max():.2f}")
    if SHOW_PLOTS:
        plt.plot(x_plot, mdl.predict(P_plot), label=f"λ={lam}")
# Beklenen:
# λ=0     train ~0.337  test ~1.127  max|w| ~9.65
# λ=0.1   train ~0.386  test ~0.652  max|w| ~1.99
# λ=1     train ~0.425  test ~0.641  max|w| ~1.43
# λ=10    train ~0.667  test ~0.865  max|w| ~0.64

if SHOW_PLOTS:
    plt.ylim(-2, 12)
    plt.legend()
    plt.title(f"Derece {DEGREE} polinom: λ'nın etkisi")
    plt.show()
