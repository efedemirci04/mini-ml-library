# Mini ML Library

![Python](https://img.shields.io/badge/python-3.15-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-2.5-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/tested%20against-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Sadece **NumPy** kullanarak sıfırdan yazılmış küçük bir makine öğrenmesi kütüphanesi. Linear ve Logistic Regression'ı gradient descent ve L2 regularization ile birlikte içerir; sonuçlar scikit-learn ile karşılaştırılarak doğrulanır.

## İçerik

`ml_from_scratch.py`:

| Fonksiyon / Sınıf | Açıklama |
|---|---|
| `compute_cost(X, y, w, b, lambda_)` | Linear regression için (regularized) MSE cost |
| `compute_gradient(X, y, w, b, lambda_)` | Linear regression gradyanları `dj_dw`, `dj_db` |
| `LinearRegression(alpha, num_iters, lambda_)` | Batch gradient descent ile eğitilen linear regression (`fit`, `predict`, `cost_history`) |
| `zscore_normalize(X)` | Z-score normalizasyonu, `(X_norm, mu, sigma)` döner |
| `sigmoid(z)` | Sigmoid aktivasyon fonksiyonu |
| `compute_cost_logistic(X, y, w, b, lambda_)` | Logistic regression için (regularized) log-loss |
| `compute_gradient_logistic(X, y, w, b, lambda_)` | Logistic regression gradyanları |
| `LogisticRegression(alpha, num_iters, lambda_)` | Gradient descent ile eğitilen logistic regression (`fit`, `predict_proba`, `predict`) |

Tüm hesaplamalar vektörize edilmiştir (döngü yalnızca gradient descent iterasyonlarında).

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Kütüphanenin kendisi yalnızca `numpy` gerektirir. `matplotlib` ve `scikit-learn` sadece `test.py` için gereklidir.

## Kullanım

```python
import numpy as np
from ml_from_scratch import LinearRegression, LogisticRegression, zscore_normalize

# Linear Regression
X = np.random.rand(100, 2) * 10
y = X @ np.array([3.0, -2.0]) + 5.0

X_norm, mu, sigma = zscore_normalize(X)
model = LinearRegression(alpha=0.1, num_iters=1000).fit(X_norm, y)
model.predict((np.array([[1.0, 1.0]]) - mu) / sigma)   # yeni veri de aynı mu/sigma ile normalize edilmeli

# Logistic Regression (L2 regularization ile)
X = np.random.randn(200, 2)
y = (X[:, 0] - X[:, 1] > 0).astype(float)
clf = LogisticRegression(alpha=0.1, num_iters=5000, lambda_=1.0).fit(X, y)
clf.predict_proba(X[:5]), clf.predict(X[:5])
```

## Testler / Deneyler

```bash
python test.py
```

`test.py` adım adım şunları yapar (grafikleri kapatmak için dosyadaki `SHOW_PLOTS = False`):

1. **Cost ve gradient** fonksiyonlarını elle hesaplanmış değerlerle kontrol eder.
2. **LinearRegression**'ı sentetik veride eğitir, farklı `alpha` değerleriyle yakınsamayı/ıraksamayı çizer.
3. **Z-score normalizasyonun** gradient descent'i nasıl hızlandırdığını gösterir.
4. Sonuçları **scikit-learn** (`LinearRegression`, `SGDRegressor`, `LogisticRegression`) ile karşılaştırır.
5. **Regularization**: sonuçları `Ridge(alpha=λ)` ve `LogisticRegression(C=1/λ)` ile karşılaştırır.
6. **Overfitting deneyi**: 15 noktaya 10. derece polinom fit edip λ'nın etkisini gösterir.

Aşağıdaki grafikler `test.py` tarafından çizilir. Kodu değiştirdikten sonra `images/` klasöründeki PNG'leri yeniden üretmek için:

```bash
python save_plots.py
```

### Learning rate ve yakınsama

Ham (normalize edilmemiş) veride gradient descent yalnızca küçük `alpha` ile yakınsar; `alpha=0.03` yavaşça, `alpha=0.05` hızla ıraksar.

![Ham veri üzerinde gradient descent](images/gradient_descent_raw.png)

### Z-score normalizasyonun etkisi

Normalize edilmiş veride çok daha büyük `alpha` değerleri kullanılabilir: `alpha=1.0` ile cost 2-3 iterasyonda minimuma iner (ham veride bunun için binlerce iterasyon gerekiyordu). `alpha=2.5` ise ıraksar.

![Normalize veride farklı alpha değerleri](images/normalized_alpha.png)

### Regularization ve overfitting

![Derece 10 polinom: λ'nın etkisi](images/regularization_overfitting.png)

Örnek çıktı (overfitting deneyi):

| λ | Train cost | Test cost | max\|w\| |
|---|---|---|---|
| 0 | 0.337 | 1.127 | 9.65 |
| 0.1 | 0.386 | 0.652 | 1.99 |
| 1 | 0.425 | 0.641 | 1.43 |
| 10 | 0.667 | 0.865 | 0.64 |

Regularization olmadan model train verisini ezberliyor (düşük train, yüksek test cost); uygun bir λ test hatasını belirgin şekilde düşürüyor, çok büyük λ ise underfit'e yol açıyor.

Tüm karşılaştırmalarda ağırlıklar scikit-learn ile `atol=0.01` toleransında birebir eşleşir.

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
