"""AdaBoost'un başlangıç ağırlıklarını her uyumun kendi etiketlerinden hesapla."""

from sklearn.ensemble import AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight


class BalancedAdaBoostClassifier(AdaBoostClassifier):
    """Her sınıfa başlangıçta eşit toplam ağırlık verir. Sonraki turları AdaBoost yönetir."""

    def fit(self, X, y):
        # Dış katmanın veya tüm verinin ağırlıklarını iç katmanlara taşımıyoruz.
        weights = compute_sample_weight(class_weight="balanced", y=y)
        return super().fit(X, y, sample_weight=weights)
