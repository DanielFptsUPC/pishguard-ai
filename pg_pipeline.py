"""Pipeline de PhishGuard AI (sin carga de datos): se importa en el entrenamiento y en la app."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

PERFIL_A_NUM = ["host_len", "host_digits", "host_digit_ratio", "host_hyphens", "host_dots", "host_vowel_ratio", "host_entropy",
                "host_max_label", "TLDLength", "tld_age", "iana_is_idn", "pct_zone_listed", "in_abuse_top20", "listed_oct25_mar26",
                "IsDomainIP", "tld_has_port"]
PERFIL_CAT = ["iana_tag", "spamhaus_tld_type"]


class Recorte(BaseEstimator, TransformerMixin):
    def __init__(self, q_bajo=0.01, q_alto=0.99):
        self.q_bajo, self.q_alto = q_bajo, q_alto
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.quantile(X, self.q_bajo, axis=0); self.hi_ = np.quantile(X, self.q_alto, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
    def get_feature_names_out(self, input_features=None):
        return input_features


def es_conteo(c):
    return (c.startswith("NoOf") or c.endswith("Length") or c in ["host_len", "host_digits", "host_hyphens", "host_dots",
            "host_max_label", "LineOfCode", "listed_oct25_mar26", "tld_age"])


def preprocesador(num_cols=PERFIL_A_NUM, con_texto=True, max_features=2000):
    conteo = [c for c in num_cols if es_conteo(c)]
    resto = [c for c in num_cols if c not in conteo]
    trans = [("conteo", Pipeline([("recorte", Recorte()), ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                  ("esc", StandardScaler())]), conteo),
             ("num", StandardScaler(), resto),
             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), PERFIL_CAT)]
    if con_texto:
        trans.append(("texto", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=max_features), "host"))
    return ColumnTransformer(trans)
