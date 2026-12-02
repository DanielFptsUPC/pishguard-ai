"""Construye las variables del Perfil A a partir de una URL cruda (para test externo y despliegue)."""
import re, numpy as np, pandas as pd
from urllib.parse import urlsplit

import os
DATA = os.path.dirname(os.path.abspath(__file__))
IA = pd.read_json(f"{DATA}/iana_tld_norm.json", dtype={"tld_norm": str}).set_index("tld_norm")
SP = pd.read_excel(f"{DATA}/spamhaus_tld_norm.xlsx", sheet_name="tld_abuse", dtype={"tld_norm": str}).set_index("tld_norm")
ANIO_MEDIANO = 1985.0          # mediana de tld_created_year en el dataset limpio (imputación de IP / TLD desconocido)
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def entropia(s):
    return -sum((s.count(ch) / len(s)) * np.log2(s.count(ch) / len(s)) for ch in set(s)) if s else 0.0


def fila(url):
    u = url.strip()
    if "://" not in u:
        u = "http://" + u
    netloc = urlsplit(u).netloc.lower().split("@")[-1]
    domain, _, port = netloc.partition(":")
    es_ip = bool(IP_RE.match(domain))
    tld = "ip" if es_ip else domain.rsplit(".", 1)[-1]
    host = re.sub(r"^www\.", "", domain)
    labels = host.split(".")
    ia = IA.loc[tld] if tld in IA.index else None
    sp = SP.loc[tld] if tld in SP.index else None
    anio = ia["tld_created_year"] if ia is not None and pd.notna(ia["tld_created_year"]) else ANIO_MEDIANO
    n = max(len(host), 1)
    return {
        "URL": url, "host": host,
        "host_len": len(host), "host_digits": sum(ch.isdigit() for ch in host),
        "host_digit_ratio": sum(ch.isdigit() for ch in host) / n, "host_hyphens": host.count("-"),
        "host_dots": host.count("."), "host_vowel_ratio": sum(ch in "aeiou" for ch in host) / n,
        "host_entropy": entropia(host), "host_max_label": max(len(x) for x in labels),
        "TLDLength": len(tld) if not es_ip else len(domain.rsplit(".", 1)[-1]),
        "tld_age": 2026 - anio,
        "iana_is_idn": int(ia["iana_is_idn"]) if ia is not None and pd.notna(ia["iana_is_idn"]) else 0,
        "pct_zone_listed": float(sp["pct_zone_listed"]) if sp is not None and pd.notna(sp["pct_zone_listed"]) else 0.0,
        "in_abuse_top20": int(sp["in_abuse_top20"]) if sp is not None else 0,
        "listed_oct25_mar26": float(sp["listed_oct25_mar26"]) if sp is not None and pd.notna(sp["listed_oct25_mar26"]) else 0.0,
        "IsDomainIP": int(es_ip), "tld_has_port": int(bool(port)),
        "iana_tag": "ip" if es_ip else (ia["iana_tag"] if ia is not None else "desconocido"),
        "spamhaus_tld_type": sp["spamhaus_tld_type"] if sp is not None else "no_listado",
    }


def features_from_urls(urls):
    return pd.DataFrame([fila(u) for u in urls])
