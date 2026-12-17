"""Run with: PYTHONPATH=src python -m pytest tests -q"""
import os

import pytest

from genzura.features import FEATURE_NAMES, extract_features, registered_domain
from genzura.normalize import normalize_url, split_url


def test_normalize_removes_scheme_www_and_trailing_slash():
    assert normalize_url("HTTPS://WWW.BK.RW/Personal/") == "bk.rw/Personal"
    assert normalize_url("bk.rw") == "bk.rw"


def test_split_url():
    assert split_url("a.com/x/y?q=1") == ("a.com", "/x/y", "q=1")


def test_feature_vector_length():
    assert len(extract_features("bk-rwanda-verify.com/login")) == len(FEATURE_NAMES)


def test_brand_mismatch_and_ip():
    f = dict(zip(FEATURE_NAMES, extract_features("bk-rwanda-verify.com/login")))
    assert f["brand_mismatch"] == 1
    f = dict(zip(FEATURE_NAMES, extract_features("41.186.22.14/momo/pin")))
    assert f["has_ip"] == 1
    f = dict(zip(FEATURE_NAMES, extract_features("bk.rw/personal")))
    assert f["brand_mismatch"] == 0


def test_registered_domain():
    assert registered_domain("login.irembo.gov.rw/x") == "irembo.gov.rw"


@pytest.mark.skipif(not os.path.exists("models/genzura_model.joblib"), reason="model not trained")
def test_model_end_to_end():
    from genzura.predict import check_url
    assert check_url("https://bk-rwanda-verify.com/login")["verdict"] == "DANGEROUS"
    assert check_url("https://irembo.gov.rw/home")["verdict"] == "SAFE"
    r = check_url("https://example-scam.xyz/verify")
    assert 0 <= r["risk_score"] <= 100
