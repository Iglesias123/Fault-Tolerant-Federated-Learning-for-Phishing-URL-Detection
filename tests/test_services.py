import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import ROOT, load_service
from flcore import artifact, bootstrap, data


# ---------------- features service ----------------
@pytest.fixture(scope="module")
def feat():
    return TestClient(load_service("features").app)


def test_extract_lexical_features(feat):
    r = feat.post("/extract", json={"url": "http://192.168.1.7/login@x.com//a"}).json()["features"]
    assert r["having_IP_Address"] == -1 and r["having_At_Symbol"] == -1 and r["double_slash_redirecting"] == -1
    assert r["SSLfinal_State"] == -1                      # plain http


def test_extract_subdomains_hyphen_port_and_unknowns(feat):
    r = feat.post("/extract", json={"url": "https://a.b.c.my-bank.com:8443/x"}).json()
    f = r["features"]
    assert f["having_Sub_Domain"] == -1 and f["Prefix_Suffix"] == -1 and f["port"] == -1
    assert f["SSLfinal_State"] is None                    # https: needs the certificate -> unknown
    assert len(r["derived"]) + len(r["unknown"]) == 30 and "Page_Rank" in r["unknown"]


def test_extract_country_suffix_and_missing_scheme(feat):
    f = feat.post("/extract", json={"url": "binus.ac.id"}).json()["features"]
    assert f["having_Sub_Domain"] == 1 and f["SSLfinal_State"] is None


@pytest.mark.parametrize("bad", ["ftp://x.com", "has space.com", "http://", "http://host:99999/"])
def test_extract_rejects_bad_urls(feat, bad):
    assert feat.post("/extract", json={"url": bad}).status_code == 422


def test_catalog_covers_dataset_columns(feat):
    names = [c["name"] for c in feat.get("/catalog").json()["features"]]
    assert names == data.feature_names()


# ---------------- inference service ----------------
@pytest.fixture()
def inf(tmp_path, monkeypatch):
    boot = tmp_path / "boot.npz"
    bootstrap.main(str(boot))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("BOOTSTRAP_MODEL", str(boot))
    monkeypatch.setenv("INTERNAL_TOKEN", "secret")
    return TestClient(load_service("inference").app), boot


def test_predict_and_imputation(inf):
    c, _ = inf
    cat = load_service("features", "catalog")
    bad = {n: -1 for n in cat.NAMES}; bad["Redirect"] = 1
    good = {n: 1 for n in cat.NAMES}; good["Redirect"] = 0
    assert c.post("/predict", json={"features": bad}).json()["label"] == "phishing"
    assert c.post("/predict", json={"features": good}).json()["label"] == "legitimate"
    r = c.post("/predict", json={"features": {"SSLfinal_State": -1}}).json()
    assert len(r["imputed"]) == 29 and 0 <= r["phishing_probability"] <= 1


@pytest.mark.parametrize("payload", [{"nope": 1}, {"SSLfinal_State": 5}])
def test_predict_validation(inf, payload):
    assert inf[0].post("/predict", json={"features": payload}).status_code == 422


def test_publish_requires_token_and_bumps_version(inf):
    c, boot = inf
    body = boot.read_bytes()
    assert c.put("/internal/model", content=body).status_code == 403
    assert c.put("/internal/model", content=b"garbage", headers={"x-internal-token": "secret"}).status_code == 400
    r = c.put("/internal/model", content=body, headers={"x-internal-token": "secret"})
    assert r.status_code == 201 and r.json()["version"] == 1
    assert c.get("/model").json()["meta"]["version"] == 1
    assert c.put("/internal/model", content=body, headers={"x-internal-token": "secret"}).json()["version"] == 2


# ---------------- gateway ----------------
def test_gateway_blocks_internal_routes_and_unknown_services(monkeypatch):
    monkeypatch.setenv("WEB_DIR", str(ROOT / "services" / "gateway" / "web"))
    gw = TestClient(load_service("gateway").app)
    assert gw.post("/api/inference/internal/model").status_code == 404
    assert gw.get("/api/inference/%2e%2e/internal/model").status_code == 404
    assert gw.get("/api/nothing/x").status_code == 404
    assert gw.get("/healthz").json() == {"status": "ok"}
    assert "Phishing-FL" in gw.get("/").text
