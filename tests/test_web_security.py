"""Only the ingress proxy may connect, and stored secrets never leave the add-on."""
import json
import os
import stat
from unittest.mock import MagicMock, patch

import pytest

from smartboiler import setup_config
from smartboiler.setup_config import SECRET_PLACEHOLDER, load_setup_config, save_setup_config
from smartboiler.web_server import INGRESS_PROXY_IP, _reset_rate_limits, app

SECRETS = {"solax_client_secret": "solax-key", "influxdb_password": "influx-key"}
CONFIG = {
    "boiler_switch_entity_id": "switch.boiler", "solax_client_id": "id", "solax_inverter_sn": "SN",
    "influxdb_host": "influx", **SECRETS,
}


@pytest.fixture
def setup_file(tmp_path, monkeypatch):
    path = tmp_path / "smartboiler_setup.json"
    monkeypatch.setattr(setup_config, "_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(setup_config, "_SETUP_PATH", str(path))
    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    _reset_rate_limits()
    save_setup_config(CONFIG)
    return path


def stored():
    config = load_setup_config()
    return {key: config[key] for key in SECRETS}


@pytest.mark.parametrize("path", ["/", "/settings", "/api/config", "/api/energy"])
def test_under_supervisor_only_the_ingress_proxy_may_connect(setup_file, monkeypatch, path):
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x")
    client = app.test_client()
    for ip in ("172.30.33.5", "172.30.32.1", "127.0.0.1"):
        assert client.get(path, environ_overrides={"REMOTE_ADDR": ip}).status_code == 403
    assert client.get(path, environ_overrides={"REMOTE_ADDR": INGRESS_PROXY_IP}).status_code == 200


def test_forwarded_header_does_not_help(setup_file, monkeypatch):
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x")
    r = app.test_client().get("/api/config", headers={"X-Forwarded-For": INGRESS_PROXY_IP},
                              environ_overrides={"REMOTE_ADDR": "172.30.33.5"})
    assert r.status_code == 403


def test_config_has_no_secrets_not_even_old_ones(setup_file):
    (setup_file.parent / "options.json").write_text(json.dumps({"influxdb_pass": "old-key"}))
    r = app.test_client().get("/api/config")
    assert {key: r.json[key] for key in SECRETS} == dict.fromkeys(SECRETS, SECRET_PLACEHOLDER)
    assert "-key" not in r.text
    assert r.json["solax_client_id"] == "id"


def test_saving_the_form_keeps_replaces_or_clears_a_secret(setup_file):
    client = app.test_client()
    form = client.get("/api/config").json
    assert client.post("/api/config", json=form).status_code == 200
    assert stored() == SECRETS
    client.post("/api/config", json={**form, "influxdb_password": "new"})
    assert stored() == {**SECRETS, "influxdb_password": "new"}
    client.post("/api/config", json={**form, "influxdb_password": ""})
    assert stored() == {**SECRETS, "influxdb_password": ""}


def test_empty_secret_stays_empty(setup_file):
    save_setup_config({**CONFIG, "influxdb_password": ""})
    assert app.test_client().get("/api/config").json["influxdb_password"] == ""


def test_solax_test_button_uses_the_stored_secret(setup_file):
    form = app.test_client().get("/api/config").json
    with patch("smartboiler.solax_cloud.from_config", return_value=None) as from_config:
        app.test_client().post("/api/test/solax", json=form)
    assert from_config.call_args[0][0]["solax_client_secret"] == "solax-key"


def test_influx_test_button_uses_the_stored_password(setup_file):
    influxdb = MagicMock()
    with patch.dict("sys.modules", influxdb=influxdb):
        app.test_client().post("/api/test/influxdb", json={"host": "h", "password": SECRET_PLACEHOLDER})
    assert influxdb.InfluxDBClient.call_args[1]["password"] == "influx-key"


def test_config_file_is_readable_by_the_owner_only(setup_file):
    def mode():
        return stat.S_IMODE(os.stat(setup_file).st_mode)
    assert mode() == 0o600
    setup_file.chmod(0o644)   # written by a version before 1.8.5
    load_setup_config()
    assert mode() == 0o600
