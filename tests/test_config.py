from __future__ import annotations

from blister_analysis import config as config_module


def test_default_config_returns_isolated_copies():
    first_config = config_module.get_default_config()
    first_config["output"]["save_json"] = "mutated"
    first_config["batch"]["supported_extensions"].append(".unsafe")

    second_config = config_module.get_default_config()

    assert second_config["output"]["save_json"] is True
    assert ".unsafe" not in second_config["batch"]["supported_extensions"]
