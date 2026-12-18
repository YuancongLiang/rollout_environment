from dataclasses import replace
import json
from pathlib import Path

import pytest

from rollout_environment.assets import verify_assets
from rollout_environment.config import RuntimeConfig, PROJECT
from rollout_environment.errors import EnvironmentError


def test_fixed_assets_and_fail_closed(tmp_path):
    config = RuntimeConfig()
    assert verify_assets(config, "tau3_banking")["srt_version"] == "0.0.23"
    with pytest.raises(EnvironmentError, match="source_integrity_error"):
        verify_assets(replace(config, tau_source=str(tmp_path)), "tau3_banking")
