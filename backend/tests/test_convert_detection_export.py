"""The detection-export converter, and the light imports it depends on."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent

LIGHT_MODULES = (
    "services.motion_classifier",
    "services.comb_features",
    "services.target_identity",
    "services.aircraft_db",
    "services.id_utils",
    "services.classification_columns",
)
HEAVY = ("retina_analytics", "retina_simulation", "fastapi", "sqlalchemy", "core")


class TestLightImports:
    @pytest.mark.parametrize("module", LIGHT_MODULES)
    def test_imports_without_the_server_dependencies(self, module):
        # A None entry in sys.modules makes any import of that name raise, so a
        # module that reaches for the server's stack fails here, whether or not
        # the stack is installed in this environment.
        code = textwrap.dedent(
            f"""
            import sys
            for name in {HEAVY!r}:
                sys.modules[name] = None
            import {module}
            loaded = [m for m in sys.modules if m.split(".")[0] in {HEAVY!r} and sys.modules[m] is not None]
            assert not loaded, loaded
            """
        )
        run = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr

    def test_the_local_haversine_matches_the_servers(self):
        from services import geo, motion_classifier

        assert motion_classifier.haversine_km(51.4, -0.1, 52.2, 0.1) == geo.haversine_km(51.4, -0.1, 52.2, 0.1)
        assert motion_classifier.haversine_km(0, 0, 0, 0) == 0.0
