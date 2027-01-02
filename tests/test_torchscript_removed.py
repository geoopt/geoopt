import subprocess
import sys
import textwrap


def test_import_and_use_without_torchscript():
    code = textwrap.dedent(
        """
        import torch

        for name in ("script", "trace", "load", "save"):
            if hasattr(torch.jit, name):
                delattr(torch.jit, name)

        import geoopt

        x = torch.randn(4, 3, dtype=torch.float64) * 0.1
        y = torch.randn(4, 3, dtype=torch.float64) * 0.1
        for manifold in (
            geoopt.PoincareBall(),
            geoopt.Stereographic(-1.0),
            geoopt.SphereExact(),
        ):
            a = manifold.projx(x)
            b = manifold.projx(y)
            assert torch.isfinite(manifold.dist(a, b)).all()

        lorentz = geoopt.Lorentz()
        a = lorentz.projx(x)
        b = lorentz.projx(y)
        assert torch.isfinite(lorentz.dist(a, b)).all()

        spd = torch.eye(3, dtype=torch.float64).expand(2, 3, 3) * 2
        out = geoopt.linalg.sym_funcm(spd, torch.sqrt)
        assert torch.allclose(out, spd.sqrt())
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
