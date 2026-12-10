{
  pkgs ? import <nixpkgs> { },
}:
let
  inherit (pkgs) python3Packages;
  src = pkgs.lib.fileset.toSource {
    root = ./.;
    fileset = pkgs.lib.fileset.gitTracked ./.;
  };
in
python3Packages.buildPythonPackage {
  pname = "geoopt";
  version = "0.5.1";
  format = "pyproject";
  inherit src;

  build-system = [
    python3Packages.flit-core
  ];

  dependencies = with python3Packages; [
    torch
    numpy
    scipy
  ];

  nativeCheckInputs = with python3Packages; [
    pytestCheckHook
    pytest
  ];

  enabledTestPaths = [
    "geoopt"
    "tests"
  ];
  pytestFlags = [ "--doctest-modules" ];

  meta = {
    description = "Riemannian optimization in PyTorch";
    homepage = "https://github.com/geoopt/geoopt";
    license = pkgs.lib.licenses.asl20;
  };
}
