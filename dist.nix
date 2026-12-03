{
  pkgs ? import <nixpkgs> { },
}:
let
  inherit (pkgs) lib;
  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.gitTracked ./.;
  };
in
pkgs.runCommand "geoopt-dist"
  {
    nativeBuildInputs = with pkgs.python3Packages; [
      build
      flit-core
    ];
  }
  ''
    cp -r ${src} source
    chmod -R u+w source
    cd source
    HOME=$TMPDIR python -m build --no-isolation --outdir $out
  ''
