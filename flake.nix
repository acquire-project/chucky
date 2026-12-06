{
  description = "Development environment for chucky";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    claude-code.url = "github:sadjow/claude-code-nix";
    claude-code.inputs.nixpkgs.follows = "nixpkgs";
    claude-code.inputs.flake-utils.follows = "flake-utils";
    codex-cli.url = "github:sadjow/codex-cli-nix";
    codex-cli.inputs.nixpkgs.follows = "nixpkgs";
    codex-cli.inputs.flake-utils.follows = "flake-utils";
    git-hooks.url = "github:cachix/git-hooks.nix";
    git-hooks.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self, # required even if the lsp complains
      nixpkgs,
      flake-utils,
      claude-code,
      codex-cli,
      git-hooks,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        pre-commit-check = git-hooks.lib.${system}.run {
          src = ./.;
          hooks = {
            clang-format = {
              enable = true;
              types_or = pkgs.lib.mkForce [
                "c"
                "c++"
                "cuda"
              ];
            };
            gersemi = {
              enable = true;
              name = "gersemi";
              entry = "${pkgs.gersemi}/bin/gersemi -i";
              files = "(\\.cmake$|CMakeLists\\.txt$)";
              pass_filenames = true;
            };
          };
        };

        # Shared dependency lists used by both devShell and the package builds.
        lz4Static = pkgs.lz4.overrideAttrs (old: {
          cmakeFlags = (old.cmakeFlags or [ ]) ++ [ "-DBUILD_STATIC_LIBS=ON" ];
        });
        zstdStatic = pkgs.zstd.override { enableStatic = true; };
        withNvcomp = cudaPackages: cudaPackages.override (args: {
          manifests = args.manifests // {
            nvcomp = pkgs.lib.importJSON (builtins.fetchurl {
              url = "https://developer.download.nvidia.com/compute/nvcomp/redist/redistrib_6.1.0.json";
              sha256 = "sha256-aFOtzUqc/b10/AuPATiJx1mt0pl2sY37whbIjjf2+u0=";
            });
          };
        });
        cuda13 = withNvcomp pkgs.cudaPackages_13_5;

        commonBuildInputs = with pkgs; [
          c-blosc
          lz4Static
          zstdStatic
          zlib
          snappy
          # s3 writer
          aws-c-common
          aws-c-cal
          aws-c-io
          aws-c-http
          aws-c-auth
          aws-c-s3
          aws-c-compression
          aws-c-sdkutils
          aws-checksums
          s2n-tls
        ];
        # GPU build inputs are parameterized by CUDA version. The devshell and
        # the default `chucky` package use CUDA 13.5 (Blackwell-era). A
        # CUDA 12.9 variant (`chucky-cuda12`) is also emitted for downstream
        # consumers that pin the older toolkit.
        mkGpuBuildInputs =
          cudaPackages: with pkgs; [
            cudaPackages.cudatoolkit
            cudaPackages.nvcomp
            cudaPackages.nvcomp.static
            llvmPackages.openmp
          ];

        commonNativeBuildInputs = with pkgs; [
          cmake
          ninja
          pkg-config
        ];

        mkChucky =
          {
            variant, # "gpu" | "cpu"
            cudaPackages ? cuda13,
            pname ? null,
          }:
          let
            isGpu = variant == "gpu";
            stdenv = if isGpu then cudaPackages.backendStdenv else pkgs.stdenv;
            resolvedPname =
              if pname != null then
                pname
              else if isGpu then
                "chucky"
              else
                "chucky-cpu";
          in
          stdenv.mkDerivation {
            pname = resolvedPname;
            version = "0.1.0";
            src = self;

            nativeBuildInputs = commonNativeBuildInputs;
            buildInputs =
              commonBuildInputs ++ pkgs.lib.optionals isGpu (mkGpuBuildInputs cudaPackages);

            cmakeFlags = [
              "-DCHUCKY_ENABLE_GPU=${if isGpu then "ON" else "OFF"}"
              "-DCHUCKY_BUILD_SHARED=ON"
              "-DBUILD_TESTING=OFF"
            ];

            # Tests are disabled in the package builds; CI exercises them via the
            # devShell. CMake still adds `enable_testing()` and the tests subdir,
            # so we override CTest to no-op rather than touch the in-tree CMake.
            doCheck = false;
          };
      in
      {
        checks = {
          inherit pre-commit-check;
        };

        formatter = pkgs.nixfmt-tree;

        packages = {
          # Default GPU package is CUDA 13.5.
          chucky = mkChucky { variant = "gpu"; };
          # Explicit per-CUDA aliases for downstream consumers.
          chucky-cuda13 = mkChucky {
            variant = "gpu";
            pname = "chucky-cuda13";
          };
          chucky-cuda12 = mkChucky {
            variant = "gpu";
            cudaPackages = withNvcomp pkgs.cudaPackages_12;
            pname = "chucky-cuda12";
          };
          chucky-cpu = mkChucky { variant = "cpu"; };
          default = mkChucky { variant = "gpu"; };
        };

        devShells.default = pkgs.mkShell.override { stdenv = pkgs.clangStdenv; } {
          name = "chucky";
          inherit (pre-commit-check) shellHook;

          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ];

          nativeBuildInputs =
            commonNativeBuildInputs
            ++ (with pkgs; [
              claude-code.packages.${system}.default
              codex-cli.packages.${system}.default
              docker
              gdb
              gh
              man-pages
              man-pages-posix
              neocmakelsp
              nixd
              llvmPackages.llvm # llvm-profdata, llvm-cov for coverage
              cuda13.nsight_systems
              perf
              tmux
              tokei
              awscli2
              nodejs_22
              python3
              uv
            ]);

          buildInputs = commonBuildInputs ++ mkGpuBuildInputs cuda13;
        };
      }
    );
}
