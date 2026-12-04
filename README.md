# Quickstart
1. Clone submodules:
    ```bash
    git submodule update --init --recursive
    ```
1. Build the tests in this repo:
    ```bash
    ./build.sh
    ```

The tests' binaries will be installed in `build/`. The tests whose source code can be found in `bareMetalC/` will be installed in `build/bareMetalC/`, the tests in `imagenet/` will be installed in `build/imagenet/`, and so forth.

To run the tests yourself on a Gemmini ISA simulator, follow these steps:
1. Install [esp-isa-sim](https://github.com/ucb-bar/esp-isa-sim). If you are using [Chipyard](https://github.com/ucb-bar/chipyard), then running `./scripts/build-toolchains.sh esp-tools` from Chipyard's root directory will install it for you. The ISA simulator is called `spike`.
1. Run test programs on `spike`:
    ```bash
    cd build/bareMetalC
    spike --extension=gemmini mvin_mvout-baremetal
    ```

# Writing Your Own Gemmini Tests
`bareMetalC/template.c` is a template Gemmini test that you can base your own Gemmini tests off of. To write your own Gemmini test, run:

```bash
cp bareMetalC/template.c bareMetalC/my_test.c
```

Then, add `my_test` to the `tests` list at the top of `bareMetalC/Makefile`. Afterwards, running `./build.sh` will install `my_test-baremetal` in `build/bareMetalC`.


# MX tests

MX tests live in `mx/` and are built for one target hardware: a libgemmini params file
(`../libgemmini/params/<hw>.yaml`) that also drives Spike, and from which RTL configs are elaborated. The same binary
gives the same result on Spike, RTL simulation or FireSim.

**Tests.** Every test is a template in `mx/templates/` plus keys on a line of `mx/tests.txt` (format, size, variant);
`mx/mxtests.py` expands the lines into test names and build flags. No test has its own source per size or `DIM`.

**Hardware.** `HW=<hw>` (a params file name or path; default `mx_d16_allfmtx2_asym_lut_vpu_bus128`) gives the build
its `DIM`, memory sizes and LUT codebooks as `-D` flags, and the goldens their per mesh row precision. Each test builds
for that `DIM` when its shape splits into the mesh tiles, into `build_<target>/mx/<hw>/`. Several files
(`HW="<hw> <hw> ..."`) build one after another.

**Sizes.** `SIZE=MxN[xK],...` also builds every sized test at those sizes, with goldens generated for them.

**Goldens.** Committed data headers (`include/matmul_*.h`) record the precision they were made with, and are used when
it matches the hardware's. Tests without one are opt-in: `GOLDEN=1`, `SIZE=`, or asking for the test by name, generates
its golden into `mx/data/<hw>/` (bit-exact Python models, so this can take minutes). Kernel tests (`mxk`) always
generate their data sets for the hardware.
The TinyLlama MLP and attention kernels (`llama_mlp`, `llama_attention`) run on small captured data committed in
`mlps/` and `transformers/`, so they build only for hardware with that data's precision (16x16).

**Targets.** RoCC binaries (rocket, Spike): `./build_rocc.sh`; MMIO binaries (Radiance): `./build_mmio.sh`.

```shell
./build_rocc.sh mx HW=mx_d32_allfmtx2_asym_lut_vpu_bus128            # tests with committed goldens
./build_rocc.sh mx HW=mx_d32_allfmtx2_asym_lut_vpu_bus128 GOLDEN=1   # all tests, generating missing goldens
./build_rocc.sh mx HW="mx_d8_allfmtx2_asym_lut_vpu_bus128 mx_d16_allfmtx2_asym_lut_vpu_bus128" SIZE=256x256
./build_rocc.sh mxk HW=mx_d16_allfmtx2_asym_lut_vpu_bf16pe           # kernel tests
mx/mxtests.py --hw mx_d32_allfmtx2_asym_lut_vpu_bus128 show matmul_tiled_fp8_64x64_dramloop   # build flags, data, Spike command
GEMMINI_PARAMS=../libgemmini/params/mx_d32_allfmtx2_asym_lut_vpu_bus128.yaml spike --extension=gemmini \
  build_rocc/mx/mx_d32_allfmtx2_asym_lut_vpu_bus128/matmul_tiled_fp8_64x64_dramloop-baremetal
```

Plain Gemmini tests (`bareMetalC/`, `imagenet/`, ...) keep using `include/gemmini_params.h`.
