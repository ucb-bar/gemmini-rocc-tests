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

MX tests live in `mx/`. Build them for one target (binaries land in `build_<target>/mx/`):

- RoCC (e.g. rocket, and Spike): `./build_rocc.sh mx`
- MMIO (e.g. Radiance): `./build_mmio.sh mx`

Spike runs the RoCC binaries on the libgemmini params file of the test's config, as `mx/mxtests.py show NAME` prints:
`GEMMINI_PARAMS=../libgemmini/params/<file>.yaml spike --extension=gemmini build_rocc/mx/<test>-baremetal`.
`mx/mxtests.py check` confirms each of those files has its config's DIM and mesh precision.

Most are generated: each line of `mx/tests.txt` is one or more tests built from `mx/templates/`.

Goldens depend on the per mesh row product and accumulation precision in a config's `gemmini_params.h`
(`MESH_PROD_PRECISION` / `MESH_ACC_PRECISION`). The committed data headers record the precision they were made with.
After changing the hardware, copy the elaborated `include/gemmini_params.h` to `include/gemmini_params_<name>.h`, point
the `precision` line (or a test's `params=<name>`) in `mx/tests.txt` at it, map it to a libgemmini params file on a
`spike` line, and rebuild: only headers whose precision differs are regenerated (into `mx/data/`).

The first `make mxk` generates the kernel tests' data into `mx/data/`, which takes several minutes (bit-exact goldens in Python).

```
mx/mxtests.py list        # all test names
mx/mxtests.py show NAME   # how one test is built and run
mx/mxtests.py check       # libgemmini params files match the configs
```
