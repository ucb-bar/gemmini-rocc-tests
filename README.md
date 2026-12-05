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

MX tests run MxGemmini's microscaling matmuls, VPU and LUT paths, with the same binary on Spike, RTL simulation or
FireSim. By default they run on synthesized inputs and print an output checksum; `GOLDEN=1` generates bit-exact
Python goldens for the target hardware and checks every result against them.

**Hardware.** A build targets one params YAML, default `mx/sample_params.yaml` (16x16, every format). It sets the
mesh `DIM`, memories, LUT codebooks and the goldens' precision; tests whose shape does not fit that `DIM` are skipped.
Any libgemmini params file (`libgemmini/params/*.yaml`) works too, e.g. for 8x8, 32x32 or BF16 PEs.
A `type: bf16` YAML (e.g. `mx/sample_bf16_params.yaml`) builds the plain BF16 Gemmini tests instead.

*Every line of `mx/tests.txt` names a template and its keys; each combination of key values is one test.*

**Data.** Due to space and speed, the mx tests don't check their output. Building with `GOLDEN=1` generates a reference header and 
checks against it. Kernel tests (`lutk_*`, `mxk_*`) need generated inputs, so they can only build if the flag `GOLDEN=1` is enabled. Transformer tests (`llama_*`) always check against the small data in `mx/transformer/`. Generating needs python3 + torch, takes minutes and writes large files to `mx/data/<hw>/`.

**Repo Structure**
- `mx/templates/`: one source per kernel; formats, sizes and `DIM` are build flags, never separate files.
- `mx/include/`: MX headers and `mx_data.h` (golden data, or synthesized inputs without it); the build writes each hardware's `gemmini_params.h` from its YAML.
- `mx/golden/`: the bit-exact models; with `GOLDEN=1` they write each test's golden to `mx/data/<hw>/` (not in git).
- `mx/transformer/`: example TinyLlama data; `capture.py` + `gen_transformer.py` generate it for other sizes or models.
- `jobs/`: Example run lists.

```shell
./build_rocc.sh mx                                    # mx/sample_params.yaml, results not checked
./build_rocc.sh mx GOLDEN=1                           # generate goldens and kernel data, check every result
./build_rocc.sh mx /path/to/my_hw.yaml SIZE=256x256   # other hardware (into build_rocc/mx/my_hw/), extra size
./build_rocc.sh mx mx/sample_bf16_params.yaml        # plain BF16 Gemmini tests
mx/mxtests.py --hw /path/to/my_hw.yaml show matmul_tiled_fp4_128x128_dramloop   # flags, data, Spike command
```

RoCC builds (rocket, Spike) use `./build_rocc.sh`, MMIO builds (Radiance) `./build_mmio.sh`. Plain Gemmini tests
(`bareMetalC/`, `imagenet/`, ...) keep using `include/gemmini_params.h`.

*The last commit before the MX additions is `7c540b3`.*
