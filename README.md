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

**Hardware.** A build targets one libgemmini params file, `HW=<hw>` (`../libgemmini/params/<hw>.yaml`, default
`mx_d16_allfmtx2_asym_lut_vpu_bus128`). It sets the mesh `DIM`, memories, LUT codebooks and the goldens' precision;
tests whose shape does not fit that `DIM` are skipped.

| Template | Keys | Example test |
|---|---|---|
| `fp8`, `fp4` | `size`, `out`, `mvout` | `matmul_tiled_fp8_128x128_requant` |
| `asym` | `act`, `wei`, `size`, `out` | `matmul_tiled_asym_e4m3s_fp4_64x64` |
| `lut_bf16`, `lut_requant` | `fmt`, `size` | `matmul_tiled_fp6_e3m2_lut_128x128` |
| `fp8_chain`, `fp4_chain`, `fp6_chain` | `size` | `matmul_tiled_fp6_64x64_chain` |
| `dramloop` | `act`, `wei`, `size`, `nc`, `kt` | `matmul_tiled_fp4_128x128_dramloop` |
| `llama_mlp`, `llama_attention` | `data`, `native` | `llama_mlp_tiny_native` |
| `lutk`, `mxk_*` (kernels, `make mxk`) | `tag`, `var` | `mxk_kblock8_l7p_lut0` |

*Every line of `mx/tests.txt` names a template and its keys; each combination of key values is one test.*

**Layout**
- `mx/templates/`: one source per kernel; formats, sizes and `DIM` are build flags, never separate files.
- `mx/include/`: MX headers, the hardware params header and `mx_data.h` (golden data, or synthesized inputs without it).
- `mx/golden/`: the bit-exact models; with `GOLDEN=1` they write each test's golden to `mx/data/<hw>/` (not in git).
- `mlps/`, `transformers/`: captured TinyLlama data; the `llama_*` tests always check against it, on 16x16 bus128 only.
- `jobs/`: RTL simulation run lists (test names for `simq run BINARY=jobs/<list>.jobs`).

**Examples** (`../libgemmini/params/`)

| `HW` | What it builds for |
|---|---|
| `mx_d16_allfmtx2_asym_lut_vpu_bus128` | 16x16, every format, the default |
| `mx_d8_allfmtx2_asym_lut_vpu_bus128` | 8x8 |
| `mx_d32_allfmtx2_asym_lut_vpu_bus128` | 32x32 |
| `mx_d16_allfmtx2_asym_lut_vpu_bf16pe` | 16x16 with BF16 PEs |

```shell
./build_rocc.sh mx                                                   # default hardware, results not checked
./build_rocc.sh mx GOLDEN=1                                          # generate goldens, check every result
./build_rocc.sh mx HW="mx_d8_allfmtx2_asym_lut_vpu_bus128 mx_d32_allfmtx2_asym_lut_vpu_bus128" SIZE=256x256
./build_rocc.sh mxk HW=mx_d32_allfmtx2_asym_lut_vpu_bus128
mx/mxtests.py --hw mx_d32_allfmtx2_asym_lut_vpu_bus128 show matmul_tiled_fp4_128x128_dramloop   # flags, data, Spike command
```

RoCC builds (rocket, Spike) use `./build_rocc.sh`, MMIO builds (Radiance) `./build_mmio.sh`. Plain Gemmini tests
(`bareMetalC/`, `imagenet/`, ...) keep using `include/gemmini_params.h`.
