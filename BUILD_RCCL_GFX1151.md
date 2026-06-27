# Build RCCL for AMD Strix Halo (gfx1151)

This repository contains a fork of the ROCm `rccl` component with the `gfx1151` branch used to build a working RCCL for AMD Strix Halo APUs.

## Prerequisites

- Arch Linux / CachyOS (or an identical ROCm-supported distro on both nodes)
- ROCm 7.13 installed at `/opt/rocm`
- `hipcc` available at `/opt/rocm/bin/hipcc`
- Build tools: `cmake`, `make`, `gcc`, `git`
- `rdma-core` if you want IB Verbs / SoftRoCE support

```bash
sudo pacman -S cmake make gcc git rdma-core
```

## Build

```bash
# 1. Clone this repository
git clone https://github.com/uv-genai/rccl-gfx1151.git
cd rccl-gfx1151/projects/rccl

# 2. Create build directory
mkdir -p build_gfx1151 && cd build_gfx1151

# 3. Configure
CXX=/opt/rocm/bin/hipcc cmake .. \
    -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc \
    -DDEFAULT_GPUS="gfx1151" \
    -DGPU_TARGETS="gfx1151" \
    -DAMDGPU_TARGETS="gfx1151" \
    -DCMAKE_INSTALL_PREFIX=./install \
    -DBUILD_TESTS=OFF \
    -DGENERATE_SYM_KERNELS=OFF \
    -DENABLE_AMDSMI=OFF \
    -DCMAKE_BUILD_TYPE=Release

# 4. Build (takes ~10 minutes on a fast machine)
make -j$(nproc)
```

The resulting library is:

```text
projects/rccl/build_gfx1151/librccl.so.1.0
```

## Install

Install the custom RCCL into both the system ROCm path and the vLLM virtual environment on **every node**:

```bash
# Back up original libraries
sudo cp /opt/rocm/lib/librccl.so.1.0 /opt/rocm/lib/librccl.so.1.0.bak
sudo cp /home/ugo/software/vllm/.venv/lib/python3.13/site-packages/_rocm_sdk_libraries_gfx1151/lib/librccl.so.1 \
        /home/ugo/software/vllm/.venv/lib/python3.13/site-packages/_rocm_sdk_libraries_gfx1151/lib/librccl.so.1.bak

# Install custom RCCL
sudo cp projects/rccl/build_gfx1151/librccl.so.1.0 /opt/rocm/lib/librccl.so.1.0
sudo cp projects/rccl/build_gfx1151/librccl.so.1.0 \
     /home/ugo/software/vllm/.venv/lib/python3.13/site-packages/_rocm_sdk_libraries_gfx1151/lib/librccl.so.1
```

> Adjust the venv path to match your own setup.

## Verify

```bash
ls -lh /opt/rocm/lib/librccl.so.1.0
ls -lh /home/ugo/software/vllm/.venv/lib/python3.13/site-packages/_rocm_sdk_libraries_gfx1151/lib/librccl.so.1
```

Both should be ~12 MB (the upstream bundled RCCL is much larger).

Run the NCCL test from the vLLM repository:

```bash
cd /home/ugo/software/vllm
set -x RANK 0
set -x WORLD_SIZE 2
set -x MASTER_ADDR 192.168.100.1
set -x MASTER_PORT 29500
python run/testcomm.py
```

You should see:

```text
RCCL version : 2.28.3-gfx1151-rccl:...
Rank 0: sum = 2097152.0
```

## Kernel parameters

On Strix Halo you need:

```text
amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

## Optional: SoftRoCE over Thunderbolt

To use RXE instead of TCP sockets:

```bash
sudo modprobe rdma_rxe
sudo rdma link add rxe0 type rxe netdev thunderbolt0
```

Then set:

```bash
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=rxe0
export NCCL_IB_GID_INDEX=0
export NCCL_IB_TC=106
export NCCL_NET_GDR_LEVEL=0
export NCCL_NET_GDR_READ=0
export NCCL_SOCKET_IFNAME=thunderbolt0
```

Make sure locked memory is unlimited:

```bash
bash -c 'ulimit -l'
```

It should print `unlimited`. If not, configure `/etc/security/limits.conf` and reboot.

## Why this is needed

Upstream RCCL does not include gfx1151 kernels for multi-node collective operations. Without this custom build, `dist.all_reduce` fails with errors like:

```text
HIP failure: invalid kernel file
Missing "iommu=pt" from kernel command line
```

## References

- Original source: https://github.com/kyuz0/rocm-systems/tree/gfx1151-rccl
- vLLM multi-node guide: https://github.com/uv-genai/vllm/blob/strix-halo/doc/MULTINODE_GUIDE.md
