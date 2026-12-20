# How to Install Grim

## Goal

Install Grim, build it from source, and optionally register it as a background service.

## Prerequisites

### Linux (ROCm or CUDA)

```bash
# For AMD GPUs (ROCm 7.0+):
/opt/rocm/bin/rocminfo

# For NVIDIA GPUs (CUDA 11.8+):
nvcc --version
nvidia-smi

# Rust 1.86.0+ is required for both:
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### macOS (Metal)

Requirements for Apple Silicon:

- macOS 13.0 or newer on Apple Silicon.
- Xcode selected via `xcode-select` with the Metal toolchain installed. Verify the compiler tools resolve; if `xcrun -sdk macosx metal` reports a missing Metal Toolchain, install the component with `xcodebuild -downloadComponent MetalToolchain`.
- Rust stable 1.86.0 or newer via rustup, including the `rustfmt` and `clippy` components.
- `~/.cargo/env` sourced from `~/.zshenv`, not only `~/.zshrc`, so non-login shells (services, CI, agent runners) find `cargo` and `rustc`.

```bash
# 1. Verify Xcode and the Metal toolchain
xcode-select -p
xcrun --find metal
xcrun --find metallib   # if missing: xcodebuild -downloadComponent MetalToolchain

# 2. Install Rust stable + required components
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
  --default-toolchain stable --component rustfmt --component clippy

# 3. Make cargo visible to non-login shells
printf '%s\n' '. "$HOME/.cargo/env"' >> ~/.zshenv
. "$HOME/.cargo/env"

# 4. Confirm the toolchain
rustc --version
cargo --version
rustfmt --version
cargo clippy --version
```

From the repository root, build and test the Metal backend:

```bash
cargo build -p grim-cli --features metal
cargo build --release -p grim-cli --features metal
cargo test -p grim-backend-metal
```

### Windows

```powershell
# Install Rust via rustup-init.exe
# Install Visual Studio Build Tools
# Install CUDA if using NVIDIA GPU
```

## Steps

1. **Build from source**
   Clone the repository and build the CLI.

   ```bash
   git clone https://github.com/sydonayrex/grim.git
   cd grim
   cargo build --release -p grim-cli
   ```

2. **Install the binary**
   Copy the binary to a location in your PATH.

   ```bash
   cp target/release/grim-cli /usr/local/bin/grim
   ```

3. **Verify the installation**
   Run the doctor command to re-verify every claim Grim makes about itself.

   ```bash
   grim doctor
   ```

   You can also run a pre-flight model check to predict memory fit before attempting to serve:
   ```bash
   grim doctor --model /path/to/model.gguf
   ```

4. **(Optional) Install as a background service**
   Register Grim to run continuously as a system service.

   ```bash
   grim service install
   
   # Or with a custom service name and config file:
   grim service install --name grim-daemon --config /etc/grim/grim.toml
   ```

## Expected Output

When running `grim doctor`, you should see validation checks passing for the unit on disk, OS service visibility, HTTP health, and GPU backend:
```
[grim] checking unit on disk... ok
[grim] checking OS service visibility... ok
...
```

## What Can Go Wrong

- **Missing GPU toolkits**: If ROCm or CUDA are not found during the build, the compiler will fail to build the GPU backends. **Recovery**: Ensure `/opt/rocm/bin` or the CUDA toolkit paths are in your environment variables.
- **Service installation fails**: The OS service manager may deny permission. **Recovery**: Run the service installation step with elevated privileges (e.g., `sudo` or Admin prompt).