#!/usr/bin/env python3
"""Installation script for EpixVanity."""

import sys
import subprocess
import platform
from pathlib import Path


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("[ERROR] Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"[OK] Python {version.major}.{version.minor}.{version.micro} detected")
    return True


def install_dependencies():
    """Install required dependencies."""
    print("\nInstalling dependencies...")
    
    try:
        # Install core dependencies
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], check=True)
        
        print("[OK] Core dependencies installed")
        return True
    
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Failed to install dependencies: {e}")
        return False


def install_gpu_support():
    """Optionally install GPU support."""
    print("\nGPU Support Installation")
    print("=" * 30)

    gpu_installed = False

    # Check for NVIDIA GPU
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if result.returncode == 0:
            print("NVIDIA GPU detected")

            response = input("Install CUDA support? (y/N): ").lower().strip()
            if response in ['y', 'yes']:
                print("Installing CUDA support...")
                try:
                    subprocess.run([
                        sys.executable, "-m", "pip", "install", "pycuda"
                    ], check=True)
                    print("[OK] CUDA support installed")
                    gpu_installed = True
                except subprocess.CalledProcessError:
                    print("[ERROR] Failed to install CUDA support")
                    print("[TIP] You may need to install CUDA toolkit first")
                    print("[TIP] See: https://developer.nvidia.com/cuda-downloads")
        else:
            print("[INFO] No NVIDIA GPU detected")

    except FileNotFoundError:
        print("[INFO] nvidia-smi not found, skipping CUDA detection")

    # OpenCL support
    print("\nOpenCL Support")
    response = input("Install OpenCL support? (y/N): ").lower().strip()
    if response in ['y', 'yes']:
        print("Installing OpenCL support...")
        try:
            subprocess.run([
                sys.executable, "-m", "pip", "install", "pyopencl"
            ], check=True)
            print("[OK] OpenCL support installed")
            gpu_installed = True
        except subprocess.CalledProcessError:
            print("[ERROR] Failed to install OpenCL support")
            print("[TIP] You may need to install OpenCL drivers first")
            print("[TIP] For Intel/AMD: Install your GPU drivers")
            print("[TIP] For NVIDIA: CUDA toolkit includes OpenCL")

    if not gpu_installed:
        print("\n[INFO] No GPU acceleration installed - CPU-only mode available")
        print("[TIP] You can install GPU support later with:")
        print("   pip install pycuda      # For CUDA")
        print("   pip install pyopencl    # For OpenCL")


def install_package():
    """Install the EpixVanity package."""
    print("\nInstalling EpixVanity...")
    
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-e", "."
        ], check=True)
        
        print("[OK] EpixVanity installed successfully")
        return True
    
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Failed to install EpixVanity: {e}")
        return False


def test_installation():
    """Test the installation."""
    print("\nTesting installation...")

    try:
        # Test basic import
        import epix_vanity
        print("[OK] Basic import successful")

        # Test CLI
        result = subprocess.run([
            "epix-vanity", "--help"
        ], capture_output=True, text=True)

        if result.returncode == 0:
            print("[OK] CLI working")
        else:
            print("[ERROR] CLI test failed, trying alternative...")
            # Try alternative CLI access
            result = subprocess.run([
                sys.executable, "-c", "from epix_vanity.cli import main; main()"
            ], input="--help\n", capture_output=True, text=True)
            if "EpixVanity" in result.stdout or result.returncode == 0:
                print("[OK] CLI accessible via Python")
            else:
                print("[ERROR] CLI test failed")
                return False

        # Test core functionality
        from epix_vanity.core.config import EpixConfig
        from epix_vanity.core.crypto import EpixCrypto

        config = EpixConfig.default_testnet()
        crypto = EpixCrypto(config)
        keypair = crypto.generate_keypair()

        print("[OK] Core functionality working")
        print(f"Sample address: {keypair.address}")

        # Test GPU availability
        from epix_vanity.gpu import CUDA_AVAILABLE, OPENCL_AVAILABLE
        if CUDA_AVAILABLE:
            print("[OK] CUDA support available")
        if OPENCL_AVAILABLE:
            print("[OK] OpenCL support available")
        if not CUDA_AVAILABLE and not OPENCL_AVAILABLE:
            print("[INFO] GPU acceleration not available (CPU-only mode)")

        return True

    except Exception as e:
        print(f"[ERROR] Installation test failed: {e}")
        return False


def main():
    """Main installation function."""
    print("EpixVanity Installation Script")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Check if we're in the right directory
    if not Path("requirements.txt").exists():
        print("[ERROR] requirements.txt not found")
        print("Please run this script from the EpixVanity root directory")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Install package
    if not install_package():
        sys.exit(1)
    
    # GPU support (optional)
    install_gpu_support()
    
    # Test installation
    if test_installation():
        print("\nInstallation completed successfully!")
        print("\nNext steps:")
        print("1. Try: epix-vanity info")
        print("2. Generate a vanity address: epix-vanity generate abc")
        print("3. See examples: python examples/basic_usage.py")
    else:
        print("\n[ERROR] Installation completed with errors")
        sys.exit(1)


if __name__ == "__main__":
    main()
