import sys

print("=======================================")
print(" Environment Verification Script")
print("=======================================")

print(f"Python Version: {sys.version.split(' ')[0]}\n")

# Check PyTorch & CUDA
try:
    import torch
    print(f"PyTorch Version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA (GPU) Available: {'✅ YES' if cuda_available else '❌ NO'}")
    if cuda_available:
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("❌ PyTorch is NOT installed.")

# Check other major pipeline libraries
libs = ['ultralytics', 'cv2', 'yaml', 'pandas', 'numpy', 'sklearn', 'umap', 'hdbscan', 'flask', 'matplotlib', 'tensorflow']
print("\nChecking other dependencies:")
for lib in libs:
    try:
        __import__(lib)
        print(f"✅ {lib} installed successfully")
    except ImportError:
        print(f"❌ {lib} missing")

print("=======================================")