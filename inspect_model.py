"""
Run this ONCE locally to inspect your H5 model structure.
Usage: python inspect_model.py
Output: prints exact layer names and weight shapes from the H5 file.
"""
import json
import numpy as np

MODEL_PATH = "models/emotion_model.h5"

try:
    import h5py
except ImportError:
    print("pip install h5py")
    exit(1)

print("=" * 60)
print(f"Inspecting: {MODEL_PATH}")
print("=" * 60)

with h5py.File(MODEL_PATH, "r") as f:
    print(f"\nTop-level keys: {list(f.keys())}")
    
    attrs = dict(f.attrs)
    print(f"File attrs: {attrs}")

    if "model_weights" in f:
        wg = f["model_weights"]
        print(f"\n--- model_weights ---")
        print(f"Layer names: {list(wg.keys())}")
        print()
        
        for layer_name in wg.keys():
            lg = wg[layer_name]
            print(f"  [{layer_name}]")
            if hasattr(lg, "keys"):
                for sub in lg.keys():
                    item = lg[sub]
                    if hasattr(item, "keys"):
                        for w in item.keys():
                            arr = np.array(item[w])
                            print(f"    {sub}/{w}: shape={arr.shape} dtype={arr.dtype}")
                    elif hasattr(item, "shape"):
                        arr = np.array(item)
                        print(f"    {sub}: shape={arr.shape} dtype={arr.dtype}")

    if "optimizer_weights" in f:
        print("\n--- optimizer_weights found (these should be SKIPPED) ---")
        og = f["optimizer_weights"]
        for k in list(og.keys())[:5]:
            print(f"  {k}")
        print("  ...")

print("\n" + "=" * 60)
print("Copy and paste the output above and share it.")
print("=" * 60)
