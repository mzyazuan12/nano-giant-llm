#!/usr/bin/env python3
"""
Nano-Giant Model Merger
Creates a depth-scaled model using MergeKit's passthrough method.
This implements the SOLAR 10.7B depth up-scaling technique.
"""

import os
import sys
from pathlib import Path
import subprocess
import yaml

def merge_model(config_path: str, output_path: str = "./models/nano-giant-base"):
    """
    Merge model using MergeKit configuration.
    
    Args:
        config_path: Path to merge_config.yml
        output_path: Where to save the merged model
    """
    print(f"🚀 Starting Nano-Giant model merge...")
    print(f"📋 Config: {config_path}")
    print(f"💾 Output: {output_path}")
    
    # Ensure output directory exists
    os.makedirs(output_path, exist_ok=True)
    
    # Run mergekit
    cmd = [
        "mergekit-yaml",
        config_path,
        output_path,
        "--copy-tokenizer",
        "--allow-crimes",  # Allow layer count mismatches
        "--out-shard-size", "5000000000",  # Shard size in bytes (5GB)
    ]
    
    print(f"🔧 Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    if result.returncode == 0:
        print(f"✅ Model merged successfully to {output_path}")
        print(f"📊 Model size: ~12B parameters (depth-scaled from 8B)")
        return output_path
    else:
        print(f"❌ Merge failed with exit code {result.returncode}")
        sys.exit(1)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Merge model using depth up-scaling")
    parser.add_argument(
        "--config",
        type=str,
        default="./merge_config.yml",
        help="Path to merge configuration YAML"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./models/nano-giant-base",
        help="Output directory for merged model"
    )
    
    args = parser.parse_args()
    merge_model(args.config, args.output)

