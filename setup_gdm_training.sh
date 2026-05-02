#!/bin/bash
# ============================================================
# Geetan Di Machine - ACE-Step 1.5 Training Pod Setup Script
# Run this on a fresh RunPod PyTorch pod
# Usage: bash setup_gdm_training.sh
# ============================================================

set -e  # Exit on error

echo "============================================================"
echo "  Geetan Di Machine - Training Pod Setup"
echo "  ਗੀਤਾਂ ਦੀ ਮਸ਼ੀਨ - ਸੈੱਟਅੱਪ ਸ਼ੁਰੂ ਹੋ ਰਿਹਾ ਹੈ"
echo "============================================================"

# ─────────────────────────────────────────────
# STEP 1: Clone ACE-Step 1.5
# ─────────────────────────────────────────────
echo ""
echo "▶ Step 1/7: Cloning ACE-Step 1.5..."
cd /workspace
if [ ! -d "ACE-Step-1.5" ]; then
    git clone https://github.com/ace-step/ACE-Step-1.5.git
    echo "✅ ACE-Step 1.5 cloned"
else
    echo "⏭️  ACE-Step-1.5 already exists, skipping"
fi

# ─────────────────────────────────────────────
# STEP 2: Install correct PyTorch version
# ─────────────────────────────────────────────
echo ""
echo "▶ Step 2/7: Installing PyTorch 2.10.0+cu128..."
pip install torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0 \
    --index-url https://download.pytorch.org/whl/cu128 -q
echo "✅ PyTorch installed"

# ─────────────────────────────────────────────
# STEP 3: Install ACE-Step dependencies
# ─────────────────────────────────────────────
echo ""
echo "▶ Step 3/7: Installing ACE-Step dependencies..."
cd /workspace/ACE-Step-1.5
pip install -e . --no-deps -q
pip install accelerate einops lightning lycoris-lora modelscope diskcache -q
pip install transformers==4.57.0 peft>=0.18.0 matplotlib loguru soundfile \
    scipy numba tensorboard fastapi uvicorn vector-quantize-pytorch \
    pywavelets pytorch-wavelets typer-slim torchao==0.16.0 -q
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git -q
echo "✅ Dependencies installed"

# ─────────────────────────────────────────────
# STEP 4: Install FFmpeg
# ─────────────────────────────────────────────
echo ""
echo "▶ Step 4/7: Installing FFmpeg..."
apt-get update -qq && apt-get install -y -qq ffmpeg \
    libavcodec-dev libavformat-dev libavutil-dev \
    libswresample-dev libswscale-dev
echo "/usr/local/lib/python3.11/dist-packages/torch/lib" > /etc/ld.so.conf.d/torch.conf
ldconfig
echo "✅ FFmpeg installed"

# ─────────────────────────────────────────────
# STEP 5: Apply code patches
# ─────────────────────────────────────────────
echo ""
echo "▶ Step 5/7: Applying patches..."

# Patch VAE loader
python3 << 'PYEOF'
with open('/workspace/ACE-Step-1.5/acestep/training_v2/model_loader.py', 'r') as f:
    lines = f.readlines()

new_block = '''    from diffusers.models import AutoencoderOobleck
    import torch

    vae_path = Path(checkpoint_dir) / "vae"
    if not vae_path.is_dir():
        raise FileNotFoundError(f"VAE directory not found: {vae_path}")

    dtype = _resolve_dtype(precision)
    ckpt_file = vae_path / "checkpoint.ckpt"
    if ckpt_file.exists() and not (vae_path / "diffusion_pytorch_model.safetensors").exists():
        vae = AutoencoderOobleck.from_config(str(vae_path))
        ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        new_sd = {}
        for k, v in state_dict.items():
            for prefix in ["autoencoder.", "model.", ""]:
                if k.startswith(prefix):
                    new_sd[k[len(prefix):]] = v
                    break
        vae.load_state_dict(new_sd, strict=False)
        vae = vae.to(device=device, dtype=dtype)
    else:
        vae = AutoencoderOobleck.from_pretrained(str(vae_path))
        vae = vae.to(device=device, dtype=dtype)
    vae.eval()
    logger.info("[OK] VAE loaded from %s (%s)", vae_path, dtype)
    return vae
'''

new_lines = lines[:280] + [new_block] + lines[292:]
with open('/workspace/ACE-Step-1.5/acestep/training_v2/model_loader.py', 'w') as f:
    f.writelines(new_lines)
print("✅ VAE loader patched")
PYEOF

# Patch audio loader to use soundfile instead of torchcodec
cat > /workspace/ACE-Step-1.5/acestep/training/dataset_builder_modules/preprocess_audio.py << 'PYEOF'
import torch
import numpy as np

def load_audio_stereo(audio_path: str, target_sample_rate: int, max_duration: float):
    """Load audio using soundfile (torchcodec bypass for CUDA compatibility)."""
    import soundfile as sf
    import scipy.signal

    data, sr = sf.read(audio_path, dtype='float32', always_2d=True)
    audio = torch.from_numpy(data.T)

    if sr != target_sample_rate:
        num_samples = int(audio.shape[1] * target_sample_rate / sr)
        audio_np = audio.numpy()
        resampled = scipy.signal.resample(audio_np, num_samples, axis=1)
        audio = torch.from_numpy(resampled.astype(np.float32))

    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2, :]

    max_samples = int(max_duration * target_sample_rate)
    if audio.shape[1] > max_samples:
        audio = audio[:, :max_samples]

    return audio, target_sample_rate
PYEOF
echo "✅ Audio loader patched"

# Patch torchcodec exception handling
python3 << 'PYEOF'
with open('/workspace/ACE-Step-1.5/acestep/training/dataset_builder_modules/audio_io.py', 'r') as f:
    content = f.read()
old = 'except ImportError:\n        logger.debug("torchcodec not available (expected on ROCM/Intel platforms), using soundfile fallback")'
new = 'except (ImportError, RuntimeError, OSError):\n        logger.debug("torchcodec not available, using soundfile fallback")'
content = content.replace(old, new)
with open('/workspace/ACE-Step-1.5/acestep/training/dataset_builder_modules/audio_io.py', 'w') as f:
    f.write(content)
print("✅ torchcodec exception patched")
PYEOF

echo "✅ All patches applied"

# ─────────────────────────────────────────────
# STEP 6: Set up checkpoint directories
# ─────────────────────────────────────────────
echo ""
echo "▶ Step 6/7: Setting up checkpoint directories..."
mkdir -p /workspace/checkpoints/acestep-v15-base
mkdir -p /workspace/punjabi-tensors
mkdir -p /workspace/ACE-Step-1.5/punjabi-tensors
mkdir -p /workspace/ACE-Step-1.5/punjabi-lora

# Create symlinks
ln -sf /workspace/checkpoints/acestep-v15-base/vae /workspace/checkpoints/vae 2>/dev/null || true
ln -sf /workspace/checkpoints/acestep-v15-base/umt5-base /workspace/checkpoints/umt5-base 2>/dev/null || true

echo "✅ Directories created"

# ─────────────────────────────────────────────
# STEP 7: Show upload instructions
# ─────────────────────────────────────────────
echo ""
echo "============================================================"
echo "✅ SETUP COMPLETE!"
echo "============================================================"
echo ""
echo "Now upload your files from Mac Terminal:"
echo ""
echo "Get your SSH details from RunPod Connect tab, then run:"
echo ""
echo "  # Upload base model (~5GB)"
echo "  scp -r -P PORT -i ~/.ssh/id_ed25519 \\"
echo "    /Users/rankeshkumar/GDM/acestep-v15-base \\"
echo "    root@IP:/workspace/checkpoints/"
echo ""
echo "  # Upload VAE (~675MB)"
echo "  scp -r -P PORT -i ~/.ssh/id_ed25519 \\"
echo "    /Users/rankeshkumar/GDM/vae \\"
echo "    root@IP:/workspace/checkpoints/acestep-v15-base/"
echo ""
echo "  # Upload Qwen3 text encoder (~1.2GB)"
echo "  scp -r -P PORT -i ~/.ssh/id_ed25519 \\"
echo "    /Users/rankeshkumar/GDM/Qwen3-Embedding-0.6B \\"
echo "    root@IP:/workspace/checkpoints/"
echo ""
echo "  # Upload your trained LoRA (168MB)"
echo "  scp -r -P PORT -i ~/.ssh/id_ed25519 \\"
echo "    /Users/rankeshkumar/GDM/punjabi-lora \\"
echo "    root@IP:/workspace/ACE-Step-1.5/"
echo ""
echo "  # Upload dataset (if retraining)"
echo "  scp -r -P PORT -i ~/.ssh/id_ed25519 \\"
echo "    /Users/rankeshkumar/GDM/punjabi_dataset \\"
echo "    root@IP:/workspace/"
echo ""
echo "Then start Side-Step:"
echo "  cd /workspace/ACE-Step-1.5 && python train.py"
echo ""
echo "ਗੀਤਾਂ ਦੀ ਮਸ਼ੀਨ ਤਿਆਰ ਹੈ! 🎵"
echo "============================================================"
