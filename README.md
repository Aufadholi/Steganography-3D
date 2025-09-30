# Advanced 3D Steganography System

A Python-based system for embedding and extracting secret messages inside 3D mesh models (.obj/.ply) using multiple steganography methods.

## Features

- **Multiple embedding methods**:
  - Method A: Adaptive Vertex Perturbation (Spatial Domain)
  - Method B: Spectral QIM Embedding (Spectral Domain) 
  - Method C: Attribute/Redundancy Embedding
- **Security**: AES-GCM encryption with PBKDF2 key derivation
- **Error correction**: Reed-Solomon coding
- **Robustness**: Survives mesh transformations and light modifications
- **Imperceptibility**: Visually identical to original mesh

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.steganography import Steganography3D

# Initialize system
stego = Steganography3D()

# Embed message
stego_mesh = stego.embed_message(
    mesh_path="model.obj",
    message="Secret message",
    password="your_password",
    method="vertex_perturbation"
)

# Extract message
message = stego.extract_message(
    stego_mesh_path="stego_model.obj", 
    password="your_password"
)
```

## Project Structure

```
src/
├── steganography.py          # Main interface
├── methods/                  # Embedding methods
│   ├── vertex_perturbation.py
│   ├── spectral_qim.py
│   └── attribute_embedding.py
├── utils/                    # Utilities
│   ├── mesh_io.py
│   ├── mesh_ops.py
│   └── qim.py
├── security/                 # Security components
│   ├── encryption.py
│   └── error_correction.py
└── evaluation/              # Evaluation metrics
    ├── metrics.py
    └── robustness_tests.py
```

## Methods Overview

### Method A: Adaptive Vertex Perturbation
- Selects vertices based on curvature and density
- Embeds bits by small displacements along vertex normals
- Uses QIM for robust bit embedding
- Blind extraction (no original mesh needed)

### Method B: Spectral QIM Embedding  
- Uses mesh Laplacian eigenvectors
- Embeds in medium-frequency spectral coefficients
- Robust against smoothing and resampling
- QIM quantization for bit embedding

### Method C: Attribute/Redundancy Embedding
- Embeds in vertex normals, colors, or UV coordinates
- Provides integrity verification
- Fallback channel for critical data

## Security Features

- **Encryption**: AES-GCM 256-bit
- **Key derivation**: PBKDF2-HMAC-SHA256
- **Error correction**: Reed-Solomon RS(255,223)
- **Integrity**: SHA-256 verification
- **PRNG**: Cryptographically secure randomization

## Evaluation Metrics

- Hausdorff distance
- Chamfer distance  
- Normal deviation
- Robustness against transforms, smoothing, decimation

## License

MIT License