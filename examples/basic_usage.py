"""
Basic usage examples for the 3D steganography system.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from steganography import Steganography3D
from utils import save_mesh
import trimesh


def example_1_basic_embedding():
    """Example 1: Basic message embedding and extraction."""
    print("Example 1: Basic Embedding")
    print("-" * 30)
    
    # Create a test mesh
    mesh = trimesh.creation.icosphere(subdivisions=2)
    save_mesh(mesh, "test_mesh.obj")
    
    # Initialize steganography system
    stego = Steganography3D(method='vertex_perturbation')
    
    # Embed a message
    message = "This is a secret message!"
    password = "secure_password"
    
    stego.embed_message("test_mesh.obj", message, password, "stego_mesh.obj")
    print(f"✓ Embedded: '{message}'")
    
    # Extract the message
    extracted = stego.extract_message("stego_mesh.obj", password, "test_mesh.obj")
    print(f"✓ Extracted: '{extracted}'")
    
    print(f"Success: {message == extracted}\n")


def example_2_different_methods():
    """Example 2: Compare different embedding methods."""
    print("Example 2: Different Methods")
    print("-" * 30)
    
    # Create test mesh
    mesh = trimesh.creation.icosphere(subdivisions=2)
    save_mesh(mesh, "test_mesh2.obj")
    
    message = "Compare methods!"
    password = "test123"
    
    methods = ['vertex_perturbation', 'spectral_qim', 'attribute_embedding']
    
    for method in methods:
        try:
            # Initialize with specific method
            stego = Steganography3D(method=method)
            
            # Check capacity
            capacity = stego.get_capacity("test_mesh2.obj")
            print(f"{method}: Capacity = {capacity['effective_capacity_bytes']} bytes")
            
            # Embed and extract
            output_file = f"stego_{method}.obj"
            stego.embed_message("test_mesh2.obj", message, password, output_file)
            extracted = stego.extract_message(output_file, password, "test_mesh2.obj")
            
            success = extracted == message
            print(f"{method}: {'✓' if success else '✗'} {extracted}")
            
        except Exception as e:
            print(f"{method}: ✗ Error - {e}")
    
    print()


def example_3_security_features():
    """Example 3: Security features (encryption, error correction)."""
    print("Example 3: Security Features")
    print("-" * 30)
    
    # Create test mesh
    mesh = trimesh.creation.cylinder(radius=1, height=2)
    mesh = mesh.subdivide()
    save_mesh(mesh, "secure_mesh.obj")
    
    message = "Top secret information!"
    password = "strong_password_123"
    
    # Test with full security
    stego_secure = Steganography3D(
        method='vertex_perturbation',
        encryption=True,
        error_correction=True
    )
    
    print("With encryption + error correction:")
    stego_secure.embed_message("secure_mesh.obj", message, password, "secure_stego.obj")
    extracted = stego_secure.extract_message("secure_stego.obj", password, "secure_mesh.obj")
    print(f"  ✓ Success: {extracted == message}")
    
    # Test wrong password
    try:
        wrong_extract = stego_secure.extract_message("secure_stego.obj", "wrong_password", "secure_mesh.obj")
        print(f"  ✗ Wrong password should fail!")
    except:
        print(f"  ✓ Wrong password correctly rejected")
    
    # Test without security
    stego_basic = Steganography3D(
        method='vertex_perturbation',
        encryption=False,
        error_correction=False
    )
    
    print("Without encryption/error correction:")
    stego_basic.embed_message("secure_mesh.obj", message, password, "basic_stego.obj")
    extracted_basic = stego_basic.extract_message("basic_stego.obj", password, "secure_mesh.obj")
    print(f"  ✓ Success: {extracted_basic == message}")
    
    print()


def example_4_capacity_analysis():
    """Example 4: Analyze embedding capacity."""
    print("Example 4: Capacity Analysis")
    print("-" * 30)
    
    # Create meshes of different sizes
    meshes = {
        "Small (Tetrahedron)": trimesh.creation.tetrahedron(),
        "Medium (Icosphere)": trimesh.creation.icosphere(subdivisions=2),
        "Large (Icosphere)": trimesh.creation.icosphere(subdivisions=3),
    }
    
    method = 'vertex_perturbation'
    stego = Steganography3D(method=method)
    
    for name, mesh in meshes.items():
        filename = f"capacity_{name.split()[0].lower()}.obj"
        save_mesh(mesh, filename)
        
        capacity = stego.get_capacity(filename)
        
        print(f"{name}:")
        print(f"  Vertices: {len(mesh.vertices)}")
        print(f"  Capacity: {capacity['effective_capacity_bytes']} bytes")
        print(f"  Max chars: ~{capacity['max_message_chars']}")
    
    print()


def example_5_robustness_testing():
    """Example 5: Simple robustness test."""
    print("Example 5: Robustness Testing")
    print("-" * 30)
    
    # Create test mesh
    mesh = trimesh.creation.icosphere(subdivisions=2)
    save_mesh(mesh, "robust_mesh.obj")
    
    # Embed message
    stego = Steganography3D(method='vertex_perturbation')
    message = "Robust message"
    password = "test_password"
    
    stego.embed_message("robust_mesh.obj", message, password, "robust_stego.obj")
    print(f"Embedded: '{message}'")
    
    # Test basic extraction
    extracted = stego.extract_message("robust_stego.obj", password, "robust_mesh.obj")
    print(f"Normal extraction: {'✓' if extracted == message else '✗'}")
    
    # Test with slight noise (manually)
    import numpy as np
    from utils import load_mesh, save_mesh
    
    stego_mesh = load_mesh("robust_stego.obj")
    
    # Add small noise
    noise = np.random.normal(0, 0.0001, stego_mesh.vertices.shape)
    noisy_mesh = stego_mesh.copy()
    noisy_mesh.vertices += noise
    save_mesh(noisy_mesh, "noisy_stego.obj")
    
    # Try extraction from noisy mesh
    try:
        noisy_extracted = stego.extract_message("noisy_stego.obj", password, "robust_mesh.obj")
        success = noisy_extracted == message
        print(f"Noisy extraction: {'✓' if success else '✗'}")
    except Exception as e:
        print(f"Noisy extraction: ✗ (failed)")
    
    print()


if __name__ == "__main__":
    print("🔒 3D Steganography System - Basic Examples")
    print("=" * 50)
    
    try:
        example_1_basic_embedding()
        example_2_different_methods() 
        example_3_security_features()
        example_4_capacity_analysis()
        example_5_robustness_testing()
        
        print("All examples completed!")
        print("\nGenerated files:")
        print("  - test_mesh.obj, stego_mesh.obj")
        print("  - test_mesh2.obj, stego_*.obj") 
        print("  - secure_mesh.obj, secure_stego.obj, basic_stego.obj")
        print("  - capacity_*.obj")
        print("  - robust_mesh.obj, robust_stego.obj, noisy_stego.obj")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()