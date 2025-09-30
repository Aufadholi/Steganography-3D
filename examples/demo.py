"""
Example usage of the 3D steganography system.
Demonstrates all three embedding methods with evaluation.
"""

import numpy as np
import trimesh
from pathlib import Path
import sys
import os

# Import the installed package
from src.steganography import Steganography3D, setup_logging
from src.evaluation import SteganographyEvaluator, RobustnessTester
from src.utils import save_mesh


def create_sample_mesh(output_path: str = "sample_mesh.obj") -> str:
    """Create a sample mesh for testing."""
    print("Creating sample mesh...")
    
    # Create an icosphere with enough detail for steganography
    mesh = trimesh.creation.icosphere(subdivisions=3)
    print(f"Created mesh with {len(mesh.vertices)} vertices and {len(mesh.faces)} faces")
    
    # Save mesh
    save_mesh(mesh, output_path)
    print(f"Sample mesh saved to: {output_path}")
    
    return output_path


def demo_method(method_name: str, mesh_path: str, message: str, password: str):
    """Demonstrate a single embedding method."""
    print(f"\n{'='*60}")
    print(f"DEMO: {method_name.upper().replace('_', ' ')} METHOD")
    print(f"{'='*60}")
    
    try:
        # Initialize steganography system
        stego = Steganography3D(
            method=method_name,
            encryption=True,
            error_correction=True
        )
        
        # Check capacity
        capacity_info = stego.get_capacity(mesh_path)
        print(f"Mesh capacity: {capacity_info['effective_capacity_bytes']} bytes")
        print(f"Message size: {len(message)} bytes")
        
        if len(message) > capacity_info['effective_capacity_bytes']:
            print(f"⚠️  Message too large, truncating...")
            message = message[:capacity_info['effective_capacity_bytes']]
        
        # Embed message
        print(f"Embedding message...")
        stego_path = f"stego_{method_name}.obj"
        stego.embed_message(mesh_path, message, password, stego_path)
        print(f"✓ Stego mesh saved to: {stego_path}")
        
        # Extract message
        print(f"Extracting message...")
        extracted_message = stego.extract_message(stego_path, password, mesh_path)
        print(f"✓ Extracted message: '{extracted_message[:50]}{'...' if len(extracted_message) > 50 else ''}'")
        
        # Check accuracy
        success = extracted_message == message
        print(f"✓ Extraction {'SUCCESS' if success else 'FAILED'}")
        
        if not success:
            print(f"  Original:  '{message}'")
            print(f"  Extracted: '{extracted_message}'")
        
        # Evaluate embedding quality
        print(f"\nEvaluating embedding quality...")
        evaluation = stego.evaluate_embedding(mesh_path, stego_path, message, extracted_message)
        
        evaluator = SteganographyEvaluator()
        evaluator.print_evaluation_report(evaluation)
        
        # Test robustness (subset of tests for demo)
        print(f"\nTesting robustness...")
        robustness_results = stego.test_robustness(
            stego_path, password, message, mesh_path,
            test_subset=['noise', 'rotation', 'uniform_scaling']
        )
        
        tester = RobustnessTester()
        tester.print_robustness_report(robustness_results)
        
        return {
            'method': method_name,
            'success': success,
            'evaluation': evaluation,
            'robustness': robustness_results
        }
        
    except Exception as e:
        print(f"❌ Error in {method_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return {'method': method_name, 'success': False, 'error': str(e)}


def run_comprehensive_demo():
    """Run comprehensive demonstration of all methods."""
    print("🔒 Advanced 3D Steganography System Demo")
    print("="*60)
    
    # Setup logging
    setup_logging('INFO')
    
    # Create sample mesh
    mesh_path = create_sample_mesh("demo_mesh.obj")
    
    # Test message
    message = ("This is a secret message embedded in a 3D mesh using advanced steganography techniques. "
              "The system uses encryption, error correction, and multiple embedding methods for security.")
    
    password = "demo_password_123"
    
    print(f"\nTest message: '{message}'")
    print(f"Message length: {len(message)} bytes")
    
    # Test all methods
    methods = ['vertex_perturbation', 'spectral_qim', 'attribute_embedding']
    results = []
    
    for method in methods:
        result = demo_method(method, mesh_path, message, password)
        results.append(result)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    for result in results:
        method = result['method']
        success = result.get('success', False)
        status = "✓ SUCCESS" if success else "❌ FAILED"
        print(f"{method.replace('_', ' ').title():20} {status}")
        
        if success and 'evaluation' in result:
            eval_data = result['evaluation']
            if 'overall_quality' in eval_data:
                score = eval_data['overall_quality']['score']
                print(f"{'':20} Quality Score: {score:.3f}")
    
    print(f"\nDemo completed! Check the generated files:")
    print(f"  - demo_mesh.obj (original mesh)")
    for method in methods:
        print(f"  - stego_{method}.obj (stego mesh)")


def quick_example():
    """Quick example for documentation."""
    print("Quick Example Usage")
    print("-" * 30)
    
    # Create simple mesh
    mesh = trimesh.creation.box(extents=[2, 2, 2])
    mesh = mesh.subdivide()  # Add more vertices
    save_mesh(mesh, "quick_mesh.obj")
    
    # Initialize system
    stego = Steganography3D(method='vertex_perturbation')
    
    # Embed message
    message = "Hello, secret world!"
    password = "my_password"
    
    print(f"Embedding: '{message}'")
    stego.embed_message("quick_mesh.obj", message, password, "quick_stego.obj")
    
    # Extract message
    extracted = stego.extract_message("quick_stego.obj", password, "quick_mesh.obj")
    print(f"Extracted: '{extracted}'")
    
    success = extracted == message
    print(f"Result: {'SUCCESS' if success else 'FAILED'}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        quick_example()
    else:
        run_comprehensive_demo()