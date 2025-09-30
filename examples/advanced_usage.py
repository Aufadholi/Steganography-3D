"""
Advanced examples demonstrating specialized features.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import trimesh
from steganography import Steganography3D
from utils import save_mesh, load_mesh
from evaluation import SteganographyEvaluator, RobustnessTester
from methods import VertexPerturbationEmbedder, SpectralQIMEmbedder, AttributeEmbedder


def advanced_example_1_custom_parameters():
    """Example 1: Custom method parameters."""
    print("Advanced Example 1: Custom Parameters")
    print("-" * 40)
    
    # Create test mesh
    mesh = trimesh.creation.icosphere(subdivisions=3)
    save_mesh(mesh, "custom_mesh.obj")
    
    # Custom vertex perturbation with specific parameters
    custom_stego = Steganography3D(
        method='vertex_perturbation',
        base_displacement=0.0005,  # Smaller displacement
        curvature_threshold=0.2,   # Stricter curvature selection
        adaptive=True              # Use adaptive QIM
    )
    
    message = "Custom parameters test message"
    password = "custom_pass"
    
    # Check capacity with custom parameters
    capacity = custom_stego.get_capacity("custom_mesh.obj")
    print(f"Custom capacity: {capacity['effective_capacity_bytes']} bytes")
    
    # Embed and extract
    custom_stego.embed_message("custom_mesh.obj", message, password, "custom_stego.obj")
    extracted = custom_stego.extract_message("custom_stego.obj", password, "custom_mesh.obj")
    
    print(f"Custom method success: {extracted == message}")
    
    # Compare with default parameters
    default_stego = Steganography3D(method='vertex_perturbation')
    default_capacity = default_stego.get_capacity("custom_mesh.obj")
    print(f"Default capacity: {default_capacity['effective_capacity_bytes']} bytes")
    
    print()


def advanced_example_2_detailed_evaluation():
    """Example 2: Detailed quality evaluation."""
    print("Advanced Example 2: Detailed Evaluation")
    print("-" * 40)
    
    # Create test mesh
    mesh = trimesh.creation.torus(major_radius=2, minor_radius=0.5)
    mesh = mesh.subdivide()
    save_mesh(mesh, "eval_mesh.obj")
    
    # Embed with different methods
    message = "Evaluation test message for quality analysis"
    password = "eval_password"
    
    methods = ['vertex_perturbation', 'spectral_qim']
    evaluations = {}
    
    for method in methods:
        print(f"\nEvaluating {method}:")
        
        stego = Steganography3D(method=method)
        output_file = f"eval_{method}.obj"
        
        # Embed
        stego.embed_message("eval_mesh.obj", message, password, output_file)
        
        # Extract
        extracted = stego.extract_message(output_file, password, "eval_mesh.obj")
        
        # Detailed evaluation
        evaluation = stego.evaluate_embedding("eval_mesh.obj", output_file, message, extracted)
        evaluations[method] = evaluation
        
        # Print key metrics
        if 'geometric' in evaluation:
            geo = evaluation['geometric']
            print(f"  Max distortion: {geo.get('relative_max_vertex_distance', 0):.6f}")
            print(f"  Distortion level: {geo.get('distortion_level', 'unknown')}")
        
        if 'data_fidelity' in evaluation:
            fid = evaluation['data_fidelity']
            print(f"  Bit error rate: {fid.get('bit_error_rate', 1):.6f}")
            print(f"  Quality: {fid.get('quality', 'unknown')}")
        
        if 'overall_quality' in evaluation:
            overall = evaluation['overall_quality']
            print(f"  Overall score: {overall['score']:.3f}")
    
    # Compare methods
    print(f"\nMethod Comparison:")
    for method, eval_data in evaluations.items():
        if 'overall_quality' in eval_data:
            score = eval_data['overall_quality']['score']
            print(f"  {method}: {score:.3f}")
    
    print()


def advanced_example_3_robustness_analysis():
    """Example 3: Comprehensive robustness analysis."""
    print("Advanced Example 3: Robustness Analysis")
    print("-" * 40)
    
    # Create test mesh
    mesh = trimesh.creation.icosphere(subdivisions=2)
    save_mesh(mesh, "robust_test_mesh.obj")
    
    # Embed message
    stego = Steganography3D(method='vertex_perturbation')
    message = "Robustness test message"
    password = "robust_password"
    
    stego.embed_message("robust_test_mesh.obj", message, password, "robust_test_stego.obj")
    
    # Custom robustness testing
    from evaluation.robustness_tests import RobustnessTests, RobustnessTester
    
    original_mesh = load_mesh("robust_test_mesh.obj")
    stego_mesh = load_mesh("robust_test_stego.obj")
    
    tests = RobustnessTests()
    
    print("Testing individual attacks:")
    
    # Test noise resistance
    for noise_level in [0.0001, 0.0005, 0.001]:
        noisy_mesh = tests.apply_noise(stego_mesh, noise_level)
        
        try:
            extracted = stego.extract_message(noisy_mesh, password, original_mesh, len(message)*8)
            success = extracted == message
            print(f"  Noise {noise_level:.4f}: {'✓' if success else '✗'}")
        except:
            print(f"  Noise {noise_level:.4f}: ✗")
    
    # Test rotation resistance  
    for angle in [5, 10, 15, 30]:
        rotated_mesh = tests.apply_rotation(stego_mesh, np.array([angle, 0, 0]))
        
        try:
            extracted = stego.extract_message(rotated_mesh, password, original_mesh, len(message)*8)
            success = extracted == message
            print(f"  Rotation {angle}°: {'✓' if success else '✗'}")
        except:
            print(f"  Rotation {angle}°: ✗")
    
    # Test scaling resistance
    for scale in [0.9, 0.95, 1.05, 1.1]:
        scaled_mesh = tests.apply_uniform_scaling(stego_mesh, scale)
        
        try:
            extracted = stego.extract_message(scaled_mesh, password, original_mesh, len(message)*8)
            success = extracted == message
            print(f"  Scale {scale}: {'✓' if success else '✗'}")
        except:
            print(f"  Scale {scale}: ✗")
    
    print()


def advanced_example_4_large_message():
    """Example 4: Embedding large messages."""
    print("Advanced Example 4: Large Message Embedding")
    print("-" * 40)
    
    # Create larger mesh for capacity
    mesh = trimesh.creation.icosphere(subdivisions=4)  # More vertices
    save_mesh(mesh, "large_mesh.obj")
    
    # Generate large message
    large_message = "This is a very long message that tests the capacity limits of the steganography system. " * 10
    password = "large_password"
    
    print(f"Large message length: {len(large_message)} characters")
    
    stego = Steganography3D(method='vertex_perturbation')
    
    # Check capacity
    capacity = stego.get_capacity("large_mesh.obj")
    print(f"Mesh capacity: {capacity['effective_capacity_bytes']} bytes")
    
    if len(large_message) > capacity['effective_capacity_bytes']:
        print("Message too large, truncating...")
        large_message = large_message[:capacity['effective_capacity_bytes']]
        print(f"Truncated to: {len(large_message)} characters")
    
    # Embed large message
    print("Embedding large message...")
    stego.embed_message("large_mesh.obj", large_message, password, "large_stego.obj")
    
    # Extract and verify
    print("Extracting large message...")
    extracted = stego.extract_message("large_stego.obj", password, "large_mesh.obj")
    
    success = extracted == large_message
    print(f"Large message success: {success}")
    
    if not success:
        print(f"  Expected length: {len(large_message)}")
        print(f"  Extracted length: {len(extracted)}")
        
        # Find first difference
        for i, (a, b) in enumerate(zip(large_message, extracted)):
            if a != b:
                print(f"  First difference at position {i}: '{a}' vs '{b}'")
                break
    
    print()


def advanced_example_5_method_comparison():
    """Example 5: Detailed method comparison."""
    print("Advanced Example 5: Method Comparison")
    print("-" * 40)
    
    # Create test mesh
    mesh = trimesh.creation.icosphere(subdivisions=3)
    save_mesh(mesh, "comparison_mesh.obj")
    
    message = "Method comparison test"
    password = "compare_password"
    
    methods = ['vertex_perturbation', 'spectral_qim', 'attribute_embedding']
    results = {}
    
    for method in methods:
        print(f"\nTesting {method}:")
        
        try:
            # Initialize with timing
            import time
            start_time = time.time()
            
            stego = Steganography3D(method=method)
            
            # Check capacity
            capacity = stego.get_capacity("comparison_mesh.obj")
            
            # Embed
            embed_start = time.time()
            output_file = f"compare_{method}.obj"
            stego.embed_message("comparison_mesh.obj", message, password, output_file)
            embed_time = time.time() - embed_start
            
            # Extract
            extract_start = time.time()
            extracted = stego.extract_message(output_file, password, "comparison_mesh.obj")
            extract_time = time.time() - extract_start
            
            # Evaluate
            evaluation = stego.evaluate_embedding("comparison_mesh.obj", output_file, message, extracted)
            
            total_time = time.time() - start_time
            
            results[method] = {
                'capacity': capacity['effective_capacity_bytes'],
                'embed_time': embed_time,
                'extract_time': extract_time,
                'total_time': total_time,
                'success': extracted == message,
                'evaluation': evaluation
            }
            
            print(f"  Capacity: {capacity['effective_capacity_bytes']} bytes")
            print(f"  Embed time: {embed_time:.3f}s")
            print(f"  Extract time: {extract_time:.3f}s") 
            print(f"  Success: {extracted == message}")
            
            if 'overall_quality' in evaluation:
                score = evaluation['overall_quality']['score']
                print(f"  Quality score: {score:.3f}")
            
        except Exception as e:
            print(f"  Error: {e}")
            results[method] = {'error': str(e)}
    
    # Summary table
    print(f"\nSummary:")
    print(f"{'Method':<20} {'Capacity':<10} {'Embed(s)':<10} {'Extract(s)':<12} {'Quality':<10}")
    print("-" * 70)
    
    for method, result in results.items():
        if 'error' not in result:
            capacity = result['capacity']
            embed_time = result['embed_time']
            extract_time = result['extract_time']
            
            quality = "N/A"
            if 'evaluation' in result and 'overall_quality' in result['evaluation']:
                quality = f"{result['evaluation']['overall_quality']['score']:.3f}"
            
            print(f"{method:<20} {capacity:<10} {embed_time:<10.3f} {extract_time:<12.3f} {quality:<10}")
        else:
            print(f"{method:<20} {'ERROR':<10} {result['error']}")
    
    print()


if __name__ == "__main__":
    print("🔒 3D Steganography System - Advanced Examples")
    print("=" * 60)
    
    try:
        advanced_example_1_custom_parameters()
        advanced_example_2_detailed_evaluation()
        advanced_example_3_robustness_analysis()
        advanced_example_4_large_message()
        advanced_example_5_method_comparison()
        
        print("All advanced examples completed!")
        
    except Exception as e:
        print(f"Error running advanced examples: {e}")
        import traceback
        traceback.print_exc()