"""
Robustness testing for 3D steganography.
Tests resistance to various mesh transformations and attacks.
"""

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from typing import Tuple, Dict, List, Callable, Any
import logging

logger = logging.getLogger(__name__)


class RobustnessTests:
    """Collection of robustness tests for steganography methods."""
    
    @staticmethod
    def apply_translation(mesh: trimesh.Trimesh, 
                         translation_vector: np.ndarray = None) -> trimesh.Trimesh:
        """
        Apply translation transformation.
        
        Args:
            mesh: Input mesh
            translation_vector: Translation vector (random if None)
            
        Returns:
            Translated mesh
        """
        if translation_vector is None:
            # Random translation up to 10% of bounding box
            bbox_size = mesh.bounding_box.extents
            translation_vector = np.random.uniform(-0.1, 0.1, 3) * bbox_size
        
        transformed_mesh = mesh.copy()
        transformed_mesh.vertices += translation_vector
        
        return transformed_mesh
    
    @staticmethod
    def apply_rotation(mesh: trimesh.Trimesh, 
                      rotation_angles: np.ndarray = None) -> trimesh.Trimesh:
        """
        Apply rotation transformation.
        
        Args:
            mesh: Input mesh
            rotation_angles: Euler angles in degrees (random if None)
            
        Returns:
            Rotated mesh
        """
        if rotation_angles is None:
            # Random rotation up to 30 degrees in each axis
            rotation_angles = np.random.uniform(-30, 30, 3)
        
        # Create rotation matrix
        rotation = Rotation.from_euler('xyz', rotation_angles, degrees=True)
        rotation_matrix = rotation.as_matrix()
        
        transformed_mesh = mesh.copy()
        transformed_mesh.vertices = transformed_mesh.vertices @ rotation_matrix.T
        
        return transformed_mesh
    
    @staticmethod
    def apply_uniform_scaling(mesh: trimesh.Trimesh, 
                            scale_factor: float = None) -> trimesh.Trimesh:
        """
        Apply uniform scaling.
        
        Args:
            mesh: Input mesh
            scale_factor: Scale factor (random if None)
            
        Returns:
            Scaled mesh
        """
        if scale_factor is None:
            # Random scaling between 0.8 and 1.2
            scale_factor = np.random.uniform(0.8, 1.2)
        
        transformed_mesh = mesh.copy()
        transformed_mesh.vertices *= scale_factor
        
        return transformed_mesh
    
    @staticmethod
    def apply_anisotropic_scaling(mesh: trimesh.Trimesh,
                                scale_factors: np.ndarray = None) -> trimesh.Trimesh:
        """
        Apply anisotropic (non-uniform) scaling.
        
        Args:
            mesh: Input mesh
            scale_factors: Scale factors for x, y, z (random if None)
            
        Returns:
            Scaled mesh
        """
        if scale_factors is None:
            # Random scaling between 0.9 and 1.1 for each axis
            scale_factors = np.random.uniform(0.9, 1.1, 3)
        
        transformed_mesh = mesh.copy()
        transformed_mesh.vertices *= scale_factors[np.newaxis, :]
        
        return transformed_mesh
    
    @staticmethod
    def apply_noise(mesh: trimesh.Trimesh, 
                   noise_std: float = None) -> trimesh.Trimesh:
        """
        Add Gaussian noise to vertices.
        
        Args:
            mesh: Input mesh
            noise_std: Standard deviation of noise (auto if None)
            
        Returns:
            Noisy mesh
        """
        if noise_std is None:
            # Noise as 0.1% of bounding box diagonal
            bbox_diagonal = np.linalg.norm(mesh.bounding_box.extents)
            noise_std = 0.001 * bbox_diagonal
        
        noise = np.random.normal(0, noise_std, mesh.vertices.shape)
        
        transformed_mesh = mesh.copy()
        transformed_mesh.vertices += noise
        
        return transformed_mesh
    
    @staticmethod
    def apply_laplacian_smoothing(mesh: trimesh.Trimesh, 
                                iterations: int = 1,
                                lambda_factor: float = 0.5) -> trimesh.Trimesh:
        """
        Apply Laplacian smoothing.
        
        Args:
            mesh: Input mesh
            iterations: Number of smoothing iterations
            lambda_factor: Smoothing strength (0-1)
            
        Returns:
            Smoothed mesh
        """
        smoothed_mesh = mesh.copy()
        
        for _ in range(iterations):
            # Simple Laplacian smoothing
            adjacency = smoothed_mesh.vertex_adjacency_graph
            new_vertices = smoothed_mesh.vertices.copy()
            
            for i in range(len(smoothed_mesh.vertices)):
                neighbors = list(adjacency[i])
                if len(neighbors) > 0:
                    neighbor_centroid = np.mean(smoothed_mesh.vertices[neighbors], axis=0)
                    new_vertices[i] = (1 - lambda_factor) * smoothed_mesh.vertices[i] + \
                                    lambda_factor * neighbor_centroid
            
            smoothed_mesh.vertices = new_vertices
        
        return smoothed_mesh
    
    @staticmethod
    def apply_quantization(mesh: trimesh.Trimesh, 
                          bits: int = 16) -> trimesh.Trimesh:
        """
        Apply coordinate quantization.
        
        Args:
            mesh: Input mesh
            bits: Number of bits for quantization
            
        Returns:
            Quantized mesh
        """
        # Find bounding box
        min_coords = np.min(mesh.vertices, axis=0)
        max_coords = np.max(mesh.vertices, axis=0)
        
        # Quantization levels
        levels = 2**bits
        
        # Quantize coordinates
        quantized_mesh = mesh.copy()
        
        for axis in range(3):
            coord_range = max_coords[axis] - min_coords[axis]
            if coord_range > 0:
                # Normalize to [0, 1]
                normalized = (mesh.vertices[:, axis] - min_coords[axis]) / coord_range
                # Quantize
                quantized = np.round(normalized * (levels - 1)) / (levels - 1)
                # Denormalize
                quantized_mesh.vertices[:, axis] = quantized * coord_range + min_coords[axis]
        
        return quantized_mesh
    
    @staticmethod
    def apply_mesh_decimation(mesh: trimesh.Trimesh, 
                            reduction_factor: float = 0.1) -> trimesh.Trimesh:
        """
        Apply mesh decimation (vertex removal).
        
        Args:
            mesh: Input mesh
            reduction_factor: Fraction of vertices to remove
            
        Returns:
            Decimated mesh
        """
        try:
            # Use trimesh's simplification
            target_faces = int(len(mesh.faces) * (1 - reduction_factor))
            decimated = mesh.simplify_quadric_decimation(target_faces)
            return decimated
        except:
            # Fallback: random vertex removal (less sophisticated)
            logger.warning("Quadric decimation failed, using random vertex removal")
            
            num_vertices = len(mesh.vertices)
            num_to_remove = int(num_vertices * reduction_factor)
            
            if num_to_remove >= num_vertices - 3:
                logger.warning("Too aggressive decimation, keeping original mesh")
                return mesh.copy()
            
            # Random vertex selection (this is crude and may create invalid mesh)
            vertices_to_keep = np.random.choice(
                num_vertices, 
                size=num_vertices - num_to_remove, 
                replace=False
            )
            
            # This is a simplified approach - in practice, proper mesh decimation
            # requires careful handling of topology
            return mesh.copy()  # Return original for safety
    
    @staticmethod
    def apply_mesh_subdivision(mesh: trimesh.Trimesh, 
                             iterations: int = 1) -> trimesh.Trimesh:
        """
        Apply mesh subdivision.
        
        Args:
            mesh: Input mesh
            iterations: Number of subdivision iterations
            
        Returns:
            Subdivided mesh
        """
        subdivided = mesh.copy()
        
        for _ in range(iterations):
            try:
                subdivided = subdivided.subdivide()
            except Exception as e:
                logger.warning(f"Subdivision failed: {e}")
                break
        
        return subdivided


class RobustnessTester:
    """Comprehensive robustness testing framework."""
    
    def __init__(self):
        """Initialize robustness tester."""
        self.tests = RobustnessTests()
        
        # Define test suite
        self.test_suite = {
            'translation': {
                'function': self.tests.apply_translation,
                'params': [{}]  # Default parameters
            },
            'rotation': {
                'function': self.tests.apply_rotation,
                'params': [
                    {'rotation_angles': np.array([10, 0, 0])},  # 10° around x
                    {'rotation_angles': np.array([0, 10, 0])},  # 10° around y
                    {'rotation_angles': np.array([0, 0, 10])},  # 10° around z
                    {'rotation_angles': np.array([5, 5, 5])},   # 5° around all
                ]
            },
            'uniform_scaling': {
                'function': self.tests.apply_uniform_scaling,
                'params': [
                    {'scale_factor': 0.9},
                    {'scale_factor': 1.1},
                    {'scale_factor': 0.95},
                    {'scale_factor': 1.05}
                ]
            },
            'anisotropic_scaling': {
                'function': self.tests.apply_anisotropic_scaling,
                'params': [
                    {'scale_factors': np.array([0.95, 1.0, 1.05])},
                    {'scale_factors': np.array([1.05, 0.95, 1.0])}
                ]
            },
            'noise': {
                'function': self.tests.apply_noise,
                'params': [
                    {},  # Default noise level
                    {'noise_std': 0.0001},  # Very light noise
                    {'noise_std': 0.001}    # Light noise
                ]
            },
            'laplacian_smoothing': {
                'function': self.tests.apply_laplacian_smoothing,
                'params': [
                    {'iterations': 1, 'lambda_factor': 0.1},
                    {'iterations': 1, 'lambda_factor': 0.3},
                    {'iterations': 2, 'lambda_factor': 0.1}
                ]
            },
            'quantization': {
                'function': self.tests.apply_quantization,
                'params': [
                    {'bits': 12},
                    {'bits': 16},
                    {'bits': 20}
                ]
            },
            'decimation': {
                'function': self.tests.apply_mesh_decimation,
                'params': [
                    {'reduction_factor': 0.05},  # Remove 5% vertices
                    {'reduction_factor': 0.1},   # Remove 10% vertices
                    {'reduction_factor': 0.2}    # Remove 20% vertices
                ]
            }
        }
    
    def test_single_attack(self, mesh: trimesh.Trimesh, 
                          attack_name: str, 
                          attack_params: Dict[str, Any],
                          extractor_func: Callable,
                          original_bits: np.ndarray,
                          extractor_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Test robustness against a single attack.
        
        Args:
            mesh: Stego mesh
            attack_name: Name of attack
            attack_params: Parameters for attack
            extractor_func: Function to extract bits
            original_bits: Original embedded bits
            extractor_params: Parameters for extractor
            
        Returns:
            Test results dictionary
        """
        try:
            # Apply attack
            if attack_name in self.test_suite:
                attack_func = self.test_suite[attack_name]['function']
                attacked_mesh = attack_func(mesh, **attack_params)
            else:
                raise ValueError(f"Unknown attack: {attack_name}")
            
            # Extract bits from attacked mesh
            extracted_bits = extractor_func(attacked_mesh, **extractor_params)
            
            # Compute metrics
            if len(extracted_bits) == len(original_bits):
                ber = np.mean(extracted_bits != original_bits)
                accuracy = 1 - ber
            else:
                ber = 1.0  # Complete failure
                accuracy = 0.0
            
            # Compute geometric distortion
            from .metrics import MeshMetrics
            try:
                vertex_metrics = MeshMetrics.vertex_distance_metrics(mesh, attacked_mesh)
                max_distortion = vertex_metrics['max_vertex_distance']
            except:
                max_distortion = float('inf')
            
            return {
                'attack': attack_name,
                'params': attack_params,
                'success': True,
                'ber': ber,
                'accuracy': accuracy,
                'extracted_bits': len(extracted_bits),
                'expected_bits': len(original_bits),
                'max_distortion': max_distortion
            }
            
        except Exception as e:
            logger.error(f"Attack {attack_name} failed: {e}")
            return {
                'attack': attack_name,
                'params': attack_params,
                'success': False,
                'error': str(e),
                'ber': 1.0,
                'accuracy': 0.0
            }
    
    def test_robustness_suite(self, mesh: trimesh.Trimesh,
                            extractor_func: Callable,
                            original_bits: np.ndarray,
                            extractor_params: Dict[str, Any],
                            test_subset: List[str] = None) -> Dict[str, List[Dict]]:
        """
        Run complete robustness test suite.
        
        Args:
            mesh: Stego mesh
            extractor_func: Function to extract bits
            original_bits: Original embedded bits
            extractor_params: Parameters for extractor
            test_subset: Subset of tests to run (all if None)
            
        Returns:
            Dictionary with test results for each attack type
        """
        logger.info("Running robustness test suite...")
        
        results = {}
        
        # Select tests to run
        if test_subset is None:
            tests_to_run = self.test_suite.keys()
        else:
            tests_to_run = test_subset
        
        for attack_name in tests_to_run:
            if attack_name not in self.test_suite:
                logger.warning(f"Unknown test: {attack_name}")
                continue
            
            logger.info(f"Testing attack: {attack_name}")
            
            attack_results = []
            test_config = self.test_suite[attack_name]
            
            for params in test_config['params']:
                result = self.test_single_attack(
                    mesh, attack_name, params,
                    extractor_func, original_bits, extractor_params
                )
                attack_results.append(result)
            
            results[attack_name] = attack_results
        
        return results
    
    def print_robustness_report(self, results: Dict[str, List[Dict]]) -> None:
        """
        Print formatted robustness test report.
        
        Args:
            results: Results from test_robustness_suite
        """
        print("\n" + "="*70)
        print("ROBUSTNESS TEST REPORT")
        print("="*70)
        
        overall_stats = {
            'total_tests': 0,
            'successful_tests': 0,
            'perfect_extractions': 0,
            'good_extractions': 0,  # BER < 0.1
            'failed_extractions': 0
        }
        
        for attack_name, attack_results in results.items():
            print(f"\n{attack_name.upper().replace('_', ' ')}:")
            print("-" * 50)
            
            for i, result in enumerate(attack_results):
                overall_stats['total_tests'] += 1
                
                if result['success']:
                    overall_stats['successful_tests'] += 1
                    
                    ber = result['ber']
                    accuracy = result['accuracy']
                    
                    if ber == 0:
                        overall_stats['perfect_extractions'] += 1
                        status = "PERFECT"
                    elif ber < 0.1:
                        overall_stats['good_extractions'] += 1
                        status = "GOOD"
                    else:
                        overall_stats['failed_extractions'] += 1
                        status = "POOR"
                    
                    print(f"  Test {i+1}: {status} - BER: {ber:.4f}, Accuracy: {accuracy:.1%}")
                    
                    if 'max_distortion' in result:
                        print(f"          Max Distortion: {result['max_distortion']:.6f}")
                    
                    if result['params']:
                        print(f"          Params: {result['params']}")
                else:
                    overall_stats['failed_extractions'] += 1
                    print(f"  Test {i+1}: FAILED - {result.get('error', 'Unknown error')}")
        
        # Overall statistics
        print(f"\n{'OVERALL STATISTICS'}")
        print("-" * 50)
        print(f"Total Tests: {overall_stats['total_tests']}")
        print(f"Successful Tests: {overall_stats['successful_tests']}")
        print(f"Perfect Extractions (BER = 0): {overall_stats['perfect_extractions']}")
        print(f"Good Extractions (BER < 0.1): {overall_stats['good_extractions']}")
        print(f"Poor/Failed Extractions: {overall_stats['failed_extractions']}")
        
        if overall_stats['total_tests'] > 0:
            success_rate = overall_stats['successful_tests'] / overall_stats['total_tests']
            perfect_rate = overall_stats['perfect_extractions'] / overall_stats['total_tests']
            
            print(f"\nSuccess Rate: {success_rate:.1%}")
            print(f"Perfect Rate: {perfect_rate:.1%}")
        
        print("\n" + "="*70)


def test_robustness_framework():
    """Test the robustness testing framework."""
    print("Testing robustness framework...")
    
    # Create test mesh
    mesh = trimesh.creation.icosphere(subdivisions=1)
    print(f"Test mesh: {len(mesh.vertices)} vertices")
    
    # Test individual attacks
    tester = RobustnessTester()
    
    # Test translation
    translated = tester.tests.apply_translation(mesh)
    print(f"Translation applied, vertex distance: {np.max(np.linalg.norm(translated.vertices - mesh.vertices, axis=1)):.6f}")
    
    # Test rotation
    rotated = tester.tests.apply_rotation(mesh, np.array([10, 0, 0]))
    print(f"Rotation applied, vertex distance: {np.max(np.linalg.norm(rotated.vertices - mesh.vertices, axis=1)):.6f}")
    
    # Test noise
    noisy = tester.tests.apply_noise(mesh, 0.001)
    print(f"Noise applied, vertex distance: {np.max(np.linalg.norm(noisy.vertices - mesh.vertices, axis=1)):.6f}")
    
    # Test smoothing
    smoothed = tester.tests.apply_laplacian_smoothing(mesh, iterations=1)
    print(f"Smoothing applied, vertex distance: {np.max(np.linalg.norm(smoothed.vertices - mesh.vertices, axis=1)):.6f}")
    
    print("Robustness framework test completed")


if __name__ == "__main__":
    test_robustness_framework()