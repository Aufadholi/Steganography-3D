"""
Evaluation metrics for 3D steganography.
Implements Hausdorff distance, Chamfer distance, and normal deviation metrics.
"""

import numpy as np
import trimesh
from scipy.spatial.distance import cdist
from typing import Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


class MeshMetrics:
    """Collection of mesh comparison metrics for steganography evaluation."""
    
    @staticmethod
    def hausdorff_distance(mesh1: trimesh.Trimesh, mesh2: trimesh.Trimesh,
                          sample_points: int = 1000) -> float:
        """
        Compute Hausdorff distance between two meshes.
        
        Args:
            mesh1: First mesh
            mesh2: Second mesh  
            sample_points: Number of points to sample for computation
            
        Returns:
            Hausdorff distance
        """
        # Sample points from mesh surfaces
        points1, _ = trimesh.sample.sample_surface(mesh1, sample_points)
        points2, _ = trimesh.sample.sample_surface(mesh2, sample_points)
        
        # Compute distances from points1 to mesh2
        distances1to2 = np.min(cdist(points1, points2), axis=1)
        
        # Compute distances from points2 to mesh1  
        distances2to1 = np.min(cdist(points2, points1), axis=1)
        
        # Hausdorff distance is the maximum of the minimum distances
        hausdorff_dist = max(np.max(distances1to2), np.max(distances2to1))
        
        return hausdorff_dist
    
    @staticmethod
    def chamfer_distance(mesh1: trimesh.Trimesh, mesh2: trimesh.Trimesh,
                        sample_points: int = 1000) -> float:
        """
        Compute Chamfer distance between two meshes.
        
        Args:
            mesh1: First mesh
            mesh2: Second mesh
            sample_points: Number of points to sample
            
        Returns:
            Chamfer distance (average of minimum distances)
        """
        # Sample points from mesh surfaces
        points1, _ = trimesh.sample.sample_surface(mesh1, sample_points)
        points2, _ = trimesh.sample.sample_surface(mesh2, sample_points)
        
        # Compute minimum distances
        distances1to2 = np.min(cdist(points1, points2), axis=1)
        distances2to1 = np.min(cdist(points2, points1), axis=1)
        
        # Chamfer distance is the average of minimum distances
        chamfer_dist = (np.mean(distances1to2) + np.mean(distances2to1)) / 2.0
        
        return chamfer_dist
    
    @staticmethod
    def vertex_distance_metrics(mesh1: trimesh.Trimesh, mesh2: trimesh.Trimesh) -> Dict[str, float]:
        """
        Compute vertex-based distance metrics (requires same topology).
        
        Args:
            mesh1: Original mesh
            mesh2: Modified mesh
            
        Returns:
            Dictionary with distance metrics
        """
        if len(mesh1.vertices) != len(mesh2.vertices):
            raise ValueError("Meshes must have same number of vertices")
        
        # Vertex distances
        vertex_distances = np.linalg.norm(mesh1.vertices - mesh2.vertices, axis=1)
        
        return {
            'max_vertex_distance': np.max(vertex_distances),
            'mean_vertex_distance': np.mean(vertex_distances),
            'rms_vertex_distance': np.sqrt(np.mean(vertex_distances**2)),
            'std_vertex_distance': np.std(vertex_distances)
        }
    
    @staticmethod
    def normal_deviation(mesh1: trimesh.Trimesh, mesh2: trimesh.Trimesh) -> Dict[str, float]:
        """
        Compute normal deviation between meshes.
        
        Args:
            mesh1: Original mesh
            mesh2: Modified mesh
            
        Returns:
            Dictionary with normal deviation metrics
        """
        from ..utils import MeshOperations
        
        # Compute vertex normals
        normals1 = MeshOperations.compute_vertex_normals(mesh1)
        normals2 = MeshOperations.compute_vertex_normals(mesh2)
        
        if len(normals1) != len(normals2):
            raise ValueError("Meshes must have same number of vertices")
        
        # Compute angular differences
        dot_products = np.sum(normals1 * normals2, axis=1)
        # Clamp to valid range for arccos
        dot_products = np.clip(dot_products, -1.0, 1.0)
        angular_differences = np.arccos(np.abs(dot_products))  # Use abs for undirected
        
        # Convert to degrees
        angular_differences_deg = np.degrees(angular_differences)
        
        return {
            'max_normal_deviation_deg': np.max(angular_differences_deg),
            'mean_normal_deviation_deg': np.mean(angular_differences_deg),
            'rms_normal_deviation_deg': np.sqrt(np.mean(angular_differences_deg**2))
        }
    
    @staticmethod
    def geometric_quality_metrics(mesh: trimesh.Trimesh) -> Dict[str, float]:
        """
        Compute geometric quality metrics for a mesh.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Dictionary with quality metrics
        """
        # Face areas
        face_areas = mesh.area_faces
        
        # Edge lengths
        edges = mesh.edges_unique
        edge_vectors = mesh.vertices[edges[:, 1]] - mesh.vertices[edges[:, 0]]
        edge_lengths = np.linalg.norm(edge_vectors, axis=1)
        
        # Aspect ratios (rough approximation)
        face_perimeters = []
        for face in mesh.faces:
            vertices = mesh.vertices[face]
            perimeter = (np.linalg.norm(vertices[1] - vertices[0]) +
                        np.linalg.norm(vertices[2] - vertices[1]) +
                        np.linalg.norm(vertices[0] - vertices[2]))
            face_perimeters.append(perimeter)
        
        face_perimeters = np.array(face_perimeters)
        aspect_ratios = face_perimeters**2 / (face_areas + 1e-8)
        
        return {
            'min_face_area': np.min(face_areas),
            'max_face_area': np.max(face_areas),
            'mean_face_area': np.mean(face_areas),
            'min_edge_length': np.min(edge_lengths),
            'max_edge_length': np.max(edge_lengths),
            'mean_edge_length': np.mean(edge_lengths),
            'max_aspect_ratio': np.max(aspect_ratios),
            'mean_aspect_ratio': np.mean(aspect_ratios)
        }
    
    @staticmethod
    def relative_metrics(mesh1: trimesh.Trimesh, mesh2: trimesh.Trimesh) -> Dict[str, float]:
        """
        Compute relative distortion metrics.
        
        Args:
            mesh1: Original mesh
            mesh2: Modified mesh
            
        Returns:
            Dictionary with relative metrics
        """
        # Bounding box diagonal for normalization
        bbox1 = mesh1.bounding_box.extents
        bbox_diagonal1 = np.linalg.norm(bbox1)
        
        # Vertex distance metrics
        vertex_metrics = MeshMetrics.vertex_distance_metrics(mesh1, mesh2)
        
        # Hausdorff and Chamfer distances
        hausdorff = MeshMetrics.hausdorff_distance(mesh1, mesh2)
        chamfer = MeshMetrics.chamfer_distance(mesh1, mesh2)
        
        # Normal deviation
        normal_metrics = MeshMetrics.normal_deviation(mesh1, mesh2)
        
        # Combine all metrics
        metrics = {
            'relative_max_vertex_distance': vertex_metrics['max_vertex_distance'] / bbox_diagonal1,
            'relative_mean_vertex_distance': vertex_metrics['mean_vertex_distance'] / bbox_diagonal1,
            'relative_hausdorff_distance': hausdorff / bbox_diagonal1,
            'relative_chamfer_distance': chamfer / bbox_diagonal1,
            'absolute_hausdorff_distance': hausdorff,
            'absolute_chamfer_distance': chamfer
        }
        
        # Add normal deviation metrics
        metrics.update(normal_metrics)
        
        return metrics


class SteganographyEvaluator:
    """Comprehensive evaluator for steganography methods."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.metrics = MeshMetrics()
    
    def evaluate_embedding(self, original_mesh: trimesh.Trimesh,
                          stego_mesh: trimesh.Trimesh,
                          extracted_bits: np.ndarray,
                          original_bits: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive evaluation of steganography embedding.
        
        Args:
            original_mesh: Original mesh
            stego_mesh: Mesh with embedded data
            extracted_bits: Extracted bit sequence
            original_bits: Original bit sequence
            
        Returns:
            Dictionary with comprehensive evaluation metrics
        """
        logger.info("Performing comprehensive steganography evaluation")
        
        evaluation = {}
        
        # Geometric distortion metrics
        try:
            geometric_metrics = self.metrics.relative_metrics(original_mesh, stego_mesh)
            evaluation['geometric'] = geometric_metrics
            
            # Quality assessment
            if geometric_metrics['relative_max_vertex_distance'] < 1e-3:
                evaluation['geometric']['distortion_level'] = 'excellent'
            elif geometric_metrics['relative_max_vertex_distance'] < 5e-3:
                evaluation['geometric']['distortion_level'] = 'good'
            elif geometric_metrics['relative_max_vertex_distance'] < 1e-2:
                evaluation['geometric']['distortion_level'] = 'acceptable'
            else:
                evaluation['geometric']['distortion_level'] = 'poor'
                
        except Exception as e:
            logger.error(f"Geometric evaluation failed: {e}")
            evaluation['geometric'] = {'error': str(e)}
        
        # Data fidelity metrics
        if len(extracted_bits) == len(original_bits):
            bit_errors = np.sum(extracted_bits != original_bits)
            ber = bit_errors / len(original_bits)
            
            evaluation['data_fidelity'] = {
                'bit_error_rate': ber,
                'total_bits': len(original_bits),
                'error_bits': int(bit_errors),
                'accuracy': 1 - ber
            }
            
            # Quality assessment
            if ber == 0:
                evaluation['data_fidelity']['quality'] = 'perfect'
            elif ber < 0.01:
                evaluation['data_fidelity']['quality'] = 'excellent'
            elif ber < 0.05:
                evaluation['data_fidelity']['quality'] = 'good'
            elif ber < 0.1:
                evaluation['data_fidelity']['quality'] = 'acceptable'
            else:
                evaluation['data_fidelity']['quality'] = 'poor'
        else:
            evaluation['data_fidelity'] = {
                'error': 'Length mismatch',
                'extracted_length': len(extracted_bits),
                'original_length': len(original_bits)
            }
        
        # Capacity metrics
        evaluation['capacity'] = {
            'mesh_vertices': len(original_mesh.vertices),
            'mesh_faces': len(original_mesh.faces),
            'embedded_bits': len(original_bits),
            'bits_per_vertex': len(original_bits) / len(original_mesh.vertices),
            'bits_per_face': len(original_bits) / len(original_mesh.faces)
        }
        
        # Overall quality score
        geometric_score = 1.0
        if 'geometric' in evaluation and 'relative_max_vertex_distance' in evaluation['geometric']:
            # Exponential penalty for distortion
            distortion = evaluation['geometric']['relative_max_vertex_distance']
            geometric_score = np.exp(-1000 * distortion)
        
        fidelity_score = 1.0
        if 'data_fidelity' in evaluation and 'accuracy' in evaluation['data_fidelity']:
            fidelity_score = evaluation['data_fidelity']['accuracy']
        
        overall_score = (geometric_score + fidelity_score) / 2.0
        evaluation['overall_quality'] = {
            'score': overall_score,
            'geometric_score': geometric_score,
            'fidelity_score': fidelity_score
        }
        
        logger.info(f"Evaluation completed. Overall score: {overall_score:.3f}")
        
        return evaluation
    
    def print_evaluation_report(self, evaluation: Dict[str, Any]) -> None:
        """
        Print formatted evaluation report.
        
        Args:
            evaluation: Evaluation results from evaluate_embedding
        """
        print("\n" + "="*60)
        print("3D STEGANOGRAPHY EVALUATION REPORT")
        print("="*60)
        
        # Overall quality
        if 'overall_quality' in evaluation:
            overall = evaluation['overall_quality']
            print(f"\nOVERALL QUALITY SCORE: {overall['score']:.3f}")
            print(f"├─ Geometric Score: {overall['geometric_score']:.3f}")
            print(f"└─ Fidelity Score:  {overall['fidelity_score']:.3f}")
        
        # Geometric metrics
        if 'geometric' in evaluation and 'error' not in evaluation['geometric']:
            geo = evaluation['geometric']
            print(f"\nGEOMETRIC DISTORTION:")
            print(f"├─ Distortion Level: {geo.get('distortion_level', 'unknown')}")
            print(f"├─ Max Vertex Distance: {geo.get('relative_max_vertex_distance', 0):.6f}")
            print(f"├─ Mean Vertex Distance: {geo.get('relative_mean_vertex_distance', 0):.6f}")
            print(f"├─ Hausdorff Distance: {geo.get('relative_hausdorff_distance', 0):.6f}")
            print(f"├─ Chamfer Distance: {geo.get('relative_chamfer_distance', 0):.6f}")
            print(f"└─ Max Normal Deviation: {geo.get('max_normal_deviation_deg', 0):.2f}°")
        
        # Data fidelity
        if 'data_fidelity' in evaluation and 'error' not in evaluation['data_fidelity']:
            fid = evaluation['data_fidelity']
            print(f"\nDATA FIDELITY:")
            print(f"├─ Quality: {fid.get('quality', 'unknown')}")
            print(f"├─ Bit Error Rate: {fid.get('bit_error_rate', 0):.6f}")
            print(f"├─ Accuracy: {fid.get('accuracy', 0):.3%}")
            print(f"├─ Total Bits: {fid.get('total_bits', 0)}")
            print(f"└─ Error Bits: {fid.get('error_bits', 0)}")
        
        # Capacity
        if 'capacity' in evaluation:
            cap = evaluation['capacity']
            print(f"\nCAPACITY ANALYSIS:")
            print(f"├─ Mesh Vertices: {cap.get('mesh_vertices', 0):,}")
            print(f"├─ Mesh Faces: {cap.get('mesh_faces', 0):,}")
            print(f"├─ Embedded Bits: {cap.get('embedded_bits', 0)}")
            print(f"├─ Bits/Vertex: {cap.get('bits_per_vertex', 0):.4f}")
            print(f"└─ Bits/Face: {cap.get('bits_per_face', 0):.4f}")
        
        print("\n" + "="*60)


def test_metrics():
    """Test mesh metrics computation."""
    print("Testing mesh metrics...")
    
    # Create original mesh
    original = trimesh.creation.icosphere(subdivisions=2)
    
    # Create slightly modified mesh
    modified = original.copy()
    noise = np.random.normal(0, 0.001, modified.vertices.shape)
    modified.vertices += noise
    
    print(f"Meshes: {len(original.vertices)} vertices each")
    
    # Test metrics
    metrics = MeshMetrics()
    
    # Vertex distance metrics
    vertex_metrics = metrics.vertex_distance_metrics(original, modified)
    print(f"\nVertex Metrics:")
    for key, value in vertex_metrics.items():
        print(f"  {key}: {value:.6f}")
    
    # Hausdorff distance
    hausdorff = metrics.hausdorff_distance(original, modified)
    print(f"\nHausdorff distance: {hausdorff:.6f}")
    
    # Chamfer distance
    chamfer = metrics.chamfer_distance(original, modified)
    print(f"Chamfer distance: {chamfer:.6f}")
    
    # Normal deviation
    normal_metrics = metrics.normal_deviation(original, modified)
    print(f"\nNormal Metrics:")
    for key, value in normal_metrics.items():
        print(f"  {key}: {value:.3f}")
    
    # Relative metrics
    relative_metrics = metrics.relative_metrics(original, modified)
    print(f"\nRelative Metrics:")
    for key, value in relative_metrics.items():
        print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    test_metrics()