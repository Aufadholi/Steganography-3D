"""
Method A: Adaptive Vertex Perturbation (Spatial Domain)
Embeds data by perturbing vertices along their normals using QIM.
"""

import numpy as np
import trimesh
from typing import Tuple, Optional, List
import logging

from ..utils import MeshOperations, QIM, AdaptiveQIM
from ..security import SecureRandom

logger = logging.getLogger(__name__)


class VertexPerturbationEmbedder:
    """Adaptive vertex perturbation steganography method."""
    
    def __init__(self, 
                 base_displacement: float = 0.001,
                 curvature_threshold: float = 0.3,
                 density_threshold: float = 5,
                 adaptive: bool = True):
        """
        Initialize vertex perturbation embedder.
        
        Args:
            base_displacement: Base displacement as fraction of bounding box diagonal
            curvature_threshold: Maximum normalized curvature for vertex selection
            density_threshold: Minimum vertex density for selection
            adaptive: Whether to use adaptive QIM
        """
        self.base_displacement = base_displacement
        self.curvature_threshold = curvature_threshold
        self.density_threshold = density_threshold
        self.adaptive = adaptive
        
        # Will be set during embedding
        self.qim = None
        self.selected_vertices = None
        self.vertex_normals = None
        self.bbox_diagonal = None
        self.displacement_scale = None
    
    def _select_vertices(self, mesh: trimesh.Trimesh, 
                        capacity_needed: int,
                        rng: SecureRandom) -> np.ndarray:
        """
        Select vertices suitable for embedding based on geometric properties.
        
        Args:
            mesh: Input mesh
            capacity_needed: Number of vertices needed for embedding
            rng: Secure random number generator
            
        Returns:
            Array of selected vertex indices
        """
        logger.info("Selecting vertices for embedding...")
        
        # Get stable vertices based on curvature and density
        stable_vertices = MeshOperations.select_stable_vertices(
            mesh, 
            curvature_threshold=self.curvature_threshold,
            density_threshold=self.density_threshold
        )
        
        logger.info(f"Found {len(stable_vertices)} stable vertices")
        
        if len(stable_vertices) < capacity_needed:
            logger.warning(f"Insufficient stable vertices ({len(stable_vertices)} < {capacity_needed})")
            # Relax criteria
            stable_vertices = MeshOperations.select_stable_vertices(
                mesh,
                curvature_threshold=self.curvature_threshold * 2,
                density_threshold=max(1, self.density_threshold // 2)
            )
            
            if len(stable_vertices) < capacity_needed:
                logger.warning("Still insufficient vertices, using all available")
                stable_vertices = np.arange(len(mesh.vertices))
        
        # Randomly select from stable vertices
        if len(stable_vertices) > capacity_needed:
            selected_indices = rng.choice(stable_vertices.tolist())
            # Actually select multiple vertices
            selected = []
            available = stable_vertices.tolist()
            
            for _ in range(capacity_needed):
                if not available:
                    break
                idx = rng.choice(available)
                selected.append(idx)
                available.remove(idx)
            
            selected_vertices = np.array(selected)
        else:
            selected_vertices = stable_vertices
        
        logger.info(f"Selected {len(selected_vertices)} vertices for embedding")
        return selected_vertices
    
    def _compute_sensitivity_scores(self, mesh: trimesh.Trimesh, 
                                  vertex_indices: np.ndarray) -> np.ndarray:
        """
        Compute sensitivity scores for adaptive embedding.
        
        Args:
            mesh: Input mesh
            vertex_indices: Selected vertex indices
            
        Returns:
            Sensitivity scores (0-1, higher = more sensitive)
        """
        # Compute curvature and density for selected vertices
        curvatures = MeshOperations.compute_vertex_curvature(mesh)
        densities = MeshOperations.compute_vertex_density(mesh)
        
        # Normalize to [0, 1]
        if np.max(curvatures) > 0:
            norm_curvatures = curvatures / np.max(curvatures)
        else:
            norm_curvatures = np.zeros_like(curvatures)
        
        if np.max(densities) > 0:
            norm_densities = densities / np.max(densities)
        else:
            norm_densities = np.zeros_like(densities)
        
        # Sensitivity = weighted combination of curvature and inverse density
        sensitivity = 0.7 * norm_curvatures + 0.3 * (1 - norm_densities)
        
        return sensitivity[vertex_indices]
    
    def embed(self, mesh: trimesh.Trimesh, data_bits: np.ndarray, 
              password: str) -> trimesh.Trimesh:
        """
        Embed data bits into mesh using vertex perturbation.
        
        Args:
            mesh: Original mesh
            data_bits: Binary data to embed
            password: Password for secure embedding
            
        Returns:
            Stego mesh with embedded data
        """
        if len(data_bits) == 0:
            logger.warning("No data to embed")
            return mesh.copy()
        
        logger.info(f"Embedding {len(data_bits)} bits using vertex perturbation")
        
        # Initialize secure random with password-derived seed
        password_hash = password.encode('utf-8')
        rng = SecureRandom(password_hash[:16])
        
        # Select vertices for embedding
        self.selected_vertices = self._select_vertices(mesh, len(data_bits), rng)
        
        if len(self.selected_vertices) < len(data_bits):
            raise ValueError(f"Insufficient vertices for embedding {len(data_bits)} bits")
        
        # Compute displacement scale
        bbox_info = MeshOperations.get_bounding_box_info(mesh)
        self.bbox_diagonal = bbox_info['diagonal']
        self.displacement_scale = self.base_displacement * self.bbox_diagonal
        
        logger.info(f"Displacement scale: {self.displacement_scale}")
        
        # Compute vertex normals
        self.vertex_normals = MeshOperations.compute_vertex_normals(mesh)
        
        # Initialize QIM
        if self.adaptive:
            self.qim = AdaptiveQIM(base_delta=self.displacement_scale)
            sensitivity_scores = self._compute_sensitivity_scores(mesh, self.selected_vertices)
        else:
            delta = QIM.auto_compute_delta(
                mesh.vertices[self.selected_vertices, 0],  # Use x-coordinates for delta estimation
                target_distortion=self.base_displacement
            )
            self.qim = QIM(delta=delta)
        
        # Create modified mesh
        stego_mesh = mesh.copy()
        
        # Generate random offsets for each vertex (security)
        key_offsets = np.array([
            rng.random_float() * self.displacement_scale * 0.1 
            for _ in range(len(self.selected_vertices))
        ])
        
        # Embed bits
        for i, vertex_idx in enumerate(self.selected_vertices):
            if i >= len(data_bits):
                break
            
            bit = data_bits[i]
            normal = self.vertex_normals[vertex_idx]
            original_pos = mesh.vertices[vertex_idx]
            
            # Project current position onto normal direction
            # (for extraction, we need a reference projection)
            reference_point = mesh.bounding_box.centroid
            relative_pos = original_pos - reference_point
            normal_projection = np.dot(relative_pos, normal)
            
            # Embed bit using QIM
            if self.adaptive:
                sensitivity = sensitivity_scores[i]
                modified_projection = self.qim.embed_bit_adaptive(
                    normal_projection, bit, sensitivity, key_offsets[i]
                )
            else:
                modified_projection = self.qim.embed_bit(
                    normal_projection, bit, key_offsets[i]
                )
            
            # Compute displacement
            displacement = (modified_projection - normal_projection) * normal
            
            # Apply displacement
            stego_mesh.vertices[vertex_idx] = original_pos + displacement
        
        logger.info("Vertex perturbation embedding completed")
        return stego_mesh
    
    def extract(self, stego_mesh: trimesh.Trimesh, original_mesh: trimesh.Trimesh,
                password: str, num_bits: int) -> np.ndarray:
        """
        Extract embedded data from stego mesh.
        
        Args:
            stego_mesh: Mesh with embedded data
            original_mesh: Original mesh (for blind extraction, can be None)
            password: Password used for embedding
            num_bits: Number of bits to extract
            
        Returns:
            Extracted data bits
        """
        logger.info(f"Extracting {num_bits} bits using vertex perturbation")
        
        # Initialize same random generator
        password_hash = password.encode('utf-8')
        rng = SecureRandom(password_hash[:16])
        
        # Determine reference mesh for vertex selection
        if original_mesh is not None:
            reference_mesh = original_mesh
            self.vertex_normals = MeshOperations.compute_vertex_normals(original_mesh)
            logger.info("Using original mesh for extraction")
        else:
            # Blind extraction - use stego mesh
            reference_mesh = stego_mesh
            self.vertex_normals = MeshOperations.compute_vertex_normals(stego_mesh)
            logger.info("Performing blind extraction (no original mesh)")
        
        # Select same vertices as during embedding
        self.selected_vertices = self._select_vertices(reference_mesh, num_bits, rng)
        
        if len(self.selected_vertices) < num_bits:
            logger.warning(f"Insufficient vertices for extraction ({len(self.selected_vertices)} < {num_bits})")
            num_bits = len(self.selected_vertices)
        
        # Compute same parameters as embedding
        bbox_info = MeshOperations.get_bounding_box_info(reference_mesh)
        self.bbox_diagonal = bbox_info['diagonal']
        self.displacement_scale = self.base_displacement * self.bbox_diagonal
        
        # Initialize same QIM
        if self.adaptive:
            self.qim = AdaptiveQIM(base_delta=self.displacement_scale)
            sensitivity_scores = self._compute_sensitivity_scores(reference_mesh, self.selected_vertices)
        else:
            delta = QIM.auto_compute_delta(
                reference_mesh.vertices[self.selected_vertices, 0],
                target_distortion=self.base_displacement
            )
            self.qim = QIM(delta=delta)
        
        # Generate same random offsets
        key_offsets = np.array([
            rng.random_float() * self.displacement_scale * 0.1 
            for _ in range(len(self.selected_vertices))
        ])
        
        # Extract bits
        extracted_bits = np.zeros(num_bits, dtype=int)
        reference_point = reference_mesh.bounding_box.centroid
        
        for i, vertex_idx in enumerate(self.selected_vertices):
            if i >= num_bits:
                break
            
            normal = self.vertex_normals[vertex_idx]
            stego_pos = stego_mesh.vertices[vertex_idx]
            
            # Project position onto normal direction
            relative_pos = stego_pos - reference_point
            normal_projection = np.dot(relative_pos, normal)
            
            # Extract bit using QIM
            if self.adaptive:
                sensitivity = sensitivity_scores[i]
                bit = self.qim.extract_bit_adaptive(
                    normal_projection, sensitivity, key_offsets[i]
                )
            else:
                bit = self.qim.extract_bit(normal_projection, key_offsets[i])
            
            extracted_bits[i] = bit
        
        logger.info("Vertex perturbation extraction completed")
        return extracted_bits
    
    def get_capacity(self, mesh: trimesh.Trimesh) -> int:
        """
        Estimate embedding capacity for given mesh.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Maximum number of bits that can be embedded
        """
        stable_vertices = MeshOperations.select_stable_vertices(
            mesh,
            curvature_threshold=self.curvature_threshold,
            density_threshold=self.density_threshold
        )
        
        return len(stable_vertices)
    
    def get_distortion_estimate(self, mesh: trimesh.Trimesh, num_bits: int) -> float:
        """
        Estimate distortion for embedding given number of bits.
        
        Args:
            mesh: Input mesh
            num_bits: Number of bits to embed
            
        Returns:
            Expected maximum distortion (as fraction of bounding box diagonal)
        """
        return self.base_displacement * np.sqrt(num_bits / len(mesh.vertices))


def test_vertex_perturbation():
    """Test vertex perturbation embedding."""
    print("Testing vertex perturbation embedding...")
    
    # Create simple test mesh (cube)
    mesh = trimesh.creation.box(extents=[2, 2, 2])
    mesh = mesh.subdivide()  # Add more vertices
    
    print(f"Test mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    
    # Initialize embedder
    embedder = VertexPerturbationEmbedder(
        base_displacement=0.001,
        adaptive=True
    )
    
    # Test data
    test_bits = np.array([1, 0, 1, 1, 0, 0, 1, 0] * 5)  # 40 bits
    password = "test_password"
    
    print(f"Embedding {len(test_bits)} bits")
    
    # Check capacity
    capacity = embedder.get_capacity(mesh)
    print(f"Estimated capacity: {capacity} bits")
    
    if len(test_bits) > capacity:
        print(f"Reducing test bits to {capacity}")
        test_bits = test_bits[:capacity]
    
    # Embed
    try:
        stego_mesh = embedder.embed(mesh, test_bits, password)
        print("Embedding successful")
        
        # Compute distortion
        vertex_distances = np.linalg.norm(
            stego_mesh.vertices - mesh.vertices, axis=1
        )
        max_distortion = np.max(vertex_distances)
        avg_distortion = np.mean(vertex_distances)
        
        print(f"Max distortion: {max_distortion:.6f}")
        print(f"Average distortion: {avg_distortion:.6f}")
        print(f"Relative to bbox diagonal: {max_distortion / embedder.bbox_diagonal:.6f}")
        
        # Extract with original mesh
        extracted_bits = embedder.extract(stego_mesh, mesh, password, len(test_bits))
        
        # Compute bit error rate
        ber = np.mean(test_bits != extracted_bits)
        print(f"Bit error rate (with original): {ber:.3f}")
        print(f"Extracted bits: {extracted_bits[:10]}...")
        
        # Test blind extraction (without original mesh)
        blind_extracted = embedder.extract(stego_mesh, None, password, len(test_bits))
        blind_ber = np.mean(test_bits != blind_extracted)
        print(f"Bit error rate (blind): {blind_ber:.3f}")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    test_vertex_perturbation()