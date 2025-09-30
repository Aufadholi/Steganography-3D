"""
Mesh operations and geometric utilities.
Provides functions for mesh analysis, modification, and geometric computations.
"""

import numpy as np
import trimesh
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class MeshOperations:
    """Collection of mesh operations for steganography."""
    
    @staticmethod
    def compute_vertex_normals(mesh: trimesh.Trimesh, force_recompute: bool = False) -> np.ndarray:
        """
        Compute vertex normals using area-weighted face normals.
        
        Args:
            mesh: Input mesh
            force_recompute: Force recomputation even if normals exist
            
        Returns:
            Array of vertex normals (N x 3)
        """
        if not force_recompute and hasattr(mesh, 'vertex_normals') and mesh.vertex_normals is not None:
            return mesh.vertex_normals
        
        # Compute face normals and areas
        face_normals = mesh.face_normals
        face_areas = mesh.area_faces
        
        # Initialize vertex normals
        vertex_normals = np.zeros_like(mesh.vertices)
        
        # Accumulate area-weighted normals
        for i, face in enumerate(mesh.faces):
            weighted_normal = face_normals[i] * face_areas[i]
            vertex_normals[face] += weighted_normal
        
        # Normalize
        norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        vertex_normals = vertex_normals / norms
        
        return vertex_normals
    
    @staticmethod
    def compute_vertex_curvature(mesh: trimesh.Trimesh, radius: Optional[float] = None) -> np.ndarray:
        """
        Compute approximate mean curvature at each vertex.
        
        Args:
            mesh: Input mesh
            radius: Neighborhood radius (auto-computed if None)
            
        Returns:
            Array of curvature values (N,)
        """
        vertices = mesh.vertices
        vertex_normals = MeshOperations.compute_vertex_normals(mesh)
        
        if radius is None:
            # Auto-compute radius as 2% of bounding box diagonal
            bbox_diagonal = np.linalg.norm(mesh.bounding_box.extents)
            radius = 0.02 * bbox_diagonal
        
        curvatures = np.zeros(len(vertices))
        
        # Build adjacency for efficient neighbor finding
        adjacency = mesh.vertex_adjacency_graph
        
        for i in range(len(vertices)):
            # Get neighbors within radius
            neighbors = list(adjacency[i])
            if len(neighbors) < 3:
                continue
            
            neighbor_vertices = vertices[neighbors]
            distances = np.linalg.norm(neighbor_vertices - vertices[i], axis=1)
            close_neighbors = [neighbors[j] for j in range(len(neighbors)) if distances[j] <= radius]
            
            if len(close_neighbors) < 3:
                close_neighbors = neighbors[:min(len(neighbors), 10)]  # Use closest neighbors
            
            # Fit quadric to neighborhood
            if len(close_neighbors) >= 3:
                curvature = MeshOperations._estimate_curvature_at_vertex(
                    vertices[i], vertex_normals[i], vertices[close_neighbors]
                )
                curvatures[i] = abs(curvature)
        
        return curvatures
    
    @staticmethod
    def _estimate_curvature_at_vertex(vertex: np.ndarray, normal: np.ndarray, 
                                    neighbors: np.ndarray) -> float:
        """Estimate curvature using local quadric fitting."""
        # Project neighbors to tangent plane
        relative_pos = neighbors - vertex
        projected = relative_pos - np.outer(np.dot(relative_pos, normal), normal)
        
        if len(projected) < 3:
            return 0.0
        
        # Use simple approximation: average of normal deviations
        neighbor_normals = projected / (np.linalg.norm(projected, axis=1, keepdims=True) + 1e-8)
        normal_deviations = np.linalg.norm(neighbor_normals - normal, axis=1)
        distances = np.linalg.norm(projected, axis=1)
        
        # Avoid division by zero
        valid_mask = distances > 1e-8
        if np.sum(valid_mask) == 0:
            return 0.0
        
        curvature = np.mean(normal_deviations[valid_mask] / distances[valid_mask])
        return curvature
    
    @staticmethod
    def compute_vertex_density(mesh: trimesh.Trimesh, radius: Optional[float] = None) -> np.ndarray:
        """
        Compute vertex density (number of vertices in local neighborhood).
        
        Args:
            mesh: Input mesh
            radius: Neighborhood radius
            
        Returns:
            Array of density values (N,)
        """
        vertices = mesh.vertices
        
        if radius is None:
            # Auto-compute radius
            bbox_diagonal = np.linalg.norm(mesh.bounding_box.extents)
            radius = 0.05 * bbox_diagonal
        
        # Compute pairwise distances efficiently
        densities = np.zeros(len(vertices))
        
        # Use chunking to avoid memory issues for large meshes
        chunk_size = min(1000, len(vertices))
        
        for i in range(0, len(vertices), chunk_size):
            end_i = min(i + chunk_size, len(vertices))
            chunk_vertices = vertices[i:end_i]
            
            # Compute distances to all vertices
            distances = cdist(chunk_vertices, vertices)
            
            # Count neighbors within radius
            neighbor_counts = np.sum(distances <= radius, axis=1) - 1  # Exclude self
            densities[i:end_i] = neighbor_counts
        
        return densities
    
    @staticmethod
    def get_bounding_box_info(mesh: trimesh.Trimesh) -> dict:
        """Get comprehensive bounding box information."""
        bounds = mesh.bounds
        extents = mesh.bounding_box.extents
        center = mesh.bounding_box.centroid
        diagonal = np.linalg.norm(extents)
        
        return {
            'min': bounds[0],
            'max': bounds[1],
            'extents': extents,
            'center': center,
            'diagonal': diagonal,
            'volume': np.prod(extents)
        }
    
    @staticmethod
    def select_stable_vertices(mesh: trimesh.Trimesh, 
                             curvature_threshold: float = 0.1,
                             density_threshold: float = 5,
                             num_vertices: Optional[int] = None) -> np.ndarray:
        """
        Select vertices suitable for steganography based on stability criteria.
        
        Args:
            mesh: Input mesh
            curvature_threshold: Maximum curvature (normalized)
            density_threshold: Minimum local density
            num_vertices: Target number of vertices (None for all stable)
            
        Returns:
            Array of selected vertex indices
        """
        curvatures = MeshOperations.compute_vertex_curvature(mesh)
        densities = MeshOperations.compute_vertex_density(mesh)
        
        # Normalize curvatures
        if np.max(curvatures) > 0:
            curvatures = curvatures / np.max(curvatures)
        
        # Selection criteria
        low_curvature = curvatures <= curvature_threshold
        sufficient_density = densities >= density_threshold
        stable_mask = low_curvature & sufficient_density
        
        stable_indices = np.where(stable_mask)[0]
        
        if len(stable_indices) == 0:
            logger.warning("No stable vertices found, relaxing criteria")
            # Relax criteria
            stable_indices = np.where(curvatures <= np.percentile(curvatures, 50))[0]
        
        # Limit number if requested
        if num_vertices is not None and len(stable_indices) > num_vertices:
            # Select based on lowest curvature + highest density score
            scores = (1 - curvatures[stable_indices]) + (densities[stable_indices] / np.max(densities))
            top_indices = np.argsort(scores)[-num_vertices:]
            stable_indices = stable_indices[top_indices]
        
        return stable_indices
    
    @staticmethod
    def apply_transform(mesh: trimesh.Trimesh, 
                       translation: Optional[np.ndarray] = None,
                       rotation: Optional[np.ndarray] = None,
                       scale: Optional[float] = None) -> trimesh.Trimesh:
        """
        Apply geometric transformations to mesh.
        
        Args:
            mesh: Input mesh
            translation: Translation vector (3,)
            rotation: Rotation matrix (3x3) or None
            scale: Uniform scale factor
            
        Returns:
            Transformed mesh
        """
        new_mesh = mesh.copy()
        
        if scale is not None and scale != 1.0:
            new_mesh.vertices *= scale
        
        if rotation is not None:
            new_mesh.vertices = new_mesh.vertices @ rotation.T
        
        if translation is not None:
            new_mesh.vertices += translation
        
        return new_mesh
    
    @staticmethod
    def compute_laplacian_matrix(mesh: trimesh.Trimesh, 
                               weight_type: str = 'cotangent') -> csr_matrix:
        """
        Compute mesh Laplacian matrix.
        
        Args:
            mesh: Input mesh
            weight_type: 'uniform', 'cotangent', or 'area'
            
        Returns:
            Sparse Laplacian matrix
        """
        n_vertices = len(mesh.vertices)
        vertices = mesh.vertices
        faces = mesh.faces
        
        # Initialize sparse matrix components
        row_indices = []
        col_indices = []
        data = []
        
        if weight_type == 'uniform':
            # Simple uniform weights
            adjacency = mesh.vertex_adjacency_graph
            for i in range(n_vertices):
                neighbors = list(adjacency[i])
                degree = len(neighbors)
                if degree > 0:
                    # Diagonal entry
                    row_indices.append(i)
                    col_indices.append(i)
                    data.append(1.0)
                    
                    # Off-diagonal entries
                    for j in neighbors:
                        row_indices.append(i)
                        col_indices.append(j)
                        data.append(-1.0 / degree)
        
        elif weight_type == 'cotangent':
            # Cotangent weights (more accurate for spectral methods)
            edge_weights = {}
            
            # Compute cotangent weights
            for face in faces:
                v0, v1, v2 = face
                
                # Vectors
                e0 = vertices[v1] - vertices[v0]
                e1 = vertices[v2] - vertices[v1] 
                e2 = vertices[v0] - vertices[v2]
                
                # Cotangent weights
                def cotangent_weight(v_i, v_j, v_k):
                    """Compute cotangent of angle at v_k opposite to edge (v_i, v_j)."""
                    edge_ij = vertices[v_j] - vertices[v_i]
                    edge_ik = vertices[v_k] - vertices[v_i]
                    edge_jk = vertices[v_k] - vertices[v_j]
                    
                    cos_angle = np.dot(-edge_ik, -edge_jk) / (
                        np.linalg.norm(edge_ik) * np.linalg.norm(edge_jk) + 1e-8
                    )
                    cos_angle = np.clip(cos_angle, -1 + 1e-8, 1 - 1e-8)
                    sin_angle = np.sqrt(1 - cos_angle**2)
                    
                    return cos_angle / (sin_angle + 1e-8)
                
                # Add cotangent weights for each edge
                edges = [(v0, v1, v2), (v1, v2, v0), (v2, v0, v1)]
                for vi, vj, vk in edges:
                    edge = tuple(sorted([vi, vj]))
                    weight = cotangent_weight(vi, vj, vk)
                    if edge in edge_weights:
                        edge_weights[edge] += weight
                    else:
                        edge_weights[edge] = weight
            
            # Build Laplacian matrix
            vertex_weights = np.zeros(n_vertices)
            
            for (i, j), weight in edge_weights.items():
                weight = max(weight, 0)  # Clamp negative weights
                
                # Off-diagonal entries
                row_indices.extend([i, j])
                col_indices.extend([j, i])
                data.extend([-weight, -weight])
                
                # Accumulate for diagonal
                vertex_weights[i] += weight
                vertex_weights[j] += weight
            
            # Diagonal entries
            for i in range(n_vertices):
                row_indices.append(i)
                col_indices.append(i)
                data.append(vertex_weights[i])
        
        else:
            raise ValueError(f"Unknown weight type: {weight_type}")
        
        # Create sparse matrix
        laplacian = csr_matrix((data, (row_indices, col_indices)), 
                              shape=(n_vertices, n_vertices))
        
        return laplacian
    
    @staticmethod
    def compute_spectral_embedding(mesh: trimesh.Trimesh, 
                                 num_eigenvectors: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute spectral embedding using mesh Laplacian eigenvectors.
        
        Args:
            mesh: Input mesh
            num_eigenvectors: Number of eigenvectors to compute
            
        Returns:
            Tuple of (eigenvalues, eigenvectors)
        """
        laplacian = MeshOperations.compute_laplacian_matrix(mesh, 'cotangent')
        
        # Compute smallest eigenvalues and eigenvectors
        num_eigenvectors = min(num_eigenvectors, len(mesh.vertices) - 2)
        
        try:
            eigenvalues, eigenvectors = eigsh(laplacian, k=num_eigenvectors, 
                                            which='SM', sigma=0)
            
            # Sort by eigenvalue
            sort_indices = np.argsort(eigenvalues)
            eigenvalues = eigenvalues[sort_indices]
            eigenvectors = eigenvectors[:, sort_indices]
            
            return eigenvalues, eigenvectors
        
        except Exception as e:
            logger.error(f"Spectral decomposition failed: {e}")
            # Fallback to random basis
            n_vertices = len(mesh.vertices)
            eigenvalues = np.arange(num_eigenvectors)
            eigenvectors = np.random.randn(n_vertices, num_eigenvectors)
            eigenvectors, _ = np.linalg.qr(eigenvectors)
            
            return eigenvalues, eigenvectors