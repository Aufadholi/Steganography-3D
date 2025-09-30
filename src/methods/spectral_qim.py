"""
Method B: Spectral QIM Embedding (Spectral Domain)
Embeds data in mesh spectral coefficients using Laplacian eigenvectors.
"""

import numpy as np
import trimesh
from typing import Tuple, Optional, List
import logging

from ..utils import MeshOperations, QIM, AdaptiveQIM
from ..security import SecureRandom

logger = logging.getLogger(__name__)


class SpectralQIMEmbedder:
    """Spectral domain embedding using mesh Laplacian eigenvectors."""
    
    def __init__(self,
                 num_eigenvectors: int = 50,
                 frequency_band: Tuple[float, float] = (0.1, 0.7),
                 base_delta: float = 0.001,
                 adaptive: bool = True):
        """
        Initialize spectral QIM embedder.
        
        Args:
            num_eigenvectors: Number of eigenvectors to compute
            frequency_band: Frequency band for embedding (low, high) as fraction
            base_delta: Base quantization step for QIM
            adaptive: Whether to use adaptive QIM
        """
        self.num_eigenvectors = num_eigenvectors
        self.frequency_band = frequency_band
        self.base_delta = base_delta
        self.adaptive = adaptive
        
        # Will be set during embedding
        self.eigenvalues = None
        self.eigenvectors = None
        self.selected_coefficients = None
        self.qim = None
        self.original_coefficients = None
        
    def _compute_spectral_decomposition(self, mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute spectral decomposition of mesh Laplacian.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Tuple of (eigenvalues, eigenvectors)
        """
        logger.info("Computing spectral decomposition...")
        
        try:
            eigenvalues, eigenvectors = MeshOperations.compute_spectral_embedding(
                mesh, self.num_eigenvectors
            )
            
            logger.info(f"Computed {len(eigenvalues)} eigenvalues")
            logger.debug(f"Eigenvalue range: {eigenvalues[0]:.6f} to {eigenvalues[-1]:.6f}")
            
            return eigenvalues, eigenvectors
            
        except Exception as e:
            logger.error(f"Spectral decomposition failed: {e}")
            raise ValueError(f"Failed to compute spectral decomposition: {str(e)}")
    
    def _select_frequency_band(self, eigenvalues: np.ndarray) -> np.ndarray:
        """
        Select frequency band for embedding.
        
        Args:
            eigenvalues: Sorted eigenvalues
            
        Returns:
            Indices of selected eigenvalues
        """
        # Skip the first eigenvalue (usually zero for connected components)
        valid_eigenvalues = eigenvalues[1:] if len(eigenvalues) > 1 else eigenvalues
        
        if len(valid_eigenvalues) == 0:
            raise ValueError("No valid eigenvalues for embedding")
        
        # Select frequency band
        low_idx = max(1, int(self.frequency_band[0] * len(eigenvalues)))
        high_idx = min(len(eigenvalues), int(self.frequency_band[1] * len(eigenvalues)))
        
        selected_indices = np.arange(low_idx, high_idx)
        
        logger.info(f"Selected frequency band: indices {low_idx} to {high_idx-1}")
        logger.info(f"Eigenvalue range: {eigenvalues[low_idx]:.6f} to {eigenvalues[high_idx-1]:.6f}")
        
        return selected_indices
    
    def _project_to_spectral_domain(self, mesh: trimesh.Trimesh, 
                                   eigenvectors: np.ndarray) -> np.ndarray:
        """
        Project mesh vertices to spectral domain.
        
        Args:
            mesh: Input mesh
            eigenvectors: Laplacian eigenvectors
            
        Returns:
            Spectral coefficients (3 x num_eigenvectors)
        """
        vertices = mesh.vertices.T  # 3 x N
        coefficients = vertices @ eigenvectors  # 3 x num_eigenvectors
        
        return coefficients
    
    def _reconstruct_from_spectral(self, coefficients: np.ndarray,
                                  eigenvectors: np.ndarray) -> np.ndarray:
        """
        Reconstruct vertices from spectral coefficients.
        
        Args:
            coefficients: Spectral coefficients (3 x num_eigenvectors)
            eigenvectors: Laplacian eigenvectors
            
        Returns:
            Reconstructed vertices (N x 3)
        """
        vertices = (coefficients @ eigenvectors.T).T  # N x 3
        return vertices
    
    def _compute_coefficient_sensitivity(self, coefficients: np.ndarray,
                                       eigenvalues: np.ndarray,
                                       selected_indices: np.ndarray) -> np.ndarray:
        """
        Compute sensitivity scores for spectral coefficients.
        
        Args:
            coefficients: All spectral coefficients
            eigenvalues: Eigenvalues
            selected_indices: Indices of selected coefficients
            
        Returns:
            Sensitivity scores for selected coefficients
        """
        # Higher eigenvalues = higher frequency = more sensitive to changes
        max_eigenvalue = np.max(eigenvalues)
        
        if max_eigenvalue > 0:
            normalized_eigenvalues = eigenvalues / max_eigenvalue
        else:
            normalized_eigenvalues = np.zeros_like(eigenvalues)
        
        # Coefficient magnitude also affects sensitivity
        selected_coeffs = coefficients[:, selected_indices]  # 3 x num_selected
        coeff_magnitudes = np.abs(selected_coeffs)
        
        # Normalize coefficient magnitudes
        max_magnitude = np.max(coeff_magnitudes) if np.max(coeff_magnitudes) > 0 else 1
        normalized_magnitudes = coeff_magnitudes / max_magnitude
        
        # Combine eigenvalue and magnitude sensitivity
        eigenvalue_sensitivity = normalized_eigenvalues[selected_indices]
        
        # Broadcast to match coefficient shape
        sensitivity = np.zeros_like(selected_coeffs)
        for i in range(3):  # x, y, z coordinates
            sensitivity[i, :] = (
                0.7 * eigenvalue_sensitivity + 
                0.3 * normalized_magnitudes[i, :]
            )
        
        return sensitivity
    
    def embed(self, mesh: trimesh.Trimesh, data_bits: np.ndarray,
              password: str) -> trimesh.Trimesh:
        """
        Embed data bits using spectral QIM.
        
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
        
        logger.info(f"Embedding {len(data_bits)} bits using spectral QIM")
        
        # Compute spectral decomposition
        self.eigenvalues, self.eigenvectors = self._compute_spectral_decomposition(mesh)
        
        # Select frequency band
        self.selected_coefficients = self._select_frequency_band(self.eigenvalues)
        
        # Check capacity
        available_coefficients = len(self.selected_coefficients) * 3  # x, y, z
        if len(data_bits) > available_coefficients:
            raise ValueError(f"Insufficient capacity: {available_coefficients} < {len(data_bits)}")
        
        # Project to spectral domain
        self.original_coefficients = self._project_to_spectral_domain(mesh, self.eigenvectors)
        
        # Initialize secure random
        password_hash = password.encode('utf-8')
        rng = SecureRandom(password_hash[:16])
        
        # Select embedding positions
        embedding_positions = []
        for coord in range(3):  # x, y, z
            for coeff_idx in self.selected_coefficients:
                embedding_positions.append((coord, coeff_idx))
        
        # Shuffle positions for security
        rng.shuffle(embedding_positions)
        
        # Limit to actual data length
        embedding_positions = embedding_positions[:len(data_bits)]
        
        # Initialize QIM
        if self.adaptive:
            self.qim = AdaptiveQIM(base_delta=self.base_delta)
            sensitivity_scores = self._compute_coefficient_sensitivity(
                self.original_coefficients, self.eigenvalues, self.selected_coefficients
            )
        else:
            # Use coefficients to estimate appropriate delta
            selected_coeffs = self.original_coefficients[:, self.selected_coefficients]
            delta = QIM.auto_compute_delta(selected_coeffs.flatten(), 0.001)
            self.qim = QIM(delta=delta)
        
        # Generate random offsets for security
        key_offsets = np.array([
            rng.random_float() * self.base_delta * 0.1 
            for _ in range(len(data_bits))
        ])
        
        # Create modified coefficients
        modified_coefficients = self.original_coefficients.copy()
        
        # Embed bits
        for i, (coord, coeff_idx) in enumerate(embedding_positions):
            bit = data_bits[i]
            original_value = self.original_coefficients[coord, coeff_idx]
            
            if self.adaptive:
                # Find sensitivity for this coefficient
                band_idx = np.where(self.selected_coefficients == coeff_idx)[0][0]
                sensitivity = sensitivity_scores[coord, band_idx]
                
                modified_value = self.qim.embed_bit_adaptive(
                    original_value, bit, sensitivity, key_offsets[i]
                )
            else:
                modified_value = self.qim.embed_bit(
                    original_value, bit, key_offsets[i]
                )
            
            modified_coefficients[coord, coeff_idx] = modified_value
        
        # Reconstruct mesh from modified coefficients
        reconstructed_vertices = self._reconstruct_from_spectral(
            modified_coefficients, self.eigenvectors
        )
        
        # Create stego mesh
        stego_mesh = mesh.copy()
        stego_mesh.vertices = reconstructed_vertices
        
        logger.info("Spectral QIM embedding completed")
        return stego_mesh
    
    def extract(self, stego_mesh: trimesh.Trimesh, original_mesh: trimesh.Trimesh,
                password: str, num_bits: int) -> np.ndarray:
        """
        Extract embedded data from stego mesh.
        
        Args:
            stego_mesh: Mesh with embedded data
            original_mesh: Original mesh (needed for spectral basis)
            password: Password used for embedding
            num_bits: Number of bits to extract
            
        Returns:
            Extracted data bits
        """
        if original_mesh is None:
            raise ValueError("Original mesh required for spectral extraction")
        
        logger.info(f"Extracting {num_bits} bits using spectral QIM")
        
        # Compute same spectral decomposition as embedding
        self.eigenvalues, self.eigenvectors = self._compute_spectral_decomposition(original_mesh)
        self.selected_coefficients = self._select_frequency_band(self.eigenvalues)
        
        # Project stego mesh to spectral domain
        stego_coefficients = self._project_to_spectral_domain(stego_mesh, self.eigenvectors)
        
        # Initialize same random generator
        password_hash = password.encode('utf-8')
        rng = SecureRandom(password_hash[:16])
        
        # Select same embedding positions
        embedding_positions = []
        for coord in range(3):
            for coeff_idx in self.selected_coefficients:
                embedding_positions.append((coord, coeff_idx))
        
        rng.shuffle(embedding_positions)
        embedding_positions = embedding_positions[:num_bits]
        
        # Initialize same QIM
        if self.adaptive:
            self.qim = AdaptiveQIM(base_delta=self.base_delta)
            self.original_coefficients = self._project_to_spectral_domain(
                original_mesh, self.eigenvectors
            )
            sensitivity_scores = self._compute_coefficient_sensitivity(
                self.original_coefficients, self.eigenvalues, self.selected_coefficients
            )
        else:
            original_coefficients = self._project_to_spectral_domain(
                original_mesh, self.eigenvectors
            )
            selected_coeffs = original_coefficients[:, self.selected_coefficients]
            delta = QIM.auto_compute_delta(selected_coeffs.flatten(), 0.001)
            self.qim = QIM(delta=delta)
        
        # Generate same random offsets
        key_offsets = np.array([
            rng.random_float() * self.base_delta * 0.1 
            for _ in range(num_bits)
        ])
        
        # Extract bits
        extracted_bits = np.zeros(num_bits, dtype=int)
        
        for i, (coord, coeff_idx) in enumerate(embedding_positions):
            modified_value = stego_coefficients[coord, coeff_idx]
            
            if self.adaptive:
                band_idx = np.where(self.selected_coefficients == coeff_idx)[0][0]
                sensitivity = sensitivity_scores[coord, band_idx]
                
                bit = self.qim.extract_bit_adaptive(
                    modified_value, sensitivity, key_offsets[i]
                )
            else:
                bit = self.qim.extract_bit(modified_value, key_offsets[i])
            
            extracted_bits[i] = bit
        
        logger.info("Spectral QIM extraction completed")
        return extracted_bits
    
    def get_capacity(self, mesh: trimesh.Trimesh) -> int:
        """
        Estimate embedding capacity for given mesh.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Maximum number of bits that can be embedded
        """
        try:
            # Compute actual spectral decomposition for accurate capacity
            num_vertices = len(mesh.vertices)
            max_eigenvectors = min(self.num_eigenvectors, num_vertices - 2)
            
            if max_eigenvectors <= 0:
                return 0
            
            # Estimate frequency band size
            band_start = max(1, int(self.frequency_band[0] * max_eigenvectors))
            band_end = min(max_eigenvectors, int(self.frequency_band[1] * max_eigenvectors))
            band_size = max(0, band_end - band_start)
            
            # Each coefficient can hold one bit, 3 coordinates per eigenfunction
            capacity = band_size * 3
            
            logger.info(f"Spectral QIM capacity calculation:")
            logger.info(f"  Vertices: {num_vertices}, Max eigenvectors: {max_eigenvectors}")
            logger.info(f"  Frequency band: {band_start} to {band_end} (size: {band_size})")
            logger.info(f"  Total capacity: {capacity} bits")
            
            return capacity
            
        except Exception as e:
            logger.warning(f"Failed to compute spectral capacity: {e}")
            # Fallback estimate
            fallback = min(100, len(mesh.vertices) // 10)
            logger.info(f"Using fallback capacity: {fallback} bits")
            return fallback
    
    def get_distortion_estimate(self, mesh: trimesh.Trimesh, num_bits: int) -> float:
        """
        Estimate distortion for embedding given number of bits.
        
        Args:
            mesh: Input mesh
            num_bits: Number of bits to embed
            
        Returns:
            Expected relative distortion
        """
        # Spectral methods typically have lower distortion
        # due to smooth basis functions
        capacity = self.get_capacity(mesh)
        if capacity == 0:
            return 0.0
        
        utilization = num_bits / capacity
        return self.base_delta * np.sqrt(utilization)


def test_spectral_qim():
    """Test spectral QIM embedding."""
    print("Testing spectral QIM embedding...")
    
    # Create test mesh with enough vertices for spectral analysis
    mesh = trimesh.creation.icosphere(subdivisions=2)
    print(f"Test mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    
    # Initialize embedder
    embedder = SpectralQIMEmbedder(
        num_eigenvectors=30,
        frequency_band=(0.2, 0.8),
        adaptive=True
    )
    
    # Test data
    test_bits = np.array([1, 0, 1, 1, 0, 0, 1, 0] * 3)  # 24 bits
    password = "test_password"
    
    print(f"Test data: {len(test_bits)} bits")
    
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
        
        print(f"Max vertex distortion: {max_distortion:.6f}")
        print(f"Average vertex distortion: {avg_distortion:.6f}")
        
        # Extract
        extracted_bits = embedder.extract(stego_mesh, mesh, password, len(test_bits))
        
        # Compute bit error rate
        ber = np.mean(test_bits != extracted_bits)
        print(f"Bit error rate: {ber:.3f}")
        print(f"Original bits:  {test_bits}")
        print(f"Extracted bits: {extracted_bits}")
        
        # Test with wrong password
        try:
            wrong_extracted = embedder.extract(stego_mesh, mesh, "wrong_password", len(test_bits))
            wrong_ber = np.mean(test_bits != wrong_extracted)
            print(f"Wrong password BER: {wrong_ber:.3f} (should be ~0.5)")
        except Exception as e:
            print(f"Wrong password extraction failed: {e}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_spectral_qim()