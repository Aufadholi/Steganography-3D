"""
Method C: Attribute/Redundancy Embedding
Embeds data in vertex attributes (normals, colors, UV) for integrity verification.
"""

import numpy as np
import trimesh
from typing import Tuple, Optional, Dict, Any, List
import logging

from ..utils import QIM, AdaptiveQIM
from ..security import SecureRandom

logger = logging.getLogger(__name__)


class AttributeEmbedder:
    """Embeds data in mesh vertex attributes for redundancy and verification."""
    
    def __init__(self, 
                 attribute_types: list = ['normals', 'colors'],
                 base_delta: float = 0.01,
                 redundancy_factor: int = 3):
        """
        Initialize attribute embedder.
        
        Args:
            attribute_types: Types of attributes to use ['normals', 'colors', 'uv']
            base_delta: Base quantization step for QIM
            redundancy_factor: Number of redundant copies per bit
        """
        self.attribute_types = attribute_types
        self.base_delta = base_delta
        self.redundancy_factor = redundancy_factor
        
        # Will be set during operation
        self.qim = QIM(delta=base_delta)
        self.available_positions = []
    
    def _ensure_attributes(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """
        Ensure mesh has required attributes, create if missing.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Mesh with required attributes
        """
        enhanced_mesh = mesh.copy()
        
        # Ensure vertex normals
        if 'normals' in self.attribute_types:
            if not hasattr(enhanced_mesh, 'vertex_normals') or enhanced_mesh.vertex_normals is None:
                # Compute vertex normals
                from ..utils import MeshOperations
                enhanced_mesh.vertex_normals = MeshOperations.compute_vertex_normals(enhanced_mesh)
                logger.info("Generated vertex normals")
        
        # Ensure vertex colors
        if 'colors' in self.attribute_types:
            try:
                # Check if visual exists and has vertex_colors
                if (not hasattr(enhanced_mesh, 'visual') or enhanced_mesh.visual is None or
                    not hasattr(enhanced_mesh.visual, 'vertex_colors') or 
                    enhanced_mesh.visual.vertex_colors is None):
                    
                    # Create a new ColorVisuals with default vertex colors
                    import trimesh.visual
                    colors = np.ones((len(enhanced_mesh.vertices), 4), dtype=np.float32)
                    enhanced_mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=colors)
                    logger.info("Generated default vertex colors with ColorVisuals")
                    
            except Exception as e:
                logger.warning(f"Could not create vertex colors: {e}")
                # Remove colors from attribute types if it fails
                self.attribute_types = [attr for attr in self.attribute_types if attr != 'colors']
                logger.info("Removed colors from attribute types due to compatibility issues")
        
        # UV coordinates handling
        if 'uv' in self.attribute_types:
            if not hasattr(enhanced_mesh.visual, 'uv') or enhanced_mesh.visual.uv is None:
                # Generate simple UV coordinates using spherical projection
                vertices = enhanced_mesh.vertices
                center = np.mean(vertices, axis=0)
                relative_pos = vertices - center
                
                # Spherical coordinates
                r = np.linalg.norm(relative_pos, axis=1)
                theta = np.arctan2(relative_pos[:, 1], relative_pos[:, 0])  # azimuth
                phi = np.arccos(np.clip(relative_pos[:, 2] / (r + 1e-8), -1, 1))  # elevation
                
                # Map to [0, 1]
                u = (theta + np.pi) / (2 * np.pi)
                v = phi / np.pi
                
                uv_coords = np.column_stack([u, v])
                enhanced_mesh.visual.uv = uv_coords
                logger.info("Generated UV coordinates")
        
        return enhanced_mesh
    
    def _get_embedding_positions(self, mesh: trimesh.Trimesh) -> List[Tuple[str, int, int]]:
        """
        Get all available positions for embedding.
        
        Args:
            mesh: Input mesh
            
        Returns:
            List of (attribute_type, vertex_index, component_index) tuples
        """
        positions = []
        
        # Vertex normals (3 components per vertex)
        if 'normals' in self.attribute_types and hasattr(mesh, 'vertex_normals'):
            for v_idx in range(len(mesh.vertices)):
                for comp in range(3):  # x, y, z components
                    positions.append(('normals', v_idx, comp))
        
        # Vertex colors (3 or 4 components per vertex)
        if 'colors' in self.attribute_types and hasattr(mesh, 'visual') and \
           hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
            colors = mesh.visual.vertex_colors
            num_components = 3 if colors.shape[1] >= 3 else colors.shape[1]
            
            for v_idx in range(len(mesh.vertices)):
                for comp in range(num_components):  # RGB (skip alpha for robustness)
                    positions.append(('colors', v_idx, comp))
        
        # UV coordinates (2 components per vertex)
        if 'uv' in self.attribute_types and hasattr(mesh, 'visual') and \
           hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
            for v_idx in range(len(mesh.vertices)):
                for comp in range(2):  # u, v components
                    positions.append(('uv', v_idx, comp))
        
        logger.info(f"Found {len(positions)} embedding positions")
        return positions
    
    def _get_attribute_value(self, mesh: trimesh.Trimesh, 
                           attr_type: str, v_idx: int, comp: int) -> float:
        """Get value from specific attribute position."""
        if attr_type == 'normals':
            return mesh.vertex_normals[v_idx, comp]
        elif attr_type == 'colors':
            colors = mesh.visual.vertex_colors
            if colors.dtype == np.uint8:
                return colors[v_idx, comp] / 255.0  # Normalize to [0, 1]
            else:
                return colors[v_idx, comp]
        elif attr_type == 'uv':
            return mesh.visual.uv[v_idx, comp]
        else:
            raise ValueError(f"Unknown attribute type: {attr_type}")
    
    def _set_attribute_value(self, mesh: trimesh.Trimesh, 
                           attr_type: str, v_idx: int, comp: int, value: float) -> None:
        """Set value at specific attribute position."""
        if attr_type == 'normals':
            # Always create a writable copy
            normals = mesh.vertex_normals.copy()
            normals[v_idx, comp] = value
            mesh.vertex_normals = normals
        elif attr_type == 'colors':
            # Always create a writable copy
            colors = mesh.visual.vertex_colors.copy()
            
            if colors.dtype == np.uint8:
                # Convert back to uint8
                colors[v_idx, comp] = int(np.clip(value * 255, 0, 255))
            else:
                colors[v_idx, comp] = value
                
            mesh.visual.vertex_colors = colors
        elif attr_type == 'uv':
            # Always create a writable copy
            uv = mesh.visual.uv.copy()
            uv[v_idx, comp] = value
            mesh.visual.uv = uv
        else:
            raise ValueError(f"Unknown attribute type: {attr_type}")
    
    def embed(self, mesh: trimesh.Trimesh, data_bits: np.ndarray, 
              password: str) -> trimesh.Trimesh:
        """
        Embed data bits in mesh attributes.
        
        Args:
            mesh: Original mesh
            data_bits: Binary data to embed
            password: Password for secure embedding
            
        Returns:
            Mesh with embedded data in attributes
        """
        if len(data_bits) == 0:
            logger.warning("No data to embed")
            return mesh.copy()
        
        logger.info(f"Embedding {len(data_bits)} bits in attributes with {self.redundancy_factor}x redundancy")
        
        # Ensure mesh has required attributes
        enhanced_mesh = self._ensure_attributes(mesh)
        
        # Get embedding positions
        self.available_positions = self._get_embedding_positions(enhanced_mesh)
        
        # Calculate required positions (with redundancy)
        required_positions = len(data_bits) * self.redundancy_factor
        
        if len(self.available_positions) < required_positions:
            logger.warning(f"Insufficient attribute capacity: {len(self.available_positions)} < {required_positions}")
            # Reduce redundancy if necessary
            max_redundancy = len(self.available_positions) // len(data_bits)
            if max_redundancy < 1:
                raise ValueError("Insufficient attribute capacity even without redundancy")
            self.redundancy_factor = max_redundancy
            logger.info(f"Reduced redundancy factor to {self.redundancy_factor}")
        
        # Initialize secure random
        password_hash = password.encode('utf-8')
        rng = SecureRandom(password_hash[:16])
        
        # Shuffle positions for security
        positions = self.available_positions.copy()
        rng.shuffle(positions)
        
        # Select positions for embedding
        embedding_positions = positions[:required_positions]
        
        # Generate random offsets for security
        key_offsets = np.array([
            rng.random_float() * self.base_delta * 0.1 
            for _ in range(required_positions)
        ])
        
        # Embed bits with redundancy
        stego_mesh = enhanced_mesh.copy()
        pos_idx = 0
        
        for bit_idx, bit in enumerate(data_bits):
            # Embed bit multiple times for redundancy
            for redundancy_idx in range(self.redundancy_factor):
                if pos_idx >= len(embedding_positions):
                    break
                
                attr_type, v_idx, comp = embedding_positions[pos_idx]
                original_value = self._get_attribute_value(stego_mesh, attr_type, v_idx, comp)
                
                # Embed bit using QIM
                modified_value = self.qim.embed_bit(original_value, bit, key_offsets[pos_idx])
                
                # Clamp values to valid ranges
                if attr_type == 'normals':
                    # Normals should stay normalized (approximately)
                    modified_value = np.clip(modified_value, -1.0, 1.0)
                elif attr_type == 'colors':
                    modified_value = np.clip(modified_value, 0.0, 1.0)
                elif attr_type == 'uv':
                    # UV coordinates can wrap around
                    modified_value = modified_value % 1.0
                
                self._set_attribute_value(stego_mesh, attr_type, v_idx, comp, modified_value)
                pos_idx += 1
        
        # Renormalize vertex normals if they were modified
        if 'normals' in self.attribute_types:
            norms = np.linalg.norm(stego_mesh.vertex_normals, axis=1, keepdims=True)
            norms[norms == 0] = 1  # Avoid division by zero
            stego_mesh.vertex_normals = stego_mesh.vertex_normals / norms
        
        logger.info("Attribute embedding completed")
        return stego_mesh
    
    def extract(self, stego_mesh: trimesh.Trimesh, original_mesh: trimesh.Trimesh,
                password: str, num_bits: int) -> np.ndarray:
        """
        Extract embedded data from mesh attributes.
        
        Args:
            stego_mesh: Mesh with embedded data
            password: Password used for embedding
            num_bits: Number of bits to extract
            
        Returns:
            Extracted data bits
        """
        logger.info(f"Extracting {num_bits} bits from attributes")
        
        # Get embedding positions (same as during embedding)
        self.available_positions = self._get_embedding_positions(stego_mesh)
        
        # Initialize same random generator
        password_hash = password.encode('utf-8')
        rng = SecureRandom(password_hash[:16])
        
        # Shuffle positions in same order
        positions = self.available_positions.copy()
        rng.shuffle(positions)
        
        # Generate same random offsets
        required_positions = num_bits * self.redundancy_factor
        key_offsets = np.array([
            rng.random_float() * self.base_delta * 0.1 
            for _ in range(required_positions)
        ])
        
        # Extract bits with redundancy voting
        extracted_bits = np.zeros(num_bits, dtype=int)
        pos_idx = 0
        
        for bit_idx in range(num_bits):
            # Extract redundant copies
            redundant_bits = []
            
            for redundancy_idx in range(self.redundancy_factor):
                if pos_idx >= len(positions):
                    break
                
                attr_type, v_idx, comp = positions[pos_idx]
                modified_value = self._get_attribute_value(stego_mesh, attr_type, v_idx, comp)
                
                # Extract bit using QIM
                bit = self.qim.extract_bit(modified_value, key_offsets[pos_idx])
                redundant_bits.append(bit)
                pos_idx += 1
            
            # Majority voting for error correction
            if redundant_bits:
                extracted_bits[bit_idx] = 1 if sum(redundant_bits) > len(redundant_bits) // 2 else 0
        
        logger.info("Attribute extraction completed")
        return extracted_bits
    
    def get_capacity(self, mesh: trimesh.Trimesh) -> int:
        """
        Estimate embedding capacity for given mesh.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Maximum number of bits that can be embedded
        """
        enhanced_mesh = self._ensure_attributes(mesh)
        positions = self._get_embedding_positions(enhanced_mesh)
        
        # Account for redundancy
        return len(positions) // self.redundancy_factor
    
    def verify_integrity(self, mesh: trimesh.Trimesh, 
                        expected_hash: bytes, password: str) -> bool:
        """
        Verify integrity of embedded data using hash.
        
        Args:
            mesh: Mesh to verify
            expected_hash: Expected hash of embedded data
            password: Password for extraction
            
        Returns:
            True if integrity verified
        """
        try:
            # Extract embedded hash (assume it's in first few bits)
            hash_bits = self.extract(mesh, password, len(expected_hash) * 8)
            
            # Convert bits to bytes
            extracted_hash = np.packbits(hash_bits).tobytes()
            
            return extracted_hash == expected_hash
            
        except Exception as e:
            logger.error(f"Integrity verification failed: {e}")
            return False


def test_attribute_embedding():
    """Test attribute embedding."""
    print("Testing attribute embedding...")
    
    # Create test mesh
    mesh = trimesh.creation.icosphere(subdivisions=1)
    print(f"Test mesh: {len(mesh.vertices)} vertices")
    
    # Initialize embedder
    embedder = AttributeEmbedder(
        attribute_types=['normals', 'colors'],
        redundancy_factor=3
    )
    
    # Test data
    test_bits = np.array([1, 0, 1, 1, 0, 0, 1, 0] * 2)  # 16 bits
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
        
        # Check if attributes were modified
        if hasattr(stego_mesh, 'vertex_normals'):
            normal_diff = np.max(np.abs(stego_mesh.vertex_normals - mesh.vertex_normals))
            print(f"Max normal modification: {normal_diff:.6f}")
        
        if hasattr(stego_mesh, 'visual') and hasattr(stego_mesh.visual, 'vertex_colors'):
            color_diff = np.max(np.abs(
                stego_mesh.visual.vertex_colors.astype(float) - 
                mesh.visual.vertex_colors.astype(float)
            ))
            print(f"Max color modification: {color_diff:.6f}")
        
        # Extract
        extracted_bits = embedder.extract(stego_mesh, password, len(test_bits))
        
        # Compute bit error rate
        ber = np.mean(test_bits != extracted_bits)
        print(f"Bit error rate: {ber:.3f}")
        print(f"Original bits:  {test_bits}")
        print(f"Extracted bits: {extracted_bits}")
        
        # Test wrong password
        try:
            wrong_extracted = embedder.extract(stego_mesh, "wrong_password", len(test_bits))
            wrong_ber = np.mean(test_bits != wrong_extracted)
            print(f"Wrong password BER: {wrong_ber:.3f} (should be ~0.5)")
        except Exception as e:
            print(f"Wrong password extraction: {e}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_attribute_embedding()