"""
Main 3D Steganography interface.
Provides unified access to all embedding methods with security and evaluation.
"""

import numpy as np
import trimesh
from typing import Union, Dict, Any, Optional, List
import logging
import json
from pathlib import Path

from .utils import load_mesh, save_mesh
from .methods import VertexPerturbationEmbedder, SpectralQIMEmbedder, AttributeEmbedder
from .security import SecureEncryption, ErrorCorrection
from .evaluation import SteganographyEvaluator, RobustnessTester

logger = logging.getLogger(__name__)


class Steganography3D:
    """Main interface for 3D steganography system."""
    
    # Available embedding methods
    METHODS = {
        'vertex_perturbation': VertexPerturbationEmbedder,
        'spectral_qim': SpectralQIMEmbedder,
        'attribute_embedding': AttributeEmbedder
    }
    
    def __init__(self, 
                 method: str = 'vertex_perturbation',
                 encryption: bool = True,
                 error_correction: bool = True,
                 **method_params):
        """
        Initialize 3D steganography system.
        
        Args:
            method: Embedding method to use
            encryption: Whether to use encryption
            error_correction: Whether to use error correction
            **method_params: Parameters for the embedding method
        """
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}. Available: {list(self.METHODS.keys())}")
        
        self.method_name = method
        self.method = self.METHODS[method](**method_params)
        self.encryption = SecureEncryption() if encryption else None
        self.error_correction = ErrorCorrection() if error_correction else None
        self.evaluator = SteganographyEvaluator()
        
        logger.info(f"Initialized 3D steganography with method: {method}")
    
    def _prepare_data(self, message: Union[str, bytes], password: str) -> bytes:
        """
        Prepare message for embedding (encryption + error correction).
        
        Args:
            message: Message to embed
            password: Password for encryption
            
        Returns:
            Prepared data bytes
        """
        # Convert message to bytes
        if isinstance(message, str):
            data = message.encode('utf-8')
        else:
            data = message
        
        # Add length prefix
        length_bytes = len(data).to_bytes(4, 'big')
        data_with_length = length_bytes + data
        
        # Apply encryption
        if self.encryption:
            ciphertext, salt, nonce = self.encryption.encrypt(data_with_length, password)
            
            # Combine encrypted data with metadata
            metadata = {
                'encrypted': True,
                'salt': salt.hex(),
                'nonce': nonce.hex(),
                'error_correction': self.error_correction is not None
            }
            metadata_bytes = json.dumps(metadata).encode('utf-8')
            metadata_length = len(metadata_bytes).to_bytes(2, 'big')
            
            prepared_data = metadata_length + metadata_bytes + ciphertext
        else:
            # No encryption
            metadata = {
                'encrypted': False,
                'error_correction': self.error_correction is not None
            }
            metadata_bytes = json.dumps(metadata).encode('utf-8')
            metadata_length = len(metadata_bytes).to_bytes(2, 'big')
            
            prepared_data = metadata_length + metadata_bytes + data_with_length
        
        # Apply error correction
        if self.error_correction:
            prepared_data = self.error_correction.encode_blocks(prepared_data)
        
        return prepared_data
    
    def _extract_data(self, prepared_data: bytes, password: str) -> bytes:
        """
        Extract original message from prepared data.
        
        Args:
            prepared_data: Prepared data bytes
            password: Password for decryption
            
        Returns:
            Original message bytes
        """
        # Apply error correction if enabled
        if self.error_correction:
            try:
                corrected_data = self.error_correction.decode_blocks(prepared_data)
            except ValueError as e:
                logger.error(f"Error correction failed: {e}")
                # Try without error correction
                corrected_data = prepared_data
        else:
            corrected_data = prepared_data
        
        # Extract metadata length
        if len(corrected_data) < 2:
            raise ValueError("Data too short to contain metadata")
        
        metadata_length = int.from_bytes(corrected_data[:2], 'big')
        
        if len(corrected_data) < 2 + metadata_length:
            raise ValueError("Data too short to contain metadata")
        
        # Extract metadata
        metadata_bytes = corrected_data[2:2+metadata_length]
        payload = corrected_data[2+metadata_length:]
        
        try:
            metadata = json.loads(metadata_bytes.decode('utf-8'))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.error(f"Failed to parse metadata: {e}")
            logger.debug(f"Metadata bytes: {metadata_bytes[:50]}...")  # Show first 50 bytes
            raise ValueError("Invalid metadata format")
        
        # Handle encryption
        if metadata.get('encrypted', False):
            if not self.encryption:
                raise ValueError("Data is encrypted but encryption not enabled")
            
            # Extract salt and nonce
            salt = bytes.fromhex(metadata['salt'])
            nonce = bytes.fromhex(metadata['nonce'])
            
            # Decrypt
            decrypted_data = self.encryption.decrypt(payload, salt, nonce, password)
        else:
            decrypted_data = payload
        
        # Extract original message length and data
        if len(decrypted_data) < 4:
            raise ValueError("Decrypted data too short")
        
        message_length = int.from_bytes(decrypted_data[:4], 'big')
        
        if len(decrypted_data) < 4 + message_length:
            raise ValueError("Decrypted data shorter than expected")
        
        original_message = decrypted_data[4:4+message_length]
        
        return original_message
    
    def embed_message(self, 
                     mesh_path: str,
                     message: Union[str, bytes],
                     password: str,
                     output_path: Optional[str] = None) -> Union[trimesh.Trimesh, str]:
        """
        Embed message into 3D mesh.
        
        Args:
            mesh_path: Path to input mesh file
            message: Message to embed
            password: Password for encryption
            output_path: Output path (returns mesh if None)
            
        Returns:
            Stego mesh or output path
        """
        logger.info(f"Embedding message into {mesh_path}")
        
        # Load mesh
        mesh = load_mesh(mesh_path)
        
        # Prepare data
        prepared_data = self._prepare_data(message, password)
        data_bits = np.unpackbits(np.frombuffer(prepared_data, dtype=np.uint8))
        
        logger.info(f"Prepared data: {len(prepared_data)} bytes, {len(data_bits)} bits")
        
        # Check capacity
        capacity = self.method.get_capacity(mesh)
        if len(data_bits) > capacity:
            raise ValueError(f"Message too large: {len(data_bits)} bits > {capacity} capacity")
        
        # Store data length for extraction (simple approach)
        self._last_embedded_length = len(data_bits)
        
        # Embed data
        stego_mesh = self.method.embed(mesh, data_bits, password)
        
        # Save if output path provided
        if output_path:
            save_mesh(stego_mesh, output_path)
            logger.info(f"Stego mesh saved to {output_path}")
            return output_path
        else:
            return stego_mesh
    
    def extract_message(self,
                       stego_mesh_path: str,
                       password: str,
                       original_mesh_path: Optional[str] = None,
                       expected_length: Optional[int] = None) -> str:
        """
        Extract message from stego mesh.
        
        Args:
            stego_mesh_path: Path to stego mesh
            password: Password for decryption
            original_mesh_path: Path to original mesh (if needed)
            expected_length: Expected message length in bits
            
        Returns:
            Extracted message as string
        """
        logger.info(f"Extracting message from {stego_mesh_path}")
        
        # Load meshes
        stego_mesh = load_mesh(stego_mesh_path)
        original_mesh = load_mesh(original_mesh_path) if original_mesh_path else None
        
        # Use expected_length or estimate
        if expected_length is None:
            # Use stored length if available
            if hasattr(self, '_last_embedded_length'):
                expected_length = self._last_embedded_length
                logger.info(f"Using stored data length: {expected_length} bits")
            else:
                # Conservative estimate
                capacity_info = self.get_capacity(original_mesh_path or stego_mesh_path)
                expected_length = min(capacity_info['raw_capacity_bits'] // 2, 800)
                logger.warning(f"Estimating data length: {expected_length} bits")
        
        # Extract bits
        data_bits = self.method.extract(stego_mesh, original_mesh, password, expected_length)
        
        if len(data_bits) == 0:
            raise ValueError("No data extracted")
        
        # Convert bits to bytes
        if len(data_bits) % 8 != 0:
            padding = 8 - (len(data_bits) % 8)
            data_bits = np.concatenate([data_bits, np.zeros(padding, dtype=int)])
        
        data_bytes = np.packbits(data_bits).tobytes()
        
        # Extract original message
        try:
            original_message = self._extract_data(data_bytes, password)
            return original_message.decode('utf-8')
        except UnicodeDecodeError:
            # Return as hex if not valid UTF-8
            return original_message.hex()
        except Exception as e:
            logger.error(f"Message extraction failed: {e}")
            raise ValueError(f"Failed to extract message: {str(e)}")
    
    def get_capacity(self, mesh_path: str) -> Dict[str, int]:
        """
        Get embedding capacity for a mesh.
        
        Args:
            mesh_path: Path to mesh file
            
        Returns:
            Capacity information
        """
        mesh = load_mesh(mesh_path)
        
        # Raw capacity from method
        raw_capacity = self.method.get_capacity(mesh)
        
        # Account for overhead
        overhead_bits = 0
        
        # Metadata overhead (roughly 100 bytes)
        overhead_bits += 100 * 8
        
        # Error correction overhead
        if self.error_correction:
            # Estimate based on Reed-Solomon parameters
            overhead_multiplier = 1.15  # Roughly 15% overhead
            raw_capacity = int(raw_capacity / overhead_multiplier)
        
        # Encryption overhead (minimal for AES-GCM)
        if self.encryption:
            overhead_bits += 32 * 8  # Salt + nonce + auth tag
        
        effective_capacity = max(0, raw_capacity - overhead_bits)
        effective_bytes = effective_capacity // 8
        
        return {
            'raw_capacity_bits': raw_capacity,
            'effective_capacity_bits': effective_capacity,
            'effective_capacity_bytes': effective_bytes,
            'overhead_bits': overhead_bits,
            'max_message_chars': effective_bytes  # Assuming UTF-8
        }
    
    def evaluate_embedding(self,
                          original_mesh_path: str,
                          stego_mesh_path: str,
                          original_message: str,
                          extracted_message: str) -> Dict[str, Any]:
        """
        Comprehensive evaluation of an embedding.
        
        Args:
            original_mesh_path: Path to original mesh
            stego_mesh_path: Path to stego mesh
            original_message: Original message
            extracted_message: Extracted message
            
        Returns:
            Evaluation results
        """
        original_mesh = load_mesh(original_mesh_path)
        stego_mesh = load_mesh(stego_mesh_path)
        
        # Convert messages to bits for comparison
        original_bits = np.unpackbits(np.frombuffer(original_message.encode('utf-8'), dtype=np.uint8))
        extracted_bits = np.unpackbits(np.frombuffer(extracted_message.encode('utf-8'), dtype=np.uint8))
        
        # Pad to same length
        max_length = max(len(original_bits), len(extracted_bits))
        if len(original_bits) < max_length:
            original_bits = np.concatenate([original_bits, np.zeros(max_length - len(original_bits))])
        if len(extracted_bits) < max_length:
            extracted_bits = np.concatenate([extracted_bits, np.zeros(max_length - len(extracted_bits))])
        
        return self.evaluator.evaluate_embedding(
            original_mesh, stego_mesh, extracted_bits, original_bits
        )
    
    def test_robustness(self,
                       stego_mesh_path: str,
                       password: str,
                       original_message: str,
                       original_mesh_path: Optional[str] = None,
                       test_subset: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Test robustness against various attacks.
        
        Args:
            stego_mesh_path: Path to stego mesh
            password: Password for extraction
            original_message: Original embedded message
            original_mesh_path: Path to original mesh (if needed)
            test_subset: Subset of tests to run
            
        Returns:
            Robustness test results
        """
        stego_mesh = load_mesh(stego_mesh_path)
        original_mesh = load_mesh(original_mesh_path) if original_mesh_path else None
        
        # Convert message to bits
        original_bits = np.unpackbits(np.frombuffer(original_message.encode('utf-8'), dtype=np.uint8))
        
        # Define extractor function
        def extractor_func(mesh, **kwargs):
            return self.method.extract(mesh, original_mesh, password, len(original_bits))
        
        tester = RobustnessTester()
        return tester.test_robustness_suite(
            stego_mesh, extractor_func, original_bits, {}, test_subset
        )


def create_steganography_system(method: str = 'vertex_perturbation', **kwargs) -> Steganography3D:
    """
    Convenience function to create steganography system.
    
    Args:
        method: Embedding method
        **kwargs: Additional parameters
        
    Returns:
        Configured steganography system
    """
    return Steganography3D(method=method, **kwargs)


# Set up logging
def setup_logging(level: str = 'INFO'):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )