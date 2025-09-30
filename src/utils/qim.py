"""
Quantization Index Modulation (QIM) implementation.
Provides robust bit embedding and extraction using quantization.
"""

import numpy as np
from typing import Union, Tuple
import logging

logger = logging.getLogger(__name__)


class QIM:
    """Quantization Index Modulation for robust steganography."""
    
    def __init__(self, delta: float = 0.01, dither: bool = True):
        """
        Initialize QIM encoder/decoder.
        
        Args:
            delta: Quantization step size
            dither: Whether to use dithering for better security
        """
        self.delta = delta
        self.dither = dither
        self.dither_offset = delta / 4.0 if dither else 0.0
    
    def embed_bit(self, value: float, bit: int, key_offset: float = 0.0) -> float:
        """
        Embed a single bit into a value using QIM.
        
        Args:
            value: Original value
            bit: Bit to embed (0 or 1)
            key_offset: Random offset for security
            
        Returns:
            Modified value with embedded bit
        """
        if bit not in [0, 1]:
            raise ValueError("Bit must be 0 or 1")
        
        # Apply key-dependent offset
        shifted_value = value + key_offset
        
        # Quantize to nearest multiple of delta
        quantized = np.round(shifted_value / self.delta) * self.delta
        
        # Determine which quantization bin to use based on bit
        if bit == 0:
            # Even quantization bins
            if np.round(quantized / self.delta) % 2 != 0:
                # Currently odd, move to nearest even
                if shifted_value > quantized:
                    quantized += self.delta
                else:
                    quantized -= self.delta
        else:
            # Odd quantization bins
            if np.round(quantized / self.delta) % 2 == 0:
                # Currently even, move to nearest odd
                if shifted_value > quantized:
                    quantized += self.delta
                else:
                    quantized -= self.delta
        
        # Add dither for security
        if self.dither:
            dither_sign = 1 if np.random.random() > 0.5 else -1
            quantized += dither_sign * self.dither_offset
        
        # Remove key offset
        result = quantized - key_offset
        
        return result
    
    def extract_bit(self, value: float, key_offset: float = 0.0) -> int:
        """
        Extract embedded bit from a value using QIM.
        
        Args:
            value: Modified value
            key_offset: Random offset used during embedding
            
        Returns:
            Extracted bit (0 or 1)
        """
        # Apply key offset
        shifted_value = value + key_offset
        
        # Find nearest quantization level
        quantization_index = np.round(shifted_value / self.delta)
        
        # Extract bit based on parity of quantization index
        bit = int(quantization_index) % 2
        
        return bit
    
    def embed_bits(self, values: np.ndarray, bits: np.ndarray, 
                   key_offsets: np.ndarray = None) -> np.ndarray:
        """
        Embed multiple bits into values using QIM.
        
        Args:
            values: Array of original values
            bits: Array of bits to embed
            key_offsets: Array of key-dependent offsets
            
        Returns:
            Array of modified values
        """
        if len(values) != len(bits):
            raise ValueError("Values and bits arrays must have same length")
        
        if key_offsets is None:
            key_offsets = np.zeros_like(values)
        
        result = np.zeros_like(values)
        
        for i in range(len(values)):
            result[i] = self.embed_bit(values[i], bits[i], key_offsets[i])
        
        return result
    
    def extract_bits(self, values: np.ndarray, 
                     key_offsets: np.ndarray = None) -> np.ndarray:
        """
        Extract multiple bits from values using QIM.
        
        Args:
            values: Array of modified values
            key_offsets: Array of key-dependent offsets
            
        Returns:
            Array of extracted bits
        """
        if key_offsets is None:
            key_offsets = np.zeros_like(values)
        
        result = np.zeros(len(values), dtype=int)
        
        for i in range(len(values)):
            result[i] = self.extract_bit(values[i], key_offsets[i])
        
        return result
    
    @staticmethod
    def auto_compute_delta(values: np.ndarray, target_distortion: float = 0.001) -> float:
        """
        Automatically compute appropriate delta for given values.
        
        Args:
            values: Array of values to be modified
            target_distortion: Target relative distortion
            
        Returns:
            Recommended delta value
        """
        value_range = np.max(values) - np.min(values)
        if value_range == 0:
            return 0.001
        
        # Delta as fraction of value range
        delta = target_distortion * value_range
        
        # Ensure minimum delta
        delta = max(delta, 1e-6)
        
        return delta


class AdaptiveQIM(QIM):
    """Adaptive QIM that adjusts quantization step based on local properties."""
    
    def __init__(self, base_delta: float = 0.01, adaptation_factor: float = 2.0):
        """
        Initialize adaptive QIM.
        
        Args:
            base_delta: Base quantization step
            adaptation_factor: Factor for adaptation
        """
        super().__init__(base_delta, dither=True)
        self.base_delta = base_delta
        self.adaptation_factor = adaptation_factor
    
    def compute_adaptive_delta(self, value: float, sensitivity: float) -> float:
        """
        Compute adaptive delta based on local sensitivity.
        
        Args:
            value: Current value
            sensitivity: Local sensitivity measure (0-1)
            
        Returns:
            Adapted delta value
        """
        # Higher sensitivity = smaller delta (less distortion)
        adaptation = 1.0 / (1.0 + self.adaptation_factor * sensitivity)
        return self.base_delta * adaptation
    
    def embed_bit_adaptive(self, value: float, bit: int, sensitivity: float,
                          key_offset: float = 0.0) -> float:
        """
        Embed bit with adaptive quantization.
        
        Args:
            value: Original value
            bit: Bit to embed
            sensitivity: Local sensitivity (0-1)
            key_offset: Key-dependent offset
            
        Returns:
            Modified value
        """
        adaptive_delta = self.compute_adaptive_delta(value, sensitivity)
        
        # Temporarily set delta
        original_delta = self.delta
        self.delta = adaptive_delta
        
        try:
            result = self.embed_bit(value, bit, key_offset)
        finally:
            self.delta = original_delta
        
        return result
    
    def extract_bit_adaptive(self, value: float, sensitivity: float,
                           key_offset: float = 0.0) -> int:
        """
        Extract bit with adaptive quantization.
        
        Args:
            value: Modified value
            sensitivity: Local sensitivity (0-1)
            key_offset: Key-dependent offset
            
        Returns:
            Extracted bit
        """
        adaptive_delta = self.compute_adaptive_delta(value, sensitivity)
        
        # Temporarily set delta
        original_delta = self.delta
        self.delta = adaptive_delta
        
        try:
            result = self.extract_bit(value, key_offset)
        finally:
            self.delta = original_delta
        
        return result


def test_qim():
    """Test QIM implementation."""
    print("Testing QIM implementation...")
    
    # Test single bit embedding/extraction
    qim = QIM(delta=0.1)
    
    test_values = np.array([1.0, 2.5, -0.3, 10.7, 0.0])
    test_bits = np.array([1, 0, 1, 0, 1])
    
    # Embed bits
    modified_values = qim.embed_bits(test_values, test_bits)
    
    # Extract bits
    extracted_bits = qim.extract_bits(modified_values)
    
    print(f"Original values: {test_values}")
    print(f"Modified values: {modified_values}")
    print(f"Original bits: {test_bits}")
    print(f"Extracted bits: {extracted_bits}")
    print(f"Bit error rate: {np.mean(test_bits != extracted_bits)}")
    
    # Test with noise
    noise_std = 0.01
    noisy_values = modified_values + np.random.normal(0, noise_std, len(modified_values))
    noisy_extracted = qim.extract_bits(noisy_values)
    
    print(f"Noisy extracted bits: {noisy_extracted}")
    print(f"Noisy bit error rate: {np.mean(test_bits != noisy_extracted)}")


if __name__ == "__main__":
    test_qim()