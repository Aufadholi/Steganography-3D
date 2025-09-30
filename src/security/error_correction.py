"""
Error correction using Reed-Solomon codes.
Provides robust error correction for embedded data.
"""

import numpy as np
from reedsolo import RSCodec, ReedSolomonError
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ErrorCorrection:
    """Reed-Solomon error correction for steganography."""
    
    def __init__(self, nsym: int = 32):
        """
        Initialize error correction.
        
        Args:
            nsym: Number of error correction symbols (default: 32 for RS(255,223))
        """
        self.nsym = nsym  # Error correction symbols
        self.codec = RSCodec(nsym)
        self.block_size = 255  # Standard RS block size
        self.data_size = self.block_size - nsym  # Actual data per block
    
    def encode(self, data: bytes) -> bytes:
        """
        Encode data with Reed-Solomon error correction.
        
        Args:
            data: Input data bytes
            
        Returns:
            Encoded data with error correction
        """
        try:
            # Encode the data
            encoded = self.codec.encode(data)
            return encoded
            
        except Exception as e:
            logger.error(f"Reed-Solomon encoding failed: {e}")
            raise ValueError(f"Error correction encoding failed: {str(e)}")
    
    def decode(self, encoded_data: bytes) -> bytes:
        """
        Decode data and correct errors using Reed-Solomon.
        
        Args:
            encoded_data: Encoded data with error correction
            
        Returns:
            Decoded data with errors corrected
            
        Raises:
            ValueError: If too many errors to correct
        """
        try:
            # Decode and correct errors
            decoded = self.codec.decode(encoded_data)
            return decoded[0]  # reedsolo returns (message, ecc)
            
        except ReedSolomonError as e:
            raise ValueError(f"Too many errors to correct: {str(e)}")
        except Exception as e:
            logger.error(f"Reed-Solomon decoding failed: {e}")
            raise ValueError(f"Error correction decoding failed: {str(e)}")
    
    def encode_blocks(self, data: bytes) -> bytes:
        """
        Encode data in blocks for large messages.
        
        Args:
            data: Input data bytes
            
        Returns:
            Encoded data as concatenated blocks
        """
        if len(data) == 0:
            return b''
        
        encoded_blocks = []
        
        # Process data in chunks
        for i in range(0, len(data), self.data_size):
            block = data[i:i + self.data_size]
            
            # Pad last block if necessary
            if len(block) < self.data_size:
                padding_length = self.data_size - len(block)
                block = block + bytes([padding_length] * padding_length)
            
            # Encode block
            encoded_block = self.encode(block)
            encoded_blocks.append(encoded_block)
        
        return b''.join(encoded_blocks)
    
    def decode_blocks(self, encoded_data: bytes) -> bytes:
        """
        Decode data from blocks.
        
        Args:
            encoded_data: Encoded data as concatenated blocks
            
        Returns:
            Decoded original data
        """
        if len(encoded_data) == 0:
            return b''
        
        if len(encoded_data) % self.block_size != 0:
            raise ValueError(f"Invalid encoded data length: {len(encoded_data)}")
        
        decoded_blocks = []
        
        # Process blocks
        for i in range(0, len(encoded_data), self.block_size):
            block = encoded_data[i:i + self.block_size]
            
            # Decode block
            try:
                decoded_block = self.decode(block)
                decoded_blocks.append(decoded_block)
            except ValueError as e:
                logger.warning(f"Failed to decode block {i//self.block_size}: {e}")
                # Return corrupted block as-is or zeros
                decoded_blocks.append(b'\x00' * self.data_size)
        
        # Concatenate and remove padding from last block
        result = b''.join(decoded_blocks)
        
        if result:
            # Check for padding in last block
            last_byte = result[-1]
            if last_byte <= self.data_size:
                # Verify padding
                padding_start = len(result) - last_byte
                if result[padding_start:] == bytes([last_byte] * last_byte):
                    result = result[:padding_start]
        
        return result
    
    def get_overhead(self, data_length: int) -> int:
        """
        Calculate error correction overhead for given data length.
        
        Args:
            data_length: Length of original data
            
        Returns:
            Additional bytes needed for error correction
        """
        num_blocks = (data_length + self.data_size - 1) // self.data_size
        total_encoded_length = num_blocks * self.block_size
        return total_encoded_length - data_length
    
    def get_capacity(self, max_length: int) -> int:
        """
        Calculate maximum data capacity for given total length.
        
        Args:
            max_length: Maximum total length including error correction
            
        Returns:
            Maximum original data length
        """
        max_blocks = max_length // self.block_size
        return max_blocks * self.data_size
    
    def test_error_correction(self, data: bytes, 
                            error_positions: list = None,
                            error_values: list = None) -> Tuple[bool, bytes]:
        """
        Test error correction by introducing errors.
        
        Args:
            data: Original data
            error_positions: Positions to corrupt (random if None)
            error_values: Error values to introduce (random if None)
            
        Returns:
            Tuple of (success, corrected_data)
        """
        # Encode data
        encoded = self.encode_blocks(data)
        
        # Introduce errors
        corrupted = bytearray(encoded)
        
        if error_positions is None:
            # Random error positions (up to half of correction capacity)
            max_errors = self.nsym // 2
            num_errors = min(max_errors, len(corrupted))
            error_positions = np.random.choice(len(corrupted), 
                                             size=num_errors, 
                                             replace=False)
        
        if error_values is None:
            error_values = np.random.randint(1, 256, size=len(error_positions))
        
        for pos, val in zip(error_positions, error_values):
            if pos < len(corrupted):
                corrupted[pos] = (corrupted[pos] + val) % 256
        
        # Try to correct
        try:
            corrected = self.decode_blocks(bytes(corrupted))
            success = corrected == data
            return success, corrected
        except ValueError:
            return False, b''


def test_error_correction():
    """Test error correction functionality."""
    print("Testing Reed-Solomon error correction...")
    
    # Test data
    test_data = b"This is a test message for Reed-Solomon error correction. " * 5
    print(f"Original data length: {len(test_data)}")
    
    # Initialize error correction
    ecc = ErrorCorrection(nsym=32)  # Can correct up to 16 errors per block
    
    # Test encoding/decoding without errors
    encoded = ecc.encode_blocks(test_data)
    print(f"Encoded data length: {len(encoded)}")
    print(f"Overhead: {len(encoded) - len(test_data)} bytes")
    
    decoded = ecc.decode_blocks(encoded)
    print(f"Decoding without errors: {decoded == test_data}")
    
    # Test with errors
    print("\nTesting error correction with random errors...")
    
    for num_errors in [1, 5, 10, 15, 20]:
        print(f"\nTesting with {num_errors} errors:")
        
        # Run multiple trials
        success_count = 0
        num_trials = 5
        
        for trial in range(num_trials):
            # Introduce random errors
            corrupted = bytearray(encoded)
            error_positions = np.random.choice(len(corrupted), 
                                             size=min(num_errors, len(corrupted)), 
                                             replace=False)
            
            for pos in error_positions:
                corrupted[pos] = (corrupted[pos] + np.random.randint(1, 256)) % 256
            
            # Try to correct
            try:
                corrected = ecc.decode_blocks(bytes(corrupted))
                if corrected == test_data:
                    success_count += 1
            except ValueError:
                pass
        
        success_rate = success_count / num_trials
        print(f"  Success rate: {success_rate:.1%} ({success_count}/{num_trials})")
    
    # Test capacity calculations
    print(f"\nError correction overhead for 1000 bytes: {ecc.get_overhead(1000)} bytes")
    print(f"Maximum data capacity for 1000 total bytes: {ecc.get_capacity(1000)} bytes")


if __name__ == "__main__":
    test_error_correction()