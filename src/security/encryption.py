"""
Encryption utilities for secure steganography.
Implements AES-GCM encryption with PBKDF2 key derivation.
"""

import os
import hashlib
from typing import Tuple, Optional
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
import logging

logger = logging.getLogger(__name__)


class SecureEncryption:
    """Handles AES-GCM encryption with secure key derivation."""
    
    # Constants for key derivation
    KEY_LENGTH = 32  # 256 bits
    SALT_LENGTH = 16  # 128 bits
    NONCE_LENGTH = 12  # 96 bits for GCM
    ITERATIONS = 100000  # PBKDF2 iterations
    
    def __init__(self):
        """Initialize encryption handler."""
        pass
    
    def derive_key(self, password: str, salt: bytes) -> bytes:
        """
        Derive encryption key from password using PBKDF2.
        
        Args:
            password: User password
            salt: Random salt bytes
            
        Returns:
            Derived key bytes
        """
        password_bytes = password.encode('utf-8')
        
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=self.KEY_LENGTH,
            salt=salt,
            iterations=self.ITERATIONS,
        )
        
        key = kdf.derive(password_bytes)
        return key
    
    def encrypt(self, plaintext: bytes, password: str) -> Tuple[bytes, bytes, bytes]:
        """
        Encrypt plaintext using AES-GCM.
        
        Args:
            plaintext: Data to encrypt
            password: User password
            
        Returns:
            Tuple of (ciphertext, salt, nonce)
        """
        # Generate random salt and nonce
        salt = os.urandom(self.SALT_LENGTH)
        nonce = os.urandom(self.NONCE_LENGTH)
        
        # Derive key
        key = self.derive_key(password, salt)
        
        # Encrypt using AES-GCM
        aesgcm = AESGCM(key)
        ciphertext = aesgcm.encrypt(nonce, plaintext, None)
        
        return ciphertext, salt, nonce
    
    def decrypt(self, ciphertext: bytes, salt: bytes, nonce: bytes, 
                password: str) -> bytes:
        """
        Decrypt ciphertext using AES-GCM.
        
        Args:
            ciphertext: Encrypted data
            salt: Salt used for key derivation
            nonce: Nonce used for encryption
            password: User password
            
        Returns:
            Decrypted plaintext
            
        Raises:
            ValueError: If decryption fails (wrong password/corrupted data)
        """
        try:
            # Derive key
            key = self.derive_key(password, salt)
            
            # Decrypt using AES-GCM
            aesgcm = AESGCM(key)
            plaintext = aesgcm.decrypt(nonce, ciphertext, None)
            
            return plaintext
            
        except Exception as e:
            raise ValueError(f"Decryption failed: {str(e)}")
    
    def compute_hash(self, data: bytes) -> bytes:
        """
        Compute SHA-256 hash of data.
        
        Args:
            data: Input data
            
        Returns:
            SHA-256 hash bytes
        """
        hasher = hashlib.sha256()
        hasher.update(data)
        return hasher.digest()
    
    def verify_hash(self, data: bytes, expected_hash: bytes) -> bool:
        """
        Verify data integrity using hash.
        
        Args:
            data: Data to verify
            expected_hash: Expected hash
            
        Returns:
            True if hash matches
        """
        computed_hash = self.compute_hash(data)
        return computed_hash == expected_hash


class SecureRandom:
    """Cryptographically secure random number generator."""
    
    def __init__(self, seed: Optional[bytes] = None):
        """
        Initialize secure random generator.
        
        Args:
            seed: Optional seed for reproducibility (for testing only)
        """
        if seed is not None:
            # For testing purposes only - not cryptographically secure
            import random
            random.seed(int.from_bytes(seed[:4], 'big'))
            self._use_system_random = False
        else:
            self._use_system_random = True
    
    def randint(self, min_val: int, max_val: int) -> int:
        """
        Generate random integer in range [min_val, max_val].
        
        Args:
            min_val: Minimum value (inclusive)
            max_val: Maximum value (inclusive)
            
        Returns:
            Random integer
        """
        if self._use_system_random:
            # Cryptographically secure
            range_size = max_val - min_val + 1
            random_bytes = os.urandom(4)
            random_int = int.from_bytes(random_bytes, 'big')
            return min_val + (random_int % range_size)
        else:
            # For testing only
            import random
            return random.randint(min_val, max_val)
    
    def random_float(self) -> float:
        """
        Generate random float in range [0, 1).
        
        Returns:
            Random float
        """
        if self._use_system_random:
            random_bytes = os.urandom(8)
            random_int = int.from_bytes(random_bytes, 'big')
            return random_int / (2**64)
        else:
            import random
            return random.random()
    
    def choice(self, sequence):
        """
        Choose random element from sequence.
        
        Args:
            sequence: Sequence to choose from
            
        Returns:
            Random element
        """
        if len(sequence) == 0:
            raise ValueError("Cannot choose from empty sequence")
        
        index = self.randint(0, len(sequence) - 1)
        return sequence[index]
    
    def shuffle(self, sequence):
        """
        Shuffle sequence in place using secure random.
        
        Args:
            sequence: Sequence to shuffle
        """
        for i in range(len(sequence) - 1, 0, -1):
            j = self.randint(0, i)
            sequence[i], sequence[j] = sequence[j], sequence[i]
    
    def generate_permutation(self, n: int) -> list:
        """
        Generate random permutation of integers 0 to n-1.
        
        Args:
            n: Size of permutation
            
        Returns:
            Random permutation as list
        """
        perm = list(range(n))
        self.shuffle(perm)
        return perm


def test_encryption():
    """Test encryption functionality."""
    print("Testing encryption...")
    
    # Test data
    plaintext = b"This is a secret message for steganography testing!"
    password = "test_password_123"
    
    # Initialize encryption
    enc = SecureEncryption()
    
    # Encrypt
    ciphertext, salt, nonce = enc.encrypt(plaintext, password)
    print(f"Plaintext length: {len(plaintext)}")
    print(f"Ciphertext length: {len(ciphertext)}")
    print(f"Salt length: {len(salt)}")
    print(f"Nonce length: {len(nonce)}")
    
    # Decrypt with correct password
    try:
        decrypted = enc.decrypt(ciphertext, salt, nonce, password)
        print(f"Decryption successful: {decrypted == plaintext}")
        print(f"Decrypted: {decrypted.decode('utf-8')}")
    except Exception as e:
        print(f"Decryption failed: {e}")
    
    # Try with wrong password
    try:
        decrypted_wrong = enc.decrypt(ciphertext, salt, nonce, "wrong_password")
        print("ERROR: Decryption should have failed with wrong password!")
    except ValueError:
        print("Correctly failed with wrong password")
    
    # Test hash verification
    data_hash = enc.compute_hash(plaintext)
    print(f"Hash verification: {enc.verify_hash(plaintext, data_hash)}")
    
    # Test secure random
    print("\nTesting secure random...")
    rng = SecureRandom()
    
    random_ints = [rng.randint(1, 100) for _ in range(10)]
    print(f"Random integers: {random_ints}")
    
    random_floats = [rng.random_float() for _ in range(5)]
    print(f"Random floats: {random_floats}")
    
    test_list = list(range(10))
    rng.shuffle(test_list)
    print(f"Shuffled list: {test_list}")


if __name__ == "__main__":
    test_encryption()