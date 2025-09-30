"""
Unit tests for the 3D steganography system.
"""

import unittest
import numpy as np
import trimesh
import tempfile
import os
from pathlib import Path

# Add src to path for testing
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from steganography import Steganography3D
from utils import save_mesh, load_mesh, QIM
from security import SecureEncryption, ErrorCorrection, SecureRandom
from methods import VertexPerturbationEmbedder, SpectralQIMEmbedder, AttributeEmbedder


class TestQIM(unittest.TestCase):
    """Test QIM implementation."""
    
    def test_basic_qim(self):
        """Test basic QIM embedding and extraction."""
        qim = QIM(delta=0.1)
        
        # Test single bit
        original_value = 1.0
        bit = 1
        
        modified_value = qim.embed_bit(original_value, bit)
        extracted_bit = qim.extract_bit(modified_value)
        
        self.assertEqual(extracted_bit, bit)
    
    def test_qim_arrays(self):
        """Test QIM with arrays."""
        qim = QIM(delta=0.1)
        
        values = np.array([1.0, 2.5, -0.3, 10.7])
        bits = np.array([1, 0, 1, 0])
        
        modified_values = qim.embed_bits(values, bits)
        extracted_bits = qim.extract_bits(modified_values)
        
        np.testing.assert_array_equal(extracted_bits, bits)
    
    def test_qim_with_noise(self):
        """Test QIM robustness to noise."""
        qim = QIM(delta=0.05)
        
        values = np.random.randn(100)
        bits = np.random.randint(0, 2, 100)
        
        modified_values = qim.embed_bits(values, bits)
        
        # Add small noise
        noise = np.random.normal(0, 0.01, 100)
        noisy_values = modified_values + noise
        
        extracted_bits = qim.extract_bits(noisy_values)
        
        # Should have low error rate
        ber = np.mean(bits != extracted_bits)
        self.assertLess(ber, 0.1)


class TestSecurity(unittest.TestCase):
    """Test security components."""
    
    def test_encryption(self):
        """Test encryption and decryption."""
        enc = SecureEncryption()
        
        plaintext = b"Test message for encryption"
        password = "test_password"
        
        # Encrypt
        ciphertext, salt, nonce = enc.encrypt(plaintext, password)
        
        # Decrypt
        decrypted = enc.decrypt(ciphertext, salt, nonce, password)
        
        self.assertEqual(decrypted, plaintext)
    
    def test_wrong_password(self):
        """Test decryption with wrong password."""
        enc = SecureEncryption()
        
        plaintext = b"Test message"
        password = "correct_password"
        wrong_password = "wrong_password"
        
        ciphertext, salt, nonce = enc.encrypt(plaintext, password)
        
        with self.assertRaises(ValueError):
            enc.decrypt(ciphertext, salt, nonce, wrong_password)
    
    def test_error_correction(self):
        """Test error correction."""
        ecc = ErrorCorrection(nsym=16)  # Can correct up to 8 errors
        
        data = b"Test data for error correction" * 3
        
        # Encode
        encoded = ecc.encode_blocks(data)
        
        # Decode without errors
        decoded = ecc.decode_blocks(encoded)
        self.assertEqual(decoded, data)
        
        # Introduce errors and test correction
        corrupted = bytearray(encoded)
        error_positions = [10, 20, 30, 40, 50]  # 5 errors (within correction capacity)
        
        for pos in error_positions:
            if pos < len(corrupted):
                corrupted[pos] = (corrupted[pos] + 100) % 256
        
        # Should still decode correctly
        corrected = ecc.decode_blocks(bytes(corrupted))
        self.assertEqual(corrected, data)
    
    def test_secure_random(self):
        """Test secure random generator."""
        rng = SecureRandom()
        
        # Test different random functions
        int_val = rng.randint(1, 100)
        self.assertTrue(1 <= int_val <= 100)
        
        float_val = rng.random_float()
        self.assertTrue(0 <= float_val < 1)
        
        # Test choice
        sequence = [1, 2, 3, 4, 5]
        choice = rng.choice(sequence)
        self.assertIn(choice, sequence)
        
        # Test shuffle
        test_list = [1, 2, 3, 4, 5]
        original = test_list.copy()
        rng.shuffle(test_list)
        
        # Should have same elements
        self.assertEqual(sorted(test_list), sorted(original))


class TestMeshOperations(unittest.TestCase):
    """Test mesh operations."""
    
    def setUp(self):
        """Set up test mesh."""
        self.mesh = trimesh.creation.icosphere(subdivisions=1)
    
    def test_mesh_loading(self):
        """Test mesh loading and saving."""
        with tempfile.NamedTemporaryFile(suffix='.obj', delete=False) as f:
            temp_path = f.name
        
        try:
            # Save mesh
            save_mesh(self.mesh, temp_path)
            self.assertTrue(os.path.exists(temp_path))
            
            # Load mesh
            loaded_mesh = load_mesh(temp_path)
            
            # Check basic properties
            self.assertEqual(len(loaded_mesh.vertices), len(self.mesh.vertices))
            self.assertEqual(len(loaded_mesh.faces), len(self.mesh.faces))
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_mesh_operations(self):
        """Test mesh geometric operations."""
        from utils.mesh_ops import MeshOperations
        
        # Test vertex normals computation
        normals = MeshOperations.compute_vertex_normals(self.mesh)
        self.assertEqual(normals.shape, (len(self.mesh.vertices), 3))
        
        # Test curvature computation
        curvatures = MeshOperations.compute_vertex_curvature(self.mesh)
        self.assertEqual(len(curvatures), len(self.mesh.vertices))
        self.assertTrue(np.all(curvatures >= 0))
        
        # Test vertex selection
        stable_vertices = MeshOperations.select_stable_vertices(self.mesh)
        self.assertTrue(len(stable_vertices) > 0)
        self.assertTrue(len(stable_vertices) <= len(self.mesh.vertices))


class TestEmbeddingMethods(unittest.TestCase):
    """Test embedding methods."""
    
    def setUp(self):
        """Set up test data."""
        self.mesh = trimesh.creation.icosphere(subdivisions=2)
        self.message = "Test message"
        self.password = "test_password"
        self.test_bits = np.array([1, 0, 1, 1, 0, 0, 1, 0] * 5)  # 40 bits
    
    def test_vertex_perturbation(self):
        """Test vertex perturbation method."""
        embedder = VertexPerturbationEmbedder(base_displacement=0.001)
        
        # Check capacity
        capacity = embedder.get_capacity(self.mesh)
        self.assertGreater(capacity, 0)
        
        if len(self.test_bits) <= capacity:
            # Embed
            stego_mesh = embedder.embed(self.mesh, self.test_bits, self.password)
            
            # Extract
            extracted_bits = embedder.extract(stego_mesh, self.mesh, self.password, len(self.test_bits))
            
            # Check accuracy
            ber = np.mean(self.test_bits != extracted_bits)
            self.assertLess(ber, 0.1)  # Should have low error rate
    
    def test_spectral_qim(self):
        """Test spectral QIM method."""
        embedder = SpectralQIMEmbedder(num_eigenvectors=20)
        
        # Check capacity
        capacity = embedder.get_capacity(self.mesh)
        self.assertGreater(capacity, 0)
        
        # Use smaller bit array for spectral method
        small_bits = self.test_bits[:min(len(self.test_bits), capacity)]
        
        if len(small_bits) > 0:
            # Embed
            stego_mesh = embedder.embed(self.mesh, small_bits, self.password)
            
            # Extract (requires original mesh)
            extracted_bits = embedder.extract(stego_mesh, self.mesh, self.password, len(small_bits))
            
            # Check accuracy
            ber = np.mean(small_bits != extracted_bits)
            self.assertLess(ber, 0.2)  # Spectral methods may have slightly higher error
    
    def test_attribute_embedding(self):
        """Test attribute embedding method.""" 
        embedder = AttributeEmbedder(redundancy_factor=2)
        
        # Check capacity
        capacity = embedder.get_capacity(self.mesh)
        self.assertGreater(capacity, 0)
        
        # Use smaller bit array
        small_bits = self.test_bits[:min(len(self.test_bits), capacity)]
        
        if len(small_bits) > 0:
            # Embed
            stego_mesh = embedder.embed(self.mesh, small_bits, self.password)
            
            # Extract
            extracted_bits = embedder.extract(stego_mesh, self.password, len(small_bits))
            
            # Check accuracy
            ber = np.mean(small_bits != extracted_bits)
            self.assertLess(ber, 0.1)


class TestSteganographySystem(unittest.TestCase):
    """Test complete steganography system."""
    
    def setUp(self):
        """Set up test data."""
        self.mesh = trimesh.creation.icosphere(subdivisions=2)
        self.temp_dir = tempfile.mkdtemp()
        self.mesh_path = os.path.join(self.temp_dir, "test_mesh.obj")
        save_mesh(self.mesh, self.mesh_path)
        
        self.message = "Hello, steganography world!"
        self.password = "secure_password_123"
    
    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_basic_embedding_extraction(self):
        """Test basic message embedding and extraction."""
        stego = Steganography3D(method='vertex_perturbation')
        
        # Check capacity
        capacity = stego.get_capacity(self.mesh_path)
        self.assertGreater(capacity['effective_capacity_bytes'], len(self.message))
        
        # Embed
        stego_path = os.path.join(self.temp_dir, "stego.obj")
        stego.embed_message(self.mesh_path, self.message, self.password, stego_path)
        self.assertTrue(os.path.exists(stego_path))
        
        # Extract
        extracted = stego.extract_message(stego_path, self.password, self.mesh_path)
        self.assertEqual(extracted, self.message)
    
    def test_different_methods(self):
        """Test different embedding methods."""
        methods = ['vertex_perturbation', 'attribute_embedding']
        
        for method in methods:
            with self.subTest(method=method):
                stego = Steganography3D(method=method)
                
                # Check if message fits
                capacity = stego.get_capacity(self.mesh_path)
                if capacity['effective_capacity_bytes'] >= len(self.message):
                    
                    stego_path = os.path.join(self.temp_dir, f"stego_{method}.obj")
                    
                    # Embed and extract
                    stego.embed_message(self.mesh_path, self.message, self.password, stego_path)
                    extracted = stego.extract_message(stego_path, self.password, self.mesh_path)
                    
                    self.assertEqual(extracted, self.message)
    
    def test_security_features(self):
        """Test encryption and error correction."""
        # With security
        stego_secure = Steganography3D(
            method='vertex_perturbation',
            encryption=True,
            error_correction=True
        )
        
        stego_path = os.path.join(self.temp_dir, "secure_stego.obj")
        stego_secure.embed_message(self.mesh_path, self.message, self.password, stego_path)
        
        # Correct password
        extracted = stego_secure.extract_message(stego_path, self.password, self.mesh_path)
        self.assertEqual(extracted, self.message)
        
        # Wrong password should fail
        with self.assertRaises(ValueError):
            stego_secure.extract_message(stego_path, "wrong_password", self.mesh_path)
        
        # Without security
        stego_basic = Steganography3D(
            method='vertex_perturbation',
            encryption=False,
            error_correction=False
        )
        
        basic_path = os.path.join(self.temp_dir, "basic_stego.obj")
        stego_basic.embed_message(self.mesh_path, self.message, self.password, basic_path)
        extracted_basic = stego_basic.extract_message(basic_path, self.password, self.mesh_path)
        
        self.assertEqual(extracted_basic, self.message)
    
    def test_evaluation(self):
        """Test evaluation functionality."""
        stego = Steganography3D(method='vertex_perturbation')
        
        stego_path = os.path.join(self.temp_dir, "eval_stego.obj")
        stego.embed_message(self.mesh_path, self.message, self.password, stego_path)
        extracted = stego.extract_message(stego_path, self.password, self.mesh_path)
        
        # Evaluate
        evaluation = stego.evaluate_embedding(self.mesh_path, stego_path, self.message, extracted)
        
        # Check evaluation structure
        self.assertIn('geometric', evaluation)
        self.assertIn('data_fidelity', evaluation)
        self.assertIn('overall_quality', evaluation)
        
        # Check that extraction was successful
        if extracted == self.message:
            self.assertEqual(evaluation['data_fidelity']['bit_error_rate'], 0.0)


if __name__ == '__main__':
    # Set up logging for tests
    import logging
    logging.basicConfig(level=logging.WARNING)
    
    # Run tests
    unittest.main(verbosity=2)