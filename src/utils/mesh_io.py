"""
Mesh I/O utilities for loading and saving 3D mesh files.
Supports .obj and .ply formats with robust error handling.
"""

import numpy as np
import trimesh
import meshio
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class MeshIO:
    """Handles loading and saving of 3D mesh files."""
    
    @staticmethod
    def load_mesh(file_path: str) -> trimesh.Trimesh:
        """
        Load a mesh from file (.obj, .ply, etc.).
        
        Args:
            file_path: Path to mesh file
            
        Returns:
            trimesh.Trimesh object
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format not supported or corrupted
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Mesh file not found: {file_path}")
        
        try:
            # Try with trimesh first (handles .obj well)
            if file_path.suffix.lower() in ['.obj', '.off', '.stl']:
                mesh = trimesh.load(str(file_path))
                if hasattr(mesh, 'vertices'):
                    return mesh
                else:
                    # Handle scene case
                    if hasattr(mesh, 'geometry'):
                        geom_name = list(mesh.geometry.keys())[0]
                        return mesh.geometry[geom_name]
            
            # Use meshio for .ply and other formats
            mesh_data = meshio.read(str(file_path))
            vertices = mesh_data.points
            
            # Extract faces (triangles)
            faces = None
            for cell_type, cell_data in mesh_data.cells:
                if cell_type == 'triangle':
                    faces = cell_data
                    break
                elif cell_type == 'quad':
                    # Convert quads to triangles
                    quads = cell_data
                    faces = np.concatenate([
                        quads[:, [0, 1, 2]],
                        quads[:, [0, 2, 3]]
                    ])
                    break
            
            if faces is None:
                raise ValueError("No triangular faces found in mesh")
            
            # Create trimesh object
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            
            # Add additional attributes if available
            if hasattr(mesh_data, 'point_data'):
                for key, data in mesh_data.point_data.items():
                    mesh.vertex_attributes[key] = data
            
            return mesh
            
        except Exception as e:
            raise ValueError(f"Failed to load mesh from {file_path}: {str(e)}")
    
    @staticmethod
    def save_mesh(mesh: trimesh.Trimesh, file_path: str, 
                  preserve_attributes: bool = True) -> None:
        """
        Save mesh to file.
        
        Args:
            mesh: trimesh.Trimesh object to save
            file_path: Output file path
            preserve_attributes: Whether to save vertex attributes
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # For .obj files, use trimesh directly
            if file_path.suffix.lower() == '.obj':
                mesh.export(str(file_path))
                return
            
            # For other formats, use meshio
            cells = [("triangle", mesh.faces)]
            
            # Prepare point data (vertex attributes)
            point_data = {}
            if preserve_attributes and hasattr(mesh, 'vertex_attributes'):
                for key, data in mesh.vertex_attributes.items():
                    if isinstance(data, np.ndarray) and len(data) == len(mesh.vertices):
                        point_data[key] = data
            
            # Add vertex normals if available
            if hasattr(mesh, 'vertex_normals') and mesh.vertex_normals is not None:
                point_data['normals'] = mesh.vertex_normals
            
            mesh_data = meshio.Mesh(
                points=mesh.vertices,
                cells=cells,
                point_data=point_data if point_data else None
            )
            
            meshio.write(str(file_path), mesh_data)
            
        except Exception as e:
            raise ValueError(f"Failed to save mesh to {file_path}: {str(e)}")
    
    @staticmethod
    def get_mesh_info(mesh: trimesh.Trimesh) -> Dict[str, Any]:
        """
        Get comprehensive information about a mesh.
        
        Args:
            mesh: trimesh.Trimesh object
            
        Returns:
            Dictionary with mesh information
        """
        info = {
            'num_vertices': len(mesh.vertices),
            'num_faces': len(mesh.faces),
            'is_watertight': mesh.is_watertight,
            'is_valid': getattr(mesh, 'is_valid', True),  # Safe fallback
            'bounding_box': {
                'min': mesh.bounds[0].tolist(),
                'max': mesh.bounds[1].tolist(),
                'size': mesh.bounding_box.extents.tolist()
            },
            'volume': mesh.volume if mesh.is_watertight else None,
            'surface_area': mesh.area,
            'has_vertex_normals': hasattr(mesh, 'vertex_normals') and mesh.vertex_normals is not None,
            'has_face_normals': hasattr(mesh, 'face_normals') and mesh.face_normals is not None,
            'vertex_attributes': list(mesh.vertex_attributes.keys()) if hasattr(mesh, 'vertex_attributes') else []
        }
        
        return info
    
    @staticmethod
    def validate_mesh(mesh: trimesh.Trimesh) -> Tuple[bool, str]:
        """
        Validate mesh for steganography operations.
        
        Args:
            mesh: trimesh.Trimesh object
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if len(mesh.vertices) == 0:
            return False, "Mesh has no vertices"
        
        if len(mesh.faces) == 0:
            return False, "Mesh has no faces"
        
        if len(mesh.vertices) < 100:
            return False, "Mesh too small for steganography (< 100 vertices)"
        
        # Check for degenerate faces
        face_areas = mesh.area_faces
        if np.any(face_areas <= 0):
            return False, "Mesh contains degenerate faces"
        
        # Check for isolated vertices
        vertex_degree = np.zeros(len(mesh.vertices))
        for face in mesh.faces:
            vertex_degree[face] += 1
        
        isolated_vertices = np.sum(vertex_degree == 0)
        if isolated_vertices > 0:
            logger.warning(f"Mesh has {isolated_vertices} isolated vertices")
        
        return True, "Mesh is valid for steganography"


def load_mesh(file_path: str) -> trimesh.Trimesh:
    """Convenience function to load a mesh."""
    return MeshIO.load_mesh(file_path)


def save_mesh(mesh: trimesh.Trimesh, file_path: str) -> None:
    """Convenience function to save a mesh."""
    return MeshIO.save_mesh(mesh, file_path)