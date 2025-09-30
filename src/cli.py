"""
Command-line interface for 3D steganography system.
"""

import click
import sys
from pathlib import Path
import json
import logging

from .steganography import Steganography3D, setup_logging
from .evaluation import SteganographyEvaluator, RobustnessTester


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--quiet', '-q', is_flag=True, help='Suppress most output')
def cli(verbose, quiet):
    """Advanced 3D Steganography System for mesh models."""
    if quiet:
        setup_logging('ERROR')
    elif verbose:
        setup_logging('DEBUG')
    else:
        setup_logging('INFO')


@cli.command()
@click.argument('mesh_file', type=click.Path(exists=True))
@click.argument('message', type=str)
@click.argument('password', type=str)
@click.option('--output', '-o', type=click.Path(), help='Output stego mesh file')
@click.option('--method', '-m', 
              type=click.Choice(['vertex_perturbation', 'spectral_qim', 'attribute_embedding']),
              default='vertex_perturbation', help='Embedding method')
@click.option('--no-encryption', is_flag=True, help='Disable encryption')
@click.option('--no-error-correction', is_flag=True, help='Disable error correction')
def embed(mesh_file, message, password, output, method, no_encryption, no_error_correction):
    """Embed a message into a 3D mesh."""
    try:
        # Initialize steganography system
        stego = Steganography3D(
            method=method,
            encryption=not no_encryption,
            error_correction=not no_error_correction
        )
        
        # Check capacity
        capacity_info = stego.get_capacity(mesh_file)
        message_size = len(message.encode('utf-8'))
        
        click.echo(f"Mesh capacity: {capacity_info['effective_capacity_bytes']} bytes")
        click.echo(f"Message size: {message_size} bytes")
        
        if message_size > capacity_info['effective_capacity_bytes']:
            click.echo(f"Error: Message too large for mesh capacity", err=True)
            sys.exit(1)
        
        # Set default output path if not provided
        if not output:
            mesh_path = Path(mesh_file)
            output = mesh_path.parent / f"{mesh_path.stem}_stego{mesh_path.suffix}"
        
        # Embed message
        click.echo(f"Embedding message using {method} method...")
        stego.embed_message(mesh_file, message, password, str(output))
        
        click.echo(f"✓ Message embedded successfully")
        click.echo(f"✓ Stego mesh saved to: {output}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('stego_mesh_file', type=click.Path(exists=True))
@click.argument('password', type=str)
@click.option('--original', '-r', type=click.Path(exists=True), 
              help='Original mesh file (required for some methods)')
@click.option('--method', '-m',
              type=click.Choice(['vertex_perturbation', 'spectral_qim', 'attribute_embedding']),
              default='vertex_perturbation', help='Extraction method')
@click.option('--length', '-l', type=int, help='Expected message length in bits')
@click.option('--output', '-o', type=click.Path(), help='Save extracted message to file')
def extract(stego_mesh_file, password, original, method, length, output):
    """Extract a message from a stego mesh."""
    try:
        # Initialize steganography system (same as embedding)
        stego = Steganography3D(method=method)
        
        # Extract message
        click.echo(f"Extracting message using {method} method...")
        message = stego.extract_message(stego_mesh_file, password, original, length)
        
        if output:
            # Save to file
            with open(output, 'w', encoding='utf-8') as f:
                f.write(message)
            click.echo(f"✓ Message extracted and saved to: {output}")
        else:
            # Print to console
            click.echo(f"✓ Extracted message:")
            click.echo(f"  {message}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('mesh_file', type=click.Path(exists=True))
@click.option('--method', '-m',
              type=click.Choice(['vertex_perturbation', 'spectral_qim', 'attribute_embedding']),
              default='vertex_perturbation', help='Method to check capacity for')
def capacity(mesh_file, method):
    """Check embedding capacity of a mesh."""
    try:
        stego = Steganography3D(method=method)
        capacity_info = stego.get_capacity(mesh_file)
        
        click.echo(f"Capacity Analysis for {mesh_file}")
        click.echo(f"Method: {method}")
        click.echo("-" * 50)
        click.echo(f"Raw capacity:       {capacity_info['raw_capacity_bits']:,} bits")
        click.echo(f"Effective capacity: {capacity_info['effective_capacity_bits']:,} bits")
        click.echo(f"Effective capacity: {capacity_info['effective_capacity_bytes']:,} bytes")
        click.echo(f"Overhead:          {capacity_info['overhead_bits']:,} bits")
        click.echo(f"Max message:       ~{capacity_info['max_message_chars']:,} characters")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('original_mesh', type=click.Path(exists=True))
@click.argument('stego_mesh', type=click.Path(exists=True))
@click.argument('original_message', type=str)
@click.argument('extracted_message', type=str)
@click.option('--output', '-o', type=click.Path(), help='Save evaluation to JSON file')
def evaluate(original_mesh, stego_mesh, original_message, extracted_message, output):
    """Evaluate steganography quality."""
    try:
        stego = Steganography3D()
        evaluation = stego.evaluate_embedding(
            original_mesh, stego_mesh, original_message, extracted_message
        )
        
        # Print evaluation report
        evaluator = SteganographyEvaluator()
        evaluator.print_evaluation_report(evaluation)
        
        # Save to file if requested
        if output:
            with open(output, 'w') as f:
                json.dump(evaluation, f, indent=2, default=str)
            click.echo(f"\n✓ Evaluation saved to: {output}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('stego_mesh', type=click.Path(exists=True))
@click.argument('password', type=str)
@click.argument('original_message', type=str)
@click.option('--original', '-r', type=click.Path(exists=True),
              help='Original mesh file')
@click.option('--method', '-m',
              type=click.Choice(['vertex_perturbation', 'spectral_qim', 'attribute_embedding']),
              default='vertex_perturbation', help='Method used for embedding')
@click.option('--tests', '-t', multiple=True,
              type=click.Choice(['translation', 'rotation', 'uniform_scaling', 
                               'anisotropic_scaling', 'noise', 'laplacian_smoothing',
                               'quantization', 'decimation']),
              help='Specific tests to run (default: all)')
@click.option('--output', '-o', type=click.Path(), help='Save results to JSON file')
def robustness(stego_mesh, password, original_message, original, method, tests, output):
    """Test robustness against attacks."""
    try:
        stego = Steganography3D(method=method)
        
        test_subset = list(tests) if tests else None
        results = stego.test_robustness(
            stego_mesh, password, original_message, original, test_subset
        )
        
        # Print robustness report
        tester = RobustnessTester()
        tester.print_robustness_report(results)
        
        # Save to file if requested
        if output:
            with open(output, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            click.echo(f"\n✓ Robustness results saved to: {output}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('mesh_file', type=click.Path(exists=True))
def info(mesh_file):
    """Display mesh information."""
    try:
        from .utils import load_mesh, MeshIO
        
        mesh = load_mesh(mesh_file)
        info = MeshIO.get_mesh_info(mesh)
        
        click.echo(f"Mesh Information: {mesh_file}")
        click.echo("-" * 50)
        click.echo(f"Vertices:      {info['num_vertices']:,}")
        click.echo(f"Faces:         {info['num_faces']:,}")
        click.echo(f"Watertight:    {info['is_watertight']}")
        click.echo(f"Valid:         {info['is_valid']}")
        click.echo(f"Surface Area:  {info['surface_area']:.3f}")
        
        if info['volume'] is not None:
            click.echo(f"Volume:        {info['volume']:.3f}")
        
        bbox = info['bounding_box']
        click.echo(f"Bounding Box:  {bbox['size'][0]:.3f} x {bbox['size'][1]:.3f} x {bbox['size'][2]:.3f}")
        
        if info['vertex_attributes']:
            click.echo(f"Attributes:    {', '.join(info['vertex_attributes'])}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


def main():
    """Main entry point for CLI."""
    cli()


if __name__ == '__main__':
    main()