"""Process NPZ triangle meshes into voxel geometry and rendered views."""
from pathlib import Path
import shutil

import moderngl
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image

RESOLUTION = 16
IMAGE_SIZE = 224
VIEWS = 24

SOURCES = sorted(Path('data/ShapeNet/objaverse_occ_v5_ids').glob('*.npz'))
vertex_shader = '''#version 330
in vec3 in_position;
uniform mat4 mvp;
void main() { gl_Position = mvp * vec4(in_position, 1.0); }
'''
fragment_shader = '''#version 330
out vec4 color;
void main() { color = vec4(0.55, 0.55, 0.55, 1.0); }
'''

for source in SOURCES[:5]:
    with np.load(source, allow_pickle=False) as data:
        vertices = np.asarray(data['vertices'], dtype=np.float64)
        faces = np.asarray(data['faces'], dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f'Invalid triangular mesh arrays in {source}')
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f'Invalid mesh values in {source}')

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    scale = float(np.max(hi - lo))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'Degenerate mesh bounds: {source}')
    mesh.vertices = 0.95 * (mesh.vertices - center) / scale

    o3d_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)))
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        o3d_mesh, voxel_size=1 / RESOLUTION,
        min_bound=np.full(3, -0.5), max_bound=np.full(3, 0.5))
    coords = np.asarray([voxel.grid_index for voxel in grid.get_voxels()], dtype=np.int64).reshape(-1, 3)
    if not len(coords) or np.any(coords < 0) or np.any(coords >= RESOLUTION):
        raise RuntimeError(f'Empty/out-of-bounds voxelization: {source}')
    occupancy = np.zeros((RESOLUTION,) * 3, dtype=np.uint8)
    occupancy[tuple(coords.T)] = 1
    coords = np.argwhere(occupancy)
    centers = (coords.astype(np.float32) + 0.5) / RESOLUTION - 0.5

    i = np.arange(VIEWS, dtype=np.float64)
    z = 1 - 2 * (i + 0.5) / VIEWS
    phi = np.pi * (3 - np.sqrt(5)) * i
    radial = np.sqrt(1 - z*z)
    positions = 2 * np.stack([radial*np.cos(phi), radial*np.sin(phi), z], axis=1)
    focal = IMAGE_SIZE / (2 * np.tan(np.deg2rad(40) / 2))
    principal = (IMAGE_SIZE - 1) / 2
    K = np.array([[focal, 0, principal], [0, focal, principal], [0, 0, 1]])
    E = np.repeat(np.eye(4)[None], VIEWS, axis=0)
    for j, pos in enumerate(positions):
        forward = -pos / np.linalg.norm(pos)
        right = np.cross(forward, [0, 0, 1]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        E[j, :3, :3] = rotation
        E[j, :3, 3] = -rotation @ pos
    K = np.repeat(K[None], VIEWS, axis=0).astype(np.float32)
    E, positions = E.astype(np.float32), positions.astype(np.float32)

    # Write outputs directly; reruns replace prior results for this mesh.
    output = Path('output') / source.stem
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False).export(output / 'normalized.obj')
    np.savez_compressed(output / 'geometry.npz', occupancy=occupancy, coords=coords,
                        centers=centers, vertices=np.asarray(mesh.vertices, np.float32),
                        faces=np.asarray(mesh.faces, np.int64), center=center,
                        scale=scale, normalization_factor=0.95)
    np.savez(output / 'cameras.npz', intrinsics=K, extrinsics=E, positions=positions)

    context = moderngl.create_standalone_context(backend='egl')
    context.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
    program = context.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
    vertex_buffer = context.buffer(np.asarray(mesh.vertices, dtype='f4').tobytes())
    index_buffer = context.buffer(np.asarray(mesh.faces, dtype='u4').reshape(-1).tobytes())
    vertex_array = context.vertex_array(program, [(vertex_buffer, '3f', 'in_position')],
                                        index_buffer=index_buffer, index_element_size=4)
    color = context.texture((IMAGE_SIZE, IMAGE_SIZE), 4)
    depth = context.depth_renderbuffer((IMAGE_SIZE, IMAGE_SIZE))
    framebuffer = context.framebuffer(color_attachments=[color], depth_attachment=depth)
    framebuffer.use()
    render_dir = output / 'renders'
    render_dir.mkdir()
    for view, (intrinsic, extrinsic) in enumerate(zip(K, E)):
        view_matrix = np.diag([1., -1., -1., 1.]) @ extrinsic
        near, far = 0.01, 10.0
        fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
        projection = np.array([
            [2*fx/IMAGE_SIZE, 0, 1-2*(cx+0.5)/IMAGE_SIZE, 0],
            [0, 2*fy/IMAGE_SIZE, 2*(cy+0.5)/IMAGE_SIZE-1, 0],
            [0, 0, -(far+near)/(far-near), -2*far*near/(far-near)],
            [0, 0, -1, 0]], dtype=np.float64)
        program['mvp'].write(np.asarray((projection @ view_matrix).T, dtype='f4').tobytes())
        framebuffer.clear(0.96, 0.96, 0.96, 1.0, depth=1.0)
        vertex_array.render(moderngl.TRIANGLES)
        pixels = framebuffer.read(components=3, alignment=1)
        image = np.frombuffer(pixels, dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)[::-1]
        Image.fromarray(image).save(render_dir / f'{view:03d}.png')
    vertex_array.release(); vertex_buffer.release(); index_buffer.release()
    program.release(); framebuffer.release(); color.release(); depth.release(); context.release()
    print(f'{output}: {len(coords)} surface voxels and {VIEWS} renders')
