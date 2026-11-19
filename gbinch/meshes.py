"""Meshes used in the paper."""
from mpi4py import MPI
import dolfinx
from dolfinx.mesh import CellType, DiagonalType


def rectangle(Lx, Ly, nx, ny=None):
    """Structured 'crossed' triangulation: 4*nx*ny cells (n=50 -> 10,000 cells)."""
    return dolfinx.mesh.create_rectangle(
        MPI.COMM_WORLD, ((0.0, 0.0), (Lx, Ly)), (nx, ny or nx),
        cell_type=CellType.triangle, diagonal=DiagonalType.crossed)


def disk(R, h_wall=2.0e-3, h_center=4.5e-3):
    """Unstructured disk (gmsh), refined towards the wall. Returns (mesh, wall_facets)."""
    import gmsh
    from dolfinx.io import gmshio
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("drum")
    geo = gmsh.model.geo
    c = geo.addPoint(0, 0, 0, h_center)
    pts = [geo.addPoint(x, y, 0, h_wall) for x, y in [(R, 0), (0, R), (-R, 0), (0, -R)]]
    arcs = [geo.addCircleArc(pts[i], c, pts[(i + 1) % 4]) for i in range(4)]
    surf = geo.addPlaneSurface([geo.addCurveLoop(arcs)])
    geo.synchronize()
    gmsh.model.addPhysicalGroup(1, arcs, tag=1)
    gmsh.model.addPhysicalGroup(2, [surf], tag=1)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.optimize("Netgen")
    mesh, _, ft = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    gmsh.finalize()
    return mesh, ft.find(1)
