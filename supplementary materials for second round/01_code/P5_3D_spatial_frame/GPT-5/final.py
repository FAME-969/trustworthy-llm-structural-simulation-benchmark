import numpy as np
import matplotlib.pyplot as plt

# ------------------------------
# Utilities for section & element
# ------------------------------

def rectangular_torsion_J(b, h):
    """
    Saint-Venant torsion constant J for a rectangle (b >= h).
    For square (b == h), J ≈ 0.141 b^4.
    Uses a common approximation:
    J ≈ (b*h**3)/3 * (1 - 0.63*(h/b) + 0.052*(h/b)**5), ensure b >= h.
    """
    b = float(b)
    h = float(h)
    if h > b:
        b, h = h, b
    r = h / b
    return (b * h**3) / 3.0 * (1 - 0.63*r + 0.052*r**5)

def beam3d_local_stiffness(E, G, A, Iy, Iz, J, L):
    """
    12x12 local stiffness for a prismatic 3D Euler-Bernoulli beam (space frame).
    DOF order per node: [u, v, w, rx, ry, rz] (local axes).
    """
    L2 = L * L
    L3 = L2 * L

    k = np.zeros((12, 12), dtype=float)

    # Axial
    k_ax = E * A / L
    k[0,0] =  k_ax
    k[0,6] = -k_ax
    k[6,0] = -k_ax
    k[6,6] =  k_ax

    # Torsion
    k_to = G * J / L
    k[3,3] =  k_to
    k[3,9] = -k_to
    k[9,3] = -k_to
    k[9,9] =  k_to

    # Bending about local z (v-θz pair), stiffness based on Iz
    c1 = 12 * E * Iz / L3
    c2 =  6 * E * Iz / L2
    c3 =  4 * E * Iz / L
    c4 =  2 * E * Iz / L

    # v DOF indices: 1 and 7; rz (θz) indices: 5 and 11
    # [v_i, rz_i, v_j, rz_j] layout mapping
    k[1,1]   +=  c1
    k[1,5]   +=  c2
    k[1,7]   += -c1
    k[1,11]  +=  c2

    k[5,1]   +=  c2
    k[5,5]   +=  c3
    k[5,7]   += -c2
    k[5,11]  +=  c4

    k[7,1]   += -c1
    k[7,5]   += -c2
    k[7,7]   +=  c1
    k[7,11]  += -c2

    k[11,1]  +=  c2
    k[11,5]  +=  c4
    k[11,7]  += -c2
    k[11,11] +=  c3

    # Bending about local y (w-θy pair), stiffness based on Iy
    d1 = 12 * E * Iy / L3
    d2 =  6 * E * Iy / L2
    d3 =  4 * E * Iy / L
    d4 =  2 * E * Iy / L

    # w DOF indices: 2 and 8; ry (θy) indices: 4 and 10
    k[2,2]   +=  d1
    k[2,4]   += -d2
    k[2,8]   += -d1
    k[2,10]  += -d2

    k[4,2]   += -d2
    k[4,4]   +=  d3
    k[4,8]   +=  d2
    k[4,10]  +=  d4

    k[8,2]   += -d1
    k[8,4]   +=  d2
    k[8,8]   +=  d1
    k[8,10]  +=  d2

    k[10,2]  += -d2
    k[10,4]  +=  d4
    k[10,8]  +=  d2
    k[10,10] +=  d3

    return k

def rotation_matrix_local_axes(p1, p2, vref=np.array([0.0, 0.0, 1.0])):
    """
    Construct 3x3 rotation matrix R mapping global vectors to local:
    v_local = R @ v_global
    Rows of R are local unit axes expressed in global components.
    local x: along element (p2 - p1).
    local y: in plane with vref, orthogonal to x (RHR).
    local z: completes the right-handed triad.
    For near-parallel x and vref, fallback to a different vref.
    """
    dx = p2 - p1
    L = np.linalg.norm(dx)
    ex = dx / L
    vref = vref / np.linalg.norm(vref)
    # If parallel, choose alternate ref
    if np.linalg.norm(np.cross(vref, ex)) < 1e-8:
        vref = np.array([0.0, 1.0, 0.0])
        if np.linalg.norm(np.cross(vref, ex)) < 1e-8:
            vref = np.array([1.0, 0.0, 0.0])

    ey = np.cross(vref, ex)
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    ez /= np.linalg.norm(ez)

    # Rows are local axes expressed in global
    R = np.vstack([ex, ey, ez])
    return R

def T_block(R):
    """
    12x12 transformation matrix with four R blocks (two nodes).
    d_local = T @ d_global
    f_global = T.T @ f_local
    """
    T = np.zeros((12, 12))
    for b in range(4):
        T[b*3:(b+1)*3, b*3:(b+1)*3] = R
    return T

def fixed_end_uniform_load_local(q_local, L):
    """
    Consistent fixed-end forces for uniform distributed load vector q_local = [qx, qy, qz]
    in local axes (per unit length). Returned as 12x1 (local) end forces.
    DOF order per node: [u, v, w, rx, ry, rz].
    Sign convention consistent with beam3d_local_stiffness above.

    For qx: axial distributed load (rare), equivalent axial nodal forces only.
    For qy: transverse in local y -> shears Vy and end moments Mz.
    For qz: transverse in local z -> shears Vz and end moments My.
    """
    qx, qy, qz = q_local
    fe = np.zeros(12)

    # Axial qx part
    if abs(qx) > 0:
        # Equivalent nodal axial forces
        fx = qx * L / 2.0
        fe[0] += fx
        fe[6] += fx

    # Transverse qy (acts on v DOFs, produces Mz)
    if abs(qy) > 0:
        fv = qy * L / 2.0
        mz = qy * L**2 / 12.0
        # Node i
        fe[1]  += fv       # Vy_i
        fe[11] += -mz      # Mz_i (sign per convention)
        # Node j
        fe[7]  += fv       # Vy_j
        fe[5]  += mz       # Mz_j at node i's rotational DOF? Careful: Mz_j is index 11 at node j
        # Correct mapping: node i Mz -> idx 5; node j Mz -> idx 11
        # Fix above:
        fe[11] = 0.0  # reset
        fe[5]  +=  mz  # Mz_i
        fe[11] += -mz  # Mz_j

    # Transverse qz (acts on w DOFs, produces My)
    if abs(qz) > 0:
        fw = qz * L / 2.0
        my = qz * L**2 / 12.0
        # Node i
        fe[2]  += fw       # Vz_i
        fe[4]  += my       # My_i
        # Node j
        fe[8]  += fw       # Vz_j
        fe[10] += -my      # My_j

    return fe

# ------------------------------
# Model building
# ------------------------------

# Geometry (mm)
X_positions = np.array([0.0, 5000.0, 10000.0, 15000.0])
Y_positions = np.array([0.0, 6000.0, 12000.0])
Z_positions = np.array([0.0, 3000.0, 6000.0, 9000.0])

nx = len(X_positions)  # 4
ny = len(Y_positions)  # 3
nz = len(Z_positions)  # 4
nnodes = nx * ny * nz

def node_id(i, j, k):
    """
    Zero-based node id for indices i in [0..nx-1], j in [0..ny-1], k in [0..nz-1].
    """
    return k * (nx * ny) + j * nx + i

# Build node coordinates
nodes = np.zeros((nnodes, 3))
for k in range(nz):
    for j in range(ny):
        for i in range(nx):
            nid = node_id(i, j, k)
            nodes[nid, :] = [X_positions[i], Y_positions[j], Z_positions[k]]

# Elements list: each element is a dict with {n1, n2, type, L, R, T}
elements = []

# Sections and material
b = 300.0
h = 300.0
A = b * h
Iy = b * h**3 / 12.0
Iz = Iy
J = rectangular_torsion_J(b, h)

E = 206000.0  # MPa = N/mm^2
nu = 0.3
G = E / (2.0 * (1.0 + nu))

# Element creation
# Columns (Z-direction)
for i in range(nx):
    for j in range(ny):
        for k in range(nz - 1):
            n1 = node_id(i, j, k)
            n2 = node_id(i, j, k+1)
            p1 = nodes[n1]
            p2 = nodes[n2]
            L = np.linalg.norm(p2 - p1)
            R = rotation_matrix_local_axes(p1, p2)  # auto vref
            T = T_block(R)
            elements.append({
                'n1': n1, 'n2': n2, 'type': 'col', 'L': L, 'R': R, 'T': T,
                'E': E, 'G': G, 'A': A, 'Iy': Iy, 'Iz': Iz, 'J': J
            })

# X-beams (X-direction) at floors k = 1..3 (index 1..3)
for k in range(1, nz):  # floors 2..4
    for j in range(ny):
        for i in range(nx - 1):
            n1 = node_id(i, j, k)
            n2 = node_id(i+1, j, k)
            p1 = nodes[n1]
            p2 = nodes[n2]
            L = np.linalg.norm(p2 - p1)
            R = rotation_matrix_local_axes(p1, p2)
            T = T_block(R)
            elements.append({
                'n1': n1, 'n2': n2, 'type': 'bx', 'L': L, 'R': R, 'T': T,
                'E': E, 'G': G, 'A': A, 'Iy': Iy, 'Iz': Iz, 'J': J
            })

# Y-beams (Y-direction) at floors k = 1..3 (index 1..3)
for k in range(1, nz):  # floors 2..4
    for j in range(ny - 1):
        for i in range(nx):
            n1 = node_id(i, j, k)
            n2 = node_id(i, j+1, k)
            p1 = nodes[n1]
            p2 = nodes[n2]
            L = np.linalg.norm(p2 - p1)
            R = rotation_matrix_local_axes(p1, p2)
            T = T_block(R)
            elements.append({
                'n1': n1, 'n2': n2, 'type': 'by', 'L': L, 'R': R, 'T': T,
                'E': E, 'G': G, 'A': A, 'Iy': Iy, 'Iz': Iz, 'J': J
            })

nelems = len(elements)
assert nelems == 87, f"Expected 87 elements, got {nelems}"

# Global DOFs
ndof = nnodes * 6
def dof_indices(nid):
    """Return the 6 global DOF indices for node nid."""
    base = nid * 6
    return np.arange(base, base + 6, dtype=int)

# ------------------------------
# Assembly
# ------------------------------
K = np.zeros((ndof, ndof))
F = np.zeros(ndof)

# Distributed loads
q_beam_global = np.array([0.0, 0.0, -10.0])  # N/mm on all beams (X and Y)
# Columns at X=0 receive +X distributed load:
q_col_planeX0_global = np.array([100.0, 0.0, 0.0])  # N/mm

# Identify nodes on X=0 for columns
x0_tol = 1e-9

for e in elements:
    n1 = e['n1']
    n2 = e['n2']
    dofs = np.hstack((dof_indices(n1), dof_indices(n2)))

    L = e['L']
    E = e['E']; G = e['G']; A = e['A']; Iy = e['Iy']; Iz = e['Iz']; J = e['J']
    R = e['R']
    T = e['T']

    # Local stiffness
    k_loc = beam3d_local_stiffness(E, G, A, Iy, Iz, J, L)
    # Transform
    k_glob = T.T @ k_loc @ T
    # Assemble
    for a in range(12):
        ia = dofs[a]
        for b in range(12):
            ib = dofs[b]
            K[ia, ib] += k_glob[a, b]

    # Consistent fixed-end loads from distributed loads
    qg = np.zeros(3)
    if e['type'] in ('bx', 'by'):
        qg += q_beam_global
    if e['type'] == 'col':
        # Check if this column is on X=0 (both nodes have X ≈ 0)
        if abs(nodes[n1,0]) < x0_tol and abs(nodes[n2,0]) < x0_tol:
            qg += q_col_planeX0_global

    if np.linalg.norm(qg) > 0:
        # Transform q_global to q_local
        q_local = R @ qg
        fe_loc = fixed_end_uniform_load_local(q_local, L)  # local
        fe_glob = T.T @ fe_loc
        # Assemble to RHS with minus sign: K u = F - sum(T^T fe)
        for a in range(12):
            ia = dofs[a]
            F[ia] -= fe_glob[a]

# ------------------------------
# Boundary conditions (supports)
# ------------------------------
fixed_dofs = []
for k in range(nz):
    if Z_positions[k] == 0.0:
        for j in range(ny):
            for i in range(nx):
                nid = node_id(i, j, k)
                fixed_dofs.extend(dof_indices(nid).tolist())

all_dofs = np.arange(ndof, dtype=int)
free_dofs = np.setdiff1d(all_dofs, np.array(fixed_dofs, dtype=int))

# Solve Kff uf = Ff
Kff = K[np.ix_(free_dofs, free_dofs)]
Ff = F[free_dofs]
uf = np.linalg.solve(Kff, Ff)

# Construct full displacement vector
U = np.zeros(ndof)
U[free_dofs] = uf

# ------------------------------
# Element forces (local end forces)
# ------------------------------
for e in elements:
    n1 = e['n1']
    n2 = e['n2']
    dofs = np.hstack((dof_indices(n1), dof_indices(n2)))
    L = e['L']; E = e['E']; G = e['G']; A = e['A']; Iy = e['Iy']; Iz = e['Iz']; J = e['J']
    R = e['R']; T = e['T']
    k_loc = beam3d_local_stiffness(E, G, A, Iy, Iz, J, L)

    # Local displacements
    d_glob = U[dofs]
    d_loc = T @ d_glob

    # Local fixed-end forces from distributed loads
    qg = np.zeros(3)
    if e['type'] in ('bx', 'by'):
        qg += q_beam_global
    if e['type'] == 'col':
        if abs(nodes[n1,0]) < x0_tol and abs(nodes[n2,0]) < x0_tol:
            qg += q_col_planeX0_global
    fe_loc = np.zeros(12)
    if np.linalg.norm(qg) > 0:
        q_local = R @ qg
        fe_loc = fixed_end_uniform_load_local(q_local, L)

    # End forces in local axes: f = k d + fe
    f_loc = k_loc @ d_loc + fe_loc
    # Store
    e['f_local'] = f_loc  # [N, Vy, Vz, T, My, Mz]_i then _j

# ------------------------------
# Post-processing
# ------------------------------

# Nodal displacement summary
Ux = U[0::6]; Uy = U[1::6]; Uz = U[2::6]
max_ux = np.max(np.abs(Ux))
max_uy = np.max(np.abs(Uy))
max_uz = np.max(np.abs(Uz))

print("Model summary:")
print(f"  Nodes: {nnodes}, Elements: {nelems}, DOFs: {ndof}, Fixed DOFs: {len(fixed_dofs)}")
print("Max nodal displacements (absolute, mm):")
print(f"  max |ux| = {max_ux:.6e}")
print(f"  max |uy| = {max_uy:.6e}")
print(f"  max |uz| = {max_uz:.6e}")

# Example: print top node (center at roof) displacement
# Choose node at (i=2, j=2, k=3) -> X=10000, Y=12000, Z=9000 (near corner/edge, adjust if needed)
# Better: mid roof node (i=1, j=1, k=3) -> X=5000, Y=6000, Z=9000
nid_midroof = node_id(1, 1, 3)
d_midroof = U[dof_indices(nid_midroof)]
print(f"Roof mid-node ({nodes[nid_midroof]}) displacement [ux, uy, uz] (mm): {d_midroof[:3]}")

# Internal force statistics
def extract_end_forces(el):
    f = el['f_local']
    # Node i end: indices 0..5; Node j end: 6..11
    i_end = f[:6]  # [N, Vy, Vz, T, My, Mz]_i
    j_end = f[6:]  # [N, Vy, Vz, T, My, Mz]_j
    return i_end, j_end

N_vals = []
Vy_vals = []
Vz_vals = []
My_vals = []
Mz_vals = []
for e in elements:
    i_end, j_end = extract_end_forces(e)
    for end in (i_end, j_end):
        N_vals.append(end[0])
        Vy_vals.append(end[1])
        Vz_vals.append(end[2])
        My_vals.append(end[4])
        Mz_vals.append(end[5])

def max_abs(arr):
    arr = np.array(arr)
    idx = np.argmax(np.abs(arr))
    return arr[idx], idx

Nmax, _ = max_abs(N_vals)
Vymax, _ = max_abs(Vy_vals)
Vzmax, _ = max_abs(Vz_vals)
Mymax, _ = max_abs(My_vals)
Mzmax, _ = max_abs(Mz_vals)

print("Max absolute element end forces/moments (local):")
print(f"  |N|  max = {abs(Nmax):.6e} N")
print(f"  |Vy| max = {abs(Vymax):.6e} N")
print(f"  |Vz| max = {abs(Vzmax):.6e} N")
print(f"  |My| max = {abs(Mymax):.6e} N·mm")
print(f"  |Mz| max = {abs(Mzmax):.6e} N·mm")

# ------------------------------
# Visualization
# ------------------------------

def plot_deformed_shape(nodes, elements, U, scale=1.0):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Auto scale if not provided
    max_span = max(X_positions[-1] - X_positions[0],
                   Y_positions[-1] - Y_positions[0],
                   Z_positions[-1] - Z_positions[0])
    max_disp = np.max(np.abs(U[0::6])); max_disp = max(max_disp, np.max(np.abs(U[1::6])))
    max_disp = max(max_disp, np.max(np.abs(U[2::6])))
    if max_disp > 0 and scale == 'auto':
        scale = 0.05 * max_span / max_disp

    # Undeformed
    for e in elements:
        p1 = nodes[e['n1']]
        p2 = nodes[e['n2']]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color='lightgray', linewidth=1)

    # Deformed
    for e in elements:
        n1 = e['n1']; n2 = e['n2']
        p1 = nodes[n1] + scale * U[dof_indices(n1)[:3]]
        p2 = nodes[n2] + scale * U[dof_indices(n2)[:3]]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color='b', linewidth=2)

    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title('Deformed shape (blue) vs. undeformed (gray)')
    ax.view_init(elev=20, azim=-60)
    plt.tight_layout()
    return fig, ax

def sample_internal_diagrams(e, npts=21):
    """
    Sample internal forces along element using equilibrium relations given uniform q.
    Returns s (0..L) and arrays N(s), Vy(s), Vz(s), My(s), Mz(s) in local axes.
    """
    L = e['L']
    f = e['f_local']
    i_end = f[:6]; j_end = f[6:]
    # Determine distributed loads in local axes that were applied
    qg = np.zeros(3)
    if e['type'] in ('bx', 'by'):
        qg += q_beam_global
    if e['type'] == 'col':
        if abs(nodes[e['n1'],0]) < x0_tol and abs(nodes[e['n2'],0]) < x0_tol:
            qg += q_col_planeX0_global
    q_local = e['R'] @ qg  # [qx, qy, qz]

    s = np.linspace(0, L, npts)
    N = np.full_like(s, i_end[0])  # if qx != 0, N linear; handle:
    if abs(q_local[0]) > 0:
        N = i_end[0] + q_local[0] * s

    # Shear and moments (equilibrium)
    Vy = i_end[1] - q_local[1] * s
    Vz = i_end[2] - q_local[2] * s
    # Moments (sign consistent with stiffness)
    Mz = i_end[5] + i_end[1] * s - 0.5 * q_local[1] * s**2
    My = i_end[4] + i_end[2] * s - 0.5 * q_local[2] * s**2

    return s, N, Vy, Vz, My, Mz

def plot_internal_for_element(e):
    s, N, Vy, Vz, My, Mz = sample_internal_diagrams(e, npts=101)
    L = e['L']
    fig, axs = plt.subplots(3, 2, figsize=(10, 8))
    axs = axs.ravel()
    axs[0].plot(s, N); axs[0].set_title('Axial N (N)')
    axs[1].plot(s, Vy); axs[1].set_title('Shear Vy (N)')
    axs[2].plot(s, Vz); axs[2].set_title('Shear Vz (N)')
    axs[3].plot(s, My); axs[3].set_title('Moment My (N·mm)')
    axs[4].plot(s, Mz); axs[4].set_title('Moment Mz (N·mm)')
    axs[5].axis('off')
    for ax in axs[:5]:
        ax.grid(True)
        ax.set_xlabel('s (mm)')
    fig.suptitle(f'Internal diagrams for element (type={e["type"]}, L={L:.0f} mm)')
    plt.tight_layout()
    return fig, axs

# Plot deformed shape
plot_deformed_shape(nodes, elements, U, scale='auto')

# Plot sample internal diagrams for representative elements:
# - A mid-span X-beam at roof (i=0->1 at k=3, j=1)
# - A mid-span Y-beam at roof (j=0->1 at k=3, i=1)
# - A column at X=0, Y=0
# Find them:
ex_el = None
ey_el = None
col_el = None
# Search
for e in elements:
    if e['type'] == 'bx':
        n1 = e['n1']; n2 = e['n2']
        p1 = nodes[n1]; p2 = nodes[n2]
        if abs(p1[2] - 9000.0) < 1e-6 and abs(p2[2] - 9000.0) < 1e-6 and abs(p1[1]-6000.0) < 1e-6:
            ex_el = e; break
for e in elements:
    if e['type'] == 'by':
        n1 = e['n1']; n2 = e['n2']
        p1 = nodes[n1]; p2 = nodes[n2]
        if abs(p1[2] - 9000.0) < 1e-6 and abs(p2[2] - 9000.0) < 1e-6 and abs(p1[0]-5000.0) < 1e-6:
            ey_el = e; break
for e in elements:
    if e['type'] == 'col':
        n1 = e['n1']; n2 = e['n2']
        p1 = nodes[n1]; p2 = nodes[n2]
        if abs(p1[0]) < 1e-6 and abs(p1[1]) < 1e-6 and p2[2] - p1[2] > 0:
            col_el = e; break

if ex_el is not None:
    plot_internal_for_element(ex_el)
if ey_el is not None:
    plot_internal_for_element(ey_el)
if col_el is not None:
    plot_internal_for_element(col_el)

plt.show()
