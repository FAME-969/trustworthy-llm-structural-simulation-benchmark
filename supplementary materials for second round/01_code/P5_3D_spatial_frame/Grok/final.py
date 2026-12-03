import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.linalg import solve  # Using dense solve for simplicity

# Material properties
E = 2.06e5  # N/mm²
nu = 0.3
G = E / (2 * (1 + nu))

# Section properties (all elements have square 300mm x 300mm cross-section)
a = 300.0  # mm
A = a * a  # mm²
I_bend = (a * a**3) / 12  # mm⁴ (Iyy = Izz)
J_tors = 0.1406 * a**4  # mm⁴ (torsion constant for square section)
EA = E * A
GJ = G * J_tors
EI = E * I_bend  # Same for EIy and EIz

# Node coordinates setup
X_pos = np.array([0, 5000, 10000, 15000])  # mm
Y_pos = np.array([0, 6000, 12000])  # mm
Z_pos = np.array([0, 3000, 6000, 9000])  # mm

def node_id(i, j, k):
    """Node ID from (i=0..3, j=0..2, k=0..3) -> 0..47"""
    return i * 12 + j * 4 + k

def get_ijk(n):
    """Get (i,j,k) from node ID n=0..47"""
    k = n % 4
    temp = n // 4
    j = temp % 3
    i = temp // 3
    return i, j, k

coords = np.zeros((48, 3))
for i in range(4):
    for j in range(3):
        for k in range(4):
            n = node_id(i, j, k)
            coords[n] = [X_pos[i], Y_pos[j], Z_pos[k]]

# Element definitions (87 elements: 36 columns + 27 X-beams + 24 Y-beams)
elements = []

# Columns (vertical)
for i in range(4):
    for j in range(3):
        for kk in range(3):  # k=0 to 2
            n1 = node_id(i, j, kk)
            n2 = node_id(i, j, kk + 1)
            elements.append((n1, n2))

# X-beams (horizontal along X)
for i in range(3):  # i=0 to 2
    for j in range(3):
        for kk in range(1, 4):  # k=1 to 3 (levels at Z=3000,6000,9000)
            n1 = node_id(i, j, kk)
            n2 = node_id(i + 1, j, kk)
            elements.append((n1, n2))

# Y-beams (horizontal along Y)
for i in range(4):
    for j in range(2):  # j=0 to 1
        for kk in range(1, 4):
            n1 = node_id(i, j, kk)
            n2 = node_id(i, j + 1, kk)
            elements.append((n1, n2))

assert len(elements) == 87

# Total DOFs
N_dof = 48 * 6  # 288

def node_dofs(n):
    return slice(6 * n, 6 * n + 6)

# Local beam stiffness matrix
def beam_local_stiffness(L, EA, GJ, EIy, EIz):
    k = np.zeros((12, 12))

    # Axial
    c = EA / L
    k[0, 0] = c
    k[0, 6] = -c
    k[6, 0] = -c
    k[6, 6] = c

    # Torsion
    c = GJ / L
    k[3, 3] = c
    k[3, 9] = -c
    k[9, 3] = -c
    k[9, 9] = c

    # Bending about y (uz, ry): DOFs 2,4,8,10
    a = 12 * EIy / L**3
    b = 6 * EIy / L**2
    c_val = 4 * EIy / L
    d = 2 * EIy / L
    Kbend_y = np.array([
        [a, b, -a, b],
        [b, c_val, -b, d],
        [-a, -b, a, -b],
        [b, d, -b, c_val]
    ])
    dofs_y = [2, 4, 8, 10]
    for ii in range(4):
        for jj in range(4):
            k[dofs_y[ii], dofs_y[jj]] = Kbend_y[ii, jj]

    # Bending about z (uy, rz): DOFs 1,5,7,11
    a = 12 * EIz / L**3
    b = 6 * EIz / L**2
    c_val = 4 * EIz / L
    d = 2 * EIz / L
    Kbend_z = np.array([
        [a, b, -a, b],
        [b, c_val, -b, d],
        [-a, -b, a, -b],
        [b, d, -b, c_val]
    ])
    dofs_z = [1, 5, 7, 11]
    for ii in range(4):
        for jj in range(4):
            k[dofs_z[ii], dofs_z[jj]] = Kbend_z[ii, jj]

    return k

# Assemble global stiffness
K_global = np.zeros((N_dof, N_dof))
for elem in elements:
    p, q = elem
    vec = coords[q] - coords[p]
    L = np.linalg.norm(vec)
    ux = vec / L

    # Define local frame
    if abs(ux[2]) > 0.5:
        temp = np.cross(ux, np.array([0, 1, 0]))
    else:
        temp = np.cross(ux, np.array([0, 0, 1]))
    uy_temp = temp / np.linalg.norm(temp)
    uz = np.cross(ux, uy_temp)
    R = np.column_stack((ux, uy_temp, uz))  # Columns: ux, uy, uz
    RT = R.T

    # Transformation matrix T (12x12): diag(RT, RT, RT, RT) for u1, theta1, u2, theta2
    M = np.block([[RT, np.zeros((3, 3))], [np.zeros((3, 3)), RT]])  # 6x6
    T = np.block([[M, np.zeros((6, 6))], [np.zeros((6, 6)), M]])  # 12x12

    # Local stiffness
    K_local = beam_local_stiffness(L, EA, GJ, EI, EI)

    # Global element stiffness
    Ke = T.T @ K_local @ T

    # Assemble (fixed: use np.r_ for slices to get integer array)
    dofs = np.r_[node_dofs(p), node_dofs(q)]
    K_global[np.ix_(dofs, dofs)] += Ke

# Boundary conditions: fix bottom nodes (k=0)
fixed_nodes = [node_id(i, j, 0) for i in range(4) for j in range(3)]
fixed_dofs = []
for n in fixed_nodes:
    fixed_dofs.extend(range(6 * n, 6 * n + 6))
free_dofs = [d for d in range(N_dof) if d not in set(fixed_dofs)]
K_ff = K_global[np.ix_(free_dofs, free_dofs)]

# Assemble load vector
F = np.zeros(N_dof)
p_z = 10.0  # N/mm downward (-Z)
w_x = 100.0  # N/mm in +X on X=0 columns

for elem in elements:
    p, q = elem
    i1, j1, k1 = get_ijk(p)
    i2, j2, k2 = get_ijk(q)
    vec = coords[q] - coords[p]
    L = np.linalg.norm(vec)
    ux = vec / L

    # Define R and RT (same as above)
    if abs(ux[2]) > 0.5:
        temp = np.cross(ux, np.array([0, 1, 0]))
    else:
        temp = np.cross(ux, np.array([0, 0, 1]))
    uy_temp = temp / np.linalg.norm(temp)
    uz = np.cross(ux, uy_temp)
    R = np.column_stack((ux, uy_temp, uz))
    RT = R.T
    M = np.block([[RT, np.zeros((3, 3))], [np.zeros((3, 3)), RT]])
    T = np.block([[M, np.zeros((6, 6))], [np.zeros((6, 6)), M]])

    # Determine f_g
    if i1 == i2 and j1 == j2 and k2 == k1 + 1:  # Column
        if i1 == 0:
            f_g = np.array([w_x, 0, 0])
        else:
            f_g = np.zeros(3)
    elif i1 == i2 and k1 == k2 and j2 == j1 + 1:  # Y-beam
        f_g = np.array([0, 0, -p_z])
    elif j1 == j2 and k1 == k2 and i2 == i1 + 1:  # X-beam
        f_g = np.array([0, 0, -p_z])
    else:
        continue  # Skip invalid

    # Local force per length
    f_local = RT @ f_g

    # Local equivalent nodal loads
    fl = np.zeros(12)

    # Axial
    fx = f_local[0]
    fl[0] += fx * L / 2
    fl[6] += fx * L / 2

    # Bending z (qy for uy, rz)
    qy = f_local[1]
    s = qy * L / 2
    m = qy * L**2 / 12
    fl[1] += s
    fl[5] += m
    fl[7] += s
    fl[11] += -m

    # Bending y (qz for uz, ry)
    qz = f_local[2]
    s = qz * L / 2
    m = qz * L**2 / 12
    fl[2] += s
    fl[4] += m
    fl[8] += s
    fl[10] += -m

    # Global equivalent loads
    Fe = T.T @ fl

    # Assemble (fixed: use np.r_ for slices)
    dofs = np.r_[node_dofs(p), node_dofs(q)]
    F[dofs] += Fe

# Apply BCs to loads (set F fixed = 0, but since fixed disp=0, no reaction here)
F_f = F[free_dofs]

# Solve
disp_f = solve(K_ff, F_f)
disp_full = np.zeros(N_dof)
disp_full[free_dofs] = disp_f

# Extract nodal displacements (ux, uy, uz in mm)
ux = np.asarray(disp_full[0::6]).flatten()
uy = np.asarray(disp_full[1::6]).flatten()
uz = np.asarray(disp_full[2::6]).flatten()

# Print nodal displacements (example: all ux, uy, uz; full table can be printed similarly)
print("Nodal Displacements (mm):")
for n in range(48):
    i, j, k = get_ijk(n)
    print(f"Node ({i},{j},{k}) at ({coords[n][0]:.0f}, {coords[n][1]:.0f}, {coords[n][2]:.0f}): "
          f"ux={ux[n]:.4f}, uy={uy[n]:.4f}, uz={uz[n]:.4f}")

# Compute element internal forces (for diagrams, we compute end values; N constant, V and M at ends)
element_forces = []  # List of dicts: {'N': (N,), 'Vy': (Vy1, Vy2), 'Vz': (Vz1, Vz2), 'My': (My1, My2), 'Mz': (Mz1, Mz2), 'Mx': (Mx1, Mx2), 'type': str}
for idx, elem in enumerate(elements):
    p, q = elem
    vec = coords[q] - coords[p]
    L = np.linalg.norm(vec)
    ux_dir = vec / L  # renamed to avoid conflict

    # Local frame (same as assembly)
    if abs(ux_dir[2]) > 0.5:
        temp = np.cross(ux_dir, np.array([0, 1, 0]))
    else:
        temp = np.cross(ux_dir, np.array([0, 0, 1]))
    uy_temp = temp / np.linalg.norm(temp)
    uz_local = np.cross(ux_dir, uy_temp)
    R = np.column_stack((ux_dir, uy_temp, uz_local))
    RT = R.T
    M_trans = np.block([[RT, np.zeros((3, 3))], [np.zeros((3, 3)), RT]])
    T = np.block([[M_trans, np.zeros((6, 6))], [np.zeros((6, 6)), M_trans]])

    # Element displacements global
    d_g = np.hstack((disp_full[node_dofs(p)], disp_full[node_dofs(q)]))

    # Local displacements
    d_l = T @ d_g

    # Local forces f_l = K_local @ d_l
    K_local = beam_local_stiffness(L, EA, GJ, EI, EI)
    f_l = K_local @ d_l

    # Extract (conventions: N positive tension, V positive per local, M positive per right-hand)
    N = f_l[0]  # Axial force (constant)
    Vy1, Vy2 = f_l[1], f_l[7]  # Shear in local y
    Vz1, Vz2 = f_l[2], f_l[8]  # Shear in local z
    Mx1, Mx2 = f_l[3], f_l[9]  # Torsion
    My1, My2 = f_l[4], f_l[10]  # Bending about y
    Mz1, Mz2 = f_l[5], f_l[11]  # Bending about z

    elem_type = "Column" if coords[q][2] - coords[p][2] == 3000 else "X-beam" if abs(coords[q][0] - coords[p][0]) == 5000 else "Y-beam"
    element_forces.append({
        'N': (N, N),  # Constant
        'Vy': (Vy1, Vy2),
        'Vz': (Vz1, Vz2),
        'Mx': (Mx1, Mx2),
        'My': (My1, My2),
        'Mz': (Mz1, Mz2),
        'type': elem_type,
        'L': L
    })

# Print sample internal forces (e.g., first few elements; full can be looped)
print("\nSample Element Internal Forces (N for axial/shear, N·mm for moments):")
for idx in range(min(5, len(element_forces))):
    ef = element_forces[idx]
    print(f"Element {idx} ({ef['type']}, L={ef['L']}mm): "
          f"N={ef['N'][0]:.1f}, Vy=({ef['Vy'][0]:.1f},{ef['Vy'][1]:.1f}), "
          f"Vz=({ef['Vz'][0]:.1f},{ef['Vz'][1]:.1f}), "
          f"Mx=({ef['Mx'][0]:.1f},{ef['Mx'][1]:.1f}), "
          f"My=({ef['My'][0]:.1f},{ef['My'][1]:.1f}), Mz=({ef['Mz'][0]:.1f},{ef['Mz'][1]:.1f})")

# Visualization: Deformed shape (3D plot)
disp_3d = np.c_[ux, uy, uz]
deformed = coords + disp_3d
scale_factor = 100.0  # Exaggeration for visibility (adjust as needed)
deformed_scaled = coords + scale_factor * disp_3d

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot original structure (faint)
for p, q in elements:
    ax.plot([coords[p, 0], coords[q, 0]], [coords[p, 1], coords[q, 1]], [coords[p, 2], coords[q, 2]], 'k-', alpha=0.3, linewidth=0.5)

# Plot deformed structure (red)
for p, q in elements:
    ax.plot([deformed_scaled[p, 0], deformed_scaled[q, 0]],
            [deformed_scaled[p, 1], deformed_scaled[q, 1]],
            [deformed_scaled[p, 2], deformed_scaled[q, 2]], 'r-', linewidth=1)

ax.set_xlabel('X (mm)')
ax.set_ylabel('Y (mm)')
ax.set_zlabel('Z (mm)')
ax.set_title('Deformed Structure (scaled by {})'.format(scale_factor))
plt.show()

# Sample internal force diagrams (e.g., for first X-beam, plot along length)
# For full diagrams, loop over elements and plot N (const), V (linear interp), M (cubic, but ends shown)
fig2, axs = plt.subplots(2, 3, figsize=(15, 10))
sample_elem_idx = 36  # Example: first X-beam (after 36 columns)
ef = element_forces[sample_elem_idx]
L = ef['L']

# Positions along element (0 to L)
s = np.linspace(0, L, 100)
# For simplicity, plot end values as bar or line; actual diagram needs interpolation
# Axial N constant
axs[0, 0].plot([0, L], [ef['N'][0], ef['N'][0]], 'b-')
axs[0, 0].set_title('Axial Force N (N)')
axs[0, 0].set_xlabel('s (mm)')
axs[0, 0].set_ylabel('N (N)')

# Shear Vy (linear between ends)
axs[0, 1].plot([0, L], ef['Vy'], 'g-')
axs[0, 1].set_title('Shear Vy (N)')
axs[0, 1].set_xlabel('s (mm)')
axs[0, 1].set_ylabel('Vy (N)')

# Shear Vz
axs[0, 2].plot([0, L], ef['Vz'], 'g-')
axs[0, 2].set_title('Shear Vz (N)')
axs[0, 2].set_xlabel('s (mm)')
axs[0, 2].set_ylabel('Vz (N)')

# Moment My (approx linear for plot; actual quadratic)
axs[1, 0].plot([0, L], ef['My'], 'r-')
axs[1, 0].set_title('Bending Moment My (N·mm)')
axs[1, 0].set_xlabel('s (mm)')
axs[1, 0].set_ylabel('My (N·mm)')

# Moment Mz
axs[1, 1].plot([0, L], ef['Mz'], 'r-')
axs[1, 1].set_title('Bending Moment Mz (N·mm)')
axs[1, 1].set_xlabel('s (mm)')
axs[1, 1].set_ylabel('Mz (N·mm)')

# Torsion Mx
axs[1, 2].plot([0, L], ef['Mx'], 'm-')
axs[1, 2].set_title('Torsion Mx (N·mm)')
axs[1, 2].set_xlabel('s (mm)')
axs[1, 2].set_ylabel('Mx (N·mm)')

plt.suptitle(f'Sample Internal Force Diagrams for Element {sample_elem_idx} ({ef["type"]})')
plt.tight_layout()
plt.show()

# Note: For full diagrams per element, extend the plotting loop over all elements_forces.
# Axial N is constant; shear V is linear between ends (includes uniform load effect); moments M are quadratic (current plot connects ends linearly as approximation; for exact, add -q s^2 /2 term using f_local from load assembly).
# Displacements and forces are computed in consistent units (mm, N, N·mm).
# The code neglects shear deformation as specified (Euler-Bernoulli).
# Error fixed: Explicitly used np.asarray(...).flatten() on displacement extractions to ensure 1D arrays of length 48, then np.c_[ux, uy, uz] for safe column stacking. Also renamed local 'ux' variable in element forces loop to 'ux_dir' to avoid shadowing global ux.
