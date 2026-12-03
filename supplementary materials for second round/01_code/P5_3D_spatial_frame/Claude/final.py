import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.linalg import solve
from matplotlib import cm

# Material and section properties
E = 2.06e5  # MPa = N/mm²
nu = 0.3
G = E / (2 * (1 + nu))  # Shear modulus

# Column section (300mm square)
b_col = 300  # mm
h_col = 300  # mm
A_col = b_col * h_col
Iy_col = b_col * h_col**3 / 12  # About Y-axis
Iz_col = h_col * b_col**3 / 12  # About Z-axis
J_col = 0.1406 * b_col**4  # Torsional constant for square section

# X-beam section (b=300mm in Y, h=300mm in Z)
b_xbeam = 300  # Y-width
h_xbeam = 300  # Z-height
A_xbeam = b_xbeam * h_xbeam
Iy_xbeam = b_xbeam * h_xbeam**3 / 12  # About Y-axis
Iz_xbeam = h_xbeam * b_xbeam**3 / 12  # About Z-axis
J_xbeam = 0.1406 * min(b_xbeam, h_xbeam)**4

# Y-beam section (b=300mm in X, h=300mm in Z)
b_ybeam = 300  # X-width
h_ybeam = 300  # Z-height
A_ybeam = b_ybeam * h_ybeam
Iy_ybeam = b_ybeam * h_ybeam**3 / 12
Iz_ybeam = h_ybeam * b_ybeam**3 / 12
J_ybeam = 0.1406 * min(b_ybeam, h_ybeam)**4

# Geometry
X_coords = np.array([0, 5000, 10000, 15000])  # 4 positions
Y_coords = np.array([0, 6000, 12000])  # 3 positions
Z_coords = np.array([0, 3000, 6000, 9000])  # 4 positions

# Generate nodes
nodes = {}
node_id = 0
for k in range(4):  # Z
    for j in range(3):  # Y
        for i in range(4):  # X
            nodes[node_id] = np.array([X_coords[i], Y_coords[j], Z_coords[k]])
            node_id += 1

n_nodes = len(nodes)
n_dof = n_nodes * 6  # 6 DOF per node

print(f"Total nodes: {n_nodes}")

# Generate elements
elements = []

# Columns (Z-direction)
for k in range(3):  # Z intervals
    for j in range(3):  # Y
        for i in range(4):  # X
            node1 = k * 12 + j * 4 + i
            node2 = (k + 1) * 12 + j * 4 + i
            elements.append({
                'type': 'column',
                'nodes': (node1, node2),
                'A': A_col, 'Iy': Iy_col, 'Iz': Iz_col, 'J': J_col
            })

# X-beams (X-direction)
for k in range(1, 4):  # Floors 2, 3, 4 (k=1,2,3 in Z)
    for j in range(3):  # Y
        for i in range(3):  # X intervals
            node1 = k * 12 + j * 4 + i
            node2 = k * 12 + j * 4 + (i + 1)
            elements.append({
                'type': 'xbeam',
                'nodes': (node1, node2),
                'A': A_xbeam, 'Iy': Iy_xbeam, 'Iz': Iz_xbeam, 'J': J_xbeam
            })

# Y-beams (Y-direction)
for k in range(1, 4):  # Floors 2, 3, 4
    for j in range(2):  # Y intervals
        for i in range(4):  # X
            node1 = k * 12 + j * 4 + i
            node2 = k * 12 + (j + 1) * 4 + i
            elements.append({
                'type': 'ybeam',
                'nodes': (node1, node2),
                'A': A_ybeam, 'Iy': Iy_ybeam, 'Iz': Iz_ybeam, 'J': J_ybeam
            })

n_elements = len(elements)
print(f"Total elements: {n_elements}")
print(f"  Columns: {sum(1 for e in elements if e['type'] == 'column')}")
print(f"  X-beams: {sum(1 for e in elements if e['type'] == 'xbeam')}")
print(f"  Y-beams: {sum(1 for e in elements if e['type'] == 'ybeam')}")

def transformation_matrix(node1_coord, node2_coord):
    """Create transformation matrix for 3D beam element"""
    vec = node2_coord - node1_coord
    L = np.linalg.norm(vec)
    cx, cy, cz = vec / L
    
    # Local x-axis along element
    # Define local y and z axes
    if abs(cx) < 0.9:
        # Use global X-axis to define local plane
        v = np.array([1, 0, 0])
    else:
        # Use global Y-axis
        v = np.array([0, 1, 0])
    
    # Local z-axis perpendicular to element and v
    local_z = np.cross(vec, v)
    local_z = local_z / np.linalg.norm(local_z)
    
    # Local y-axis
    local_y = np.cross(local_z, vec / L)
    local_y = local_y / np.linalg.norm(local_y)
    
    # Rotation matrix
    R = np.array([
        [cx, cy, cz],
        local_y,
        local_z
    ])
    
    # Full transformation matrix (12x12)
    T = np.zeros((12, 12))
    for i in range(4):
        T[3*i:3*i+3, 3*i:3*i+3] = R
    
    return T, L

def local_stiffness_matrix(A, Iy, Iz, J, L):
    """Local stiffness matrix for 3D beam element"""
    k = np.zeros((12, 12))
    
    # Axial
    k[0, 0] = E * A / L
    k[0, 6] = -E * A / L
    k[6, 0] = -E * A / L
    k[6, 6] = E * A / L
    
    # Torsion
    k[3, 3] = G * J / L
    k[3, 9] = -G * J / L
    k[9, 3] = -G * J / L
    k[9, 9] = G * J / L
    
    # Bending in local xy plane (about z-axis)
    k[1, 1] = 12 * E * Iz / L**3
    k[1, 5] = 6 * E * Iz / L**2
    k[1, 7] = -12 * E * Iz / L**3
    k[1, 11] = 6 * E * Iz / L**2
    
    k[5, 1] = 6 * E * Iz / L**2
    k[5, 5] = 4 * E * Iz / L
    k[5, 7] = -6 * E * Iz / L**2
    k[5, 11] = 2 * E * Iz / L
    
    k[7, 1] = -12 * E * Iz / L**3
    k[7, 5] = -6 * E * Iz / L**2
    k[7, 7] = 12 * E * Iz / L**3
    k[7, 11] = -6 * E * Iz / L**2
    
    k[11, 1] = 6 * E * Iz / L**2
    k[11, 5] = 2 * E * Iz / L
    k[11, 7] = -6 * E * Iz / L**2
    k[11, 11] = 4 * E * Iz / L
    
    # Bending in local xz plane (about y-axis)
    k[2, 2] = 12 * E * Iy / L**3
    k[2, 4] = -6 * E * Iy / L**2
    k[2, 8] = -12 * E * Iy / L**3
    k[2, 10] = -6 * E * Iy / L**2
    
    k[4, 2] = -6 * E * Iy / L**2
    k[4, 4] = 4 * E * Iy / L
    k[4, 8] = 6 * E * Iy / L**2
    k[4, 10] = 2 * E * Iy / L
    
    k[8, 2] = -12 * E * Iy / L**3
    k[8, 4] = 6 * E * Iy / L**2
    k[8, 8] = 12 * E * Iy / L**3
    k[8, 10] = 6 * E * Iy / L**2
    
    k[10, 2] = -6 * E * Iy / L**2
    k[10, 4] = 2 * E * Iy / L
    k[10, 8] = 6 * E * Iy / L**2
    k[10, 10] = 4 * E * Iy / L
    
    return k

def local_load_vector(L, p_local):
    """Fixed-end forces for uniformly distributed load in local coordinates"""
    f = np.zeros(12)
    px, py, pz = p_local
    
    # Distributed load along local axes
    f[0] = px * L / 2
    f[1] = py * L / 2
    f[2] = pz * L / 2
    f[4] = -pz * L**2 / 12  # Moment about y
    f[5] = py * L**2 / 12   # Moment about z
    f[6] = px * L / 2
    f[7] = py * L / 2
    f[8] = pz * L / 2
    f[10] = pz * L**2 / 12
    f[11] = -py * L**2 / 12
    
    return f

# Assemble global stiffness matrix
K_global = np.zeros((n_dof, n_dof))
F_global = np.zeros(n_dof)

# Store transformation matrices and lengths for post-processing
element_data = []

for elem in elements:
    n1, n2 = elem['nodes']
    coord1 = nodes[n1]
    coord2 = nodes[n2]
    
    T, L = transformation_matrix(coord1, coord2)
    k_local = local_stiffness_matrix(elem['A'], elem['Iy'], elem['Iz'], elem['J'], L)
    k_global = T.T @ k_local @ T
    
    # DOF indices
    dof1 = np.arange(n1 * 6, n1 * 6 + 6)
    dof2 = np.arange(n2 * 6, n2 * 6 + 6)
    dofs = np.concatenate([dof1, dof2])
    
    # Add to global stiffness
    for i, dof_i in enumerate(dofs):
        for j, dof_j in enumerate(dofs):
            K_global[dof_i, dof_j] += k_global[i, j]
    
    # Apply distributed loads
    p_global = np.array([0, 0, 0])
    
    # All beams have vertical load (negative Z)
    if elem['type'] in ['xbeam', 'ybeam']:
        p_global[2] = -10  # N/mm downward
    
    # Transform load to local coordinates
    vec = coord2 - coord1
    vec = vec / L
    
    if abs(vec[0]) < 0.9:
        v = np.array([1, 0, 0])
    else:
        v = np.array([0, 1, 0])
    
    local_z = np.cross(vec, v)
    local_z = local_z / np.linalg.norm(local_z)
    local_y = np.cross(local_z, vec)
    local_y = local_y / np.linalg.norm(local_y)
    
    R = np.array([vec, local_y, local_z])
    p_local = R @ p_global
    
    f_local = local_load_vector(L, p_local)
    f_global = T.T @ f_local
    
    for i, dof in enumerate(dofs):
        F_global[dof] += f_global[i]
    
    # Store for post-processing
    element_data.append({
        'elem': elem,
        'T': T,
        'L': L,
        'k_local': k_local,
        'nodes': (n1, n2),
        'coords': (coord1, coord2)
    })

# Apply lateral load on columns at X=0
# Uniform load w=100 N/mm in X-direction along column height
for elem_idx, elem in enumerate(elements):
    if elem['type'] == 'column':
        n1, n2 = elem['nodes']
        coord1 = nodes[n1]
        coord2 = nodes[n2]
        
        # Check if column is at X=0
        if abs(coord1[0]) < 1 and abs(coord2[0]) < 1:
            L = element_data[elem_idx]['L']
            T = element_data[elem_idx]['T']
            
            # Load in global X-direction
            p_global = np.array([100, 0, 0])  # N/mm
            
            # Transform to local
            R = T[:3, :3]
            p_local = R @ p_global
            
            f_local = local_load_vector(L, p_local)
            f_global = T.T @ f_local
            
            dof1 = np.arange(n1 * 6, n1 * 6 + 6)
            dof2 = np.arange(n2 * 6, n2 * 6 + 6)
            dofs = np.concatenate([dof1, dof2])
            
            for i, dof in enumerate(dofs):
                F_global[dof] += f_global[i]

# Apply boundary conditions (fix bottom nodes)
fixed_dofs = []
for node_id in range(12):  # Bottom nodes (k=0)
    for d in range(6):
        fixed_dofs.append(node_id * 6 + d)

free_dofs = np.setdiff1d(np.arange(n_dof), fixed_dofs)

# Solve system
K_reduced = K_global[np.ix_(free_dofs, free_dofs)]
F_reduced = F_global[free_dofs]

U_reduced = solve(K_reduced, F_reduced)

# Full displacement vector
U_global = np.zeros(n_dof)
U_global[free_dofs] = U_reduced

# Extract nodal displacements
displacements = U_global.reshape((n_nodes, 6))

print("\n=== Sample Nodal Displacements ===")
print("Node | X(mm) | Y(mm) | Z(mm) | ux(mm) | uy(mm) | uz(mm)")
print("-" * 70)
for i in [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]:  # Top floor nodes
    coord = nodes[i]
    disp = displacements[i]
    print(f"{i:4d} | {coord[0]:5.0f} | {coord[1]:5.0f} | {coord[2]:5.0f} | "
          f"{disp[0]:7.3f} | {disp[1]:7.3f} | {disp[2]:7.3f}")

# Calculate element forces
print("\n=== Calculating Internal Forces ===")

element_forces = []
for idx, edata in enumerate(element_data):
    n1, n2 = edata['nodes']
    
    # Global displacements
    u1_global = U_global[n1*6:(n1+1)*6]
    u2_global = U_global[n2*6:(n2+1)*6]
    u_global = np.concatenate([u1_global, u2_global])
    
    # Transform to local
    u_local = edata['T'] @ u_global
    
    # Local forces
    f_local = edata['k_local'] @ u_local
    
    # Extract force components at start node
    N = f_local[0]  # Axial
    Vy = f_local[1]  # Shear in local y
    Vz = f_local[2]  # Shear in local z
    Mx = f_local[3]  # Torsion
    My = f_local[4]  # Moment about local y
    Mz = f_local[5]  # Moment about local z
    
    element_forces.append({
        'element': idx,
        'type': edata['elem']['type'],
        'N': N,
        'Vy': Vy,
        'Vz': Vz,
        'Mx': Mx,
        'My': My,
        'Mz': Mz,
        'L': edata['L']
    })

print(f"Computed forces for {len(element_forces)} elements")

# Print sample forces
print("\n=== Sample Element Forces ===")
print("Elem | Type   | N(N)      | Vy(N)     | Vz(N)     | My(N·mm)  | Mz(N·mm)")
print("-" * 80)
for i in range(min(10, len(element_forces))):
    ef = element_forces[i]
    print(f"{ef['element']:4d} | {ef['type']:6s} | {ef['N']:9.1f} | {ef['Vy']:9.1f} | "
          f"{ef['Vz']:9.1f} | {ef['My']:9.1f} | {ef['Mz']:9.1f}")

# Visualization
fig = plt.figure(figsize=(18, 12))

# 1. Deformed shape
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
scale = 50  # Deformation scale factor

for edata in element_data:
    n1, n2 = edata['nodes']
    coord1 = nodes[n1]
    coord2 = nodes[n2]
    disp1 = displacements[n1][:3]
    disp2 = displacements[n2][:3]
    
    # Original
    ax1.plot([coord1[0], coord2[0]], [coord1[1], coord2[1]], 
             [coord1[2], coord2[2]], 'b-', alpha=0.3, linewidth=0.5)
    
    # Deformed
    def_coord1 = coord1 + disp1 * scale
    def_coord2 = coord2 + disp2 * scale
    ax1.plot([def_coord1[0], def_coord2[0]], [def_coord1[1], def_coord2[1]], 
             [def_coord1[2], def_coord2[2]], 'r-', linewidth=1.5)

ax1.set_xlabel('X (mm)')
ax1.set_ylabel('Y (mm)')
ax1.set_zlabel('Z (mm)')
ax1.set_title(f'Deformed Shape (scale={scale}x)')

# 2. X-displacement
ax2 = fig.add_subplot(2, 3, 2, projection='3d')
for i, (node_id, coord) in enumerate(nodes.items()):
    ux = displacements[i][0]
    color = cm.jet((ux - displacements[:, 0].min()) / 
                   (displacements[:, 0].max() - displacements[:, 0].min() + 1e-10))
    ax2.scatter(coord[0], coord[1], coord[2], c=[color], s=20)
ax2.set_title('X-Displacement (ux)')
ax2.set_xlabel('X (mm)')
ax2.set_ylabel('Y (mm)')
ax2.set_zlabel('Z (mm)')

# 3. Z-displacement
ax3 = fig.add_subplot(2, 3, 3, projection='3d')
for i, (node_id, coord) in enumerate(nodes.items()):
    uz = displacements[i][2]
    color = cm.jet((uz - displacements[:, 2].min()) / 
                   (displacements[:, 2].max() - displacements[:, 2].min() + 1e-10))
    ax3.scatter(coord[0], coord[1], coord[2], c=[color], s=20)
ax3.set_title('Z-Displacement (uz)')
ax3.set_xlabel('X (mm)')
ax3.set_ylabel('Y (mm)')
ax3.set_zlabel('Z (mm)')

# 4. Axial force diagram
ax4 = fig.add_subplot(2, 3, 4, projection='3d')
N_values = [ef['N'] for ef in element_forces]
N_min, N_max = min(N_values), max(N_values)
for idx, edata in enumerate(element_data):
    n1, n2 = edata['nodes']
    coord1, coord2 = edata['coords']
    N = element_forces[idx]['N']
    color = cm.seismic((N - N_min) / (N_max - N_min + 1e-10))
    ax4.plot([coord1[0], coord2[0]], [coord1[1], coord2[1]], 
             [coord1[2], coord2[2]], color=color, linewidth=2)
ax4.set_title('Axial Force N')
ax4.set_xlabel('X (mm)')
ax4.set_ylabel('Y (mm)')
ax4.set_zlabel('Z (mm)')

# 5. Shear force Vz
ax5 = fig.add_subplot(2, 3, 5, projection='3d')
Vz_values = [abs(ef['Vz']) for ef in element_forces]
Vz_max = max(Vz_values) if max(Vz_values) > 0 else 1
for idx, edata in enumerate(element_data):
    n1, n2 = edata['nodes']
    coord1, coord2 = edata['coords']
    Vz = abs(element_forces[idx]['Vz'])
    color = cm.hot(Vz / Vz_max)
    ax5.plot([coord1[0], coord2[0]], [coord1[1], coord2[1]], 
             [coord1[2], coord2[2]], color=color, linewidth=2)
ax5.set_title('Shear Force |Vz|')
ax5.set_xlabel('X (mm)')
ax5.set_ylabel('Y (mm)')
ax5.set_zlabel('Z (mm)')

# 6. Bending moment
ax6 = fig.add_subplot(2, 3, 6, projection='3d')
M_values = [np.sqrt(ef['My']**2 + ef['Mz']**2) for ef in element_forces]
M_max = max(M_values) if max(M_values) > 0 else 1
for idx, edata in enumerate(element_data):
    n1, n2 = edata['nodes']
    coord1, coord2 = edata['coords']
    M = np.sqrt(element_forces[idx]['My']**2 + element_forces[idx]['Mz']**2)
    color = cm.plasma(M / M_max)
    ax6.plot([coord1[0], coord2[0]], [coord1[1], coord2[1]], 
             [coord1[2], coord2[2]], color=color, linewidth=2)
ax6.set_title('Bending Moment |M|')
ax6.set_xlabel('X (mm)')
ax6.set_ylabel('Y (mm)')
ax6.set_zlabel('Z (mm)')

plt.tight_layout()
plt.savefig('frame_analysis_results.png', dpi=150, bbox_inches='tight')
print("\n=== Results saved to 'frame_analysis_results.png' ===")

# Summary statistics
print("\n=== Displacement Summary ===")
print(f"Max ux: {displacements[:, 0].max():.3f} mm")
print(f"Min ux: {displacements[:, 0].min():.3f} mm")
print(f"Max uy: {displacements[:, 1].max():.3f} mm")
print(f"Min uy: {displacements[:, 1].min():.3f} mm")
print(f"Max uz: {displacements[:, 2].max():.3f} mm")
print(f"Min uz: {displacements[:, 2].min():.3f} mm")

print("\n=== Force Summary ===")
print(f"Max axial force: {max(N_values):.1f} N")
print(f"Min axial force: {min(N_values):.1f} N")
print(f"Max shear Vz: {max([abs(ef['Vz']) for ef in element_forces]):.1f} N")
print(f"Max bending moment: {max(M_values):.1f} N·mm")

plt.show()
