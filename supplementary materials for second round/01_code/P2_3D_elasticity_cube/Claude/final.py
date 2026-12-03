import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.sparse import lil_matrix, csr_matrix, diags
from scipy.sparse.linalg import spsolve
import time

print("="*60)
print("3D ELASTICITY SOLVER - FINITE DIFFERENCE METHOD")
print("="*60)

# Problem parameters
E = 3e6  # Elastic modulus in Pa (3 MPa)
nu = 0.4  # Poisson's ratio
Lx, Ly, Lz = 1.0, 1.0, 1.0  # Domain dimensions in meters

# Grid discretization - reduced for faster computation
nx, ny, nz = 11, 11, 11  # Reduced grid for speed
dx = Lx / (nx - 1)
dy = Ly / (ny - 1)
dz = Lz / (nz - 1)

# Lame parameters
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))

print(f"\nDomain: [{Lx}m × {Ly}m × {Lz}m]")
print(f"Grid: {nx} × {ny} × {nz} = {nx*ny*nz} nodes")
print(f"Grid spacing: dx={dx:.3f}m, dy={dy:.3f}m, dz={dz:.3f}m")
print(f"Elastic modulus E = {E/1e6} MPa")
print(f"Poisson's ratio ν = {nu}")
print(f"Lamé parameters: λ = {lam/1e6:.3f} MPa, μ = {mu/1e6:.3f} MPa")

# Create coordinate arrays
x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)
z = np.linspace(0, Lz, nz)

# Total degrees of freedom
n_nodes = nx * ny * nz
n_dof = 3 * n_nodes

print(f"Total DOFs: {n_dof}")

# Optimized assembly using vectorization
start_time = time.time()
print("\n" + "="*60)
print("ASSEMBLING STIFFNESS MATRIX (optimized)...")
print("="*60)

# Pre-compute finite difference coefficients
dx2_inv = 1.0 / dx**2
dy2_inv = 1.0 / dy**2
dz2_inv = 1.0 / dz**2
dxdy_inv = 1.0 / (4 * dx * dy)
dxdz_inv = 1.0 / (4 * dx * dz)
dydz_inv = 1.0 / (4 * dy * dz)

# Use DOK format for faster assembly
from scipy.sparse import dok_matrix
K = dok_matrix((n_dof, n_dof))

def node_index(i, j, k):
    return i + j * nx + k * nx * ny

def dof_indices(i, j, k):
    n = node_index(i, j, k)
    return 3*n, 3*n+1, 3*n+2

# Optimized assembly - process nodes in blocks
print("Processing interior nodes...")
node_count = 0
total_interior = (nx-2) * (ny-2) * (nz-2)

for k in range(1, nz-1):
    if k % 2 == 1:
        print(f"  Layer {k}/{nz-2} ({100*k/(nz-2):.1f}%)")
    
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            node_count += 1
            idx_ux, idx_uy, idx_uz = dof_indices(i, j, k)
            
            # Get neighboring DOF indices
            dof_im1 = dof_indices(i-1, j, k)
            dof_ip1 = dof_indices(i+1, j, k)
            dof_jm1 = dof_indices(i, j-1, k)
            dof_jp1 = dof_indices(i, j+1, k)
            dof_km1 = dof_indices(i, j, k-1)
            dof_kp1 = dof_indices(i, j, k+1)
            
            # Corner neighbors for cross derivatives
            dof_ipjp = dof_indices(i+1, j+1, k)
            dof_ipjm = dof_indices(i+1, j-1, k)
            dof_imjp = dof_indices(i-1, j+1, k)
            dof_imjm = dof_indices(i-1, j-1, k)
            
            dof_ipkp = dof_indices(i+1, j, k+1)
            dof_ipkm = dof_indices(i+1, j, k-1)
            dof_imkp = dof_indices(i-1, j, k+1)
            dof_imkm = dof_indices(i-1, j, k-1)
            
            dof_jpkp = dof_indices(i, j+1, k+1)
            dof_jpkm = dof_indices(i, j+1, k-1)
            dof_jmkp = dof_indices(i, j-1, k+1)
            dof_jmkm = dof_indices(i, j-1, k-1)
            
            # ===== UX EQUATION =====
            # Self terms
            K[idx_ux, idx_ux] = -2*(lam+2*mu)*dx2_inv - 2*mu*dy2_inv - 2*mu*dz2_inv
            
            # ux neighbors
            K[idx_ux, dof_im1[0]] = (lam+2*mu)*dx2_inv
            K[idx_ux, dof_ip1[0]] = (lam+2*mu)*dx2_inv
            K[idx_ux, dof_jm1[0]] = mu*dy2_inv
            K[idx_ux, dof_jp1[0]] = mu*dy2_inv
            K[idx_ux, dof_km1[0]] = mu*dz2_inv
            K[idx_ux, dof_kp1[0]] = mu*dz2_inv
            
            # uy cross terms (d²uy/dxdy)
            K[idx_ux, dof_ipjp[1]] = (lam+mu)*dxdy_inv
            K[idx_ux, dof_ipjm[1]] = -(lam+mu)*dxdy_inv
            K[idx_ux, dof_imjp[1]] = -(lam+mu)*dxdy_inv
            K[idx_ux, dof_imjm[1]] = (lam+mu)*dxdy_inv
            
            # uz cross terms (d²uz/dxdz)
            K[idx_ux, dof_ipkp[2]] = (lam+mu)*dxdz_inv
            K[idx_ux, dof_ipkm[2]] = -(lam+mu)*dxdz_inv
            K[idx_ux, dof_imkp[2]] = -(lam+mu)*dxdz_inv
            K[idx_ux, dof_imkm[2]] = (lam+mu)*dxdz_inv
            
            # ===== UY EQUATION =====
            # Self terms
            K[idx_uy, idx_uy] = -2*mu*dx2_inv - 2*(lam+2*mu)*dy2_inv - 2*mu*dz2_inv
            
            # uy neighbors
            K[idx_uy, dof_im1[1]] = mu*dx2_inv
            K[idx_uy, dof_ip1[1]] = mu*dx2_inv
            K[idx_uy, dof_jm1[1]] = (lam+2*mu)*dy2_inv
            K[idx_uy, dof_jp1[1]] = (lam+2*mu)*dy2_inv
            K[idx_uy, dof_km1[1]] = mu*dz2_inv
            K[idx_uy, dof_kp1[1]] = mu*dz2_inv
            
            # ux cross terms (d²ux/dxdy)
            K[idx_uy, dof_ipjp[0]] = (lam+mu)*dxdy_inv
            K[idx_uy, dof_ipjm[0]] = -(lam+mu)*dxdy_inv
            K[idx_uy, dof_imjp[0]] = -(lam+mu)*dxdy_inv
            K[idx_uy, dof_imjm[0]] = (lam+mu)*dxdy_inv
            
            # uz cross terms (d²uz/dydz)
            K[idx_uy, dof_jpkp[2]] = (lam+mu)*dydz_inv
            K[idx_uy, dof_jpkm[2]] = -(lam+mu)*dydz_inv
            K[idx_uy, dof_jmkp[2]] = -(lam+mu)*dydz_inv
            K[idx_uy, dof_jmkm[2]] = (lam+mu)*dydz_inv
            
            # ===== UZ EQUATION =====
            # Self terms
            K[idx_uz, idx_uz] = -2*mu*dx2_inv - 2*mu*dy2_inv - 2*(lam+2*mu)*dz2_inv
            
            # uz neighbors
            K[idx_uz, dof_im1[2]] = mu*dx2_inv
            K[idx_uz, dof_ip1[2]] = mu*dx2_inv
            K[idx_uz, dof_jm1[2]] = mu*dy2_inv
            K[idx_uz, dof_jp1[2]] = mu*dy2_inv
            K[idx_uz, dof_km1[2]] = (lam+2*mu)*dz2_inv
            K[idx_uz, dof_kp1[2]] = (lam+2*mu)*dz2_inv
            
            # ux cross terms (d²ux/dxdz)
            K[idx_uz, dof_ipkp[0]] = (lam+mu)*dxdz_inv
            K[idx_uz, dof_ipkm[0]] = -(lam+mu)*dxdz_inv
            K[idx_uz, dof_imkp[0]] = -(lam+mu)*dxdz_inv
            K[idx_uz, dof_imkm[0]] = (lam+mu)*dxdz_inv
            
            # uy cross terms (d²uy/dydz)
            K[idx_uz, dof_jpkp[1]] = (lam+mu)*dydz_inv
            K[idx_uz, dof_jpkm[1]] = -(lam+mu)*dydz_inv
            K[idx_uz, dof_jmkp[1]] = -(lam+mu)*dydz_inv
            K[idx_uz, dof_jmkm[1]] = (lam+mu)*dydz_inv

assembly_time = time.time() - start_time
print(f"\nAssembly complete! Time: {assembly_time:.2f} seconds")

# Convert to CSR format
print("Converting to CSR format...")
K = K.tocsr()

# Initialize solution and RHS
F = np.zeros(n_dof)

# Apply boundary conditions
print("\n" + "="*60)
print("APPLYING BOUNDARY CONDITIONS...")
print("="*60)

fixed_dofs = []
prescribed_dofs = []

# Bottom surface (z=0): fully fixed
k = 0
for j in range(ny):
    for i in range(nx):
        idx_ux, idx_uy, idx_uz = dof_indices(i, j, k)
        fixed_dofs.extend([idx_ux, idx_uy, idx_uz])

print(f"Fixed DOFs (z=0): {len(fixed_dofs)}")

# Top surface (z=1, x∈[0,0.5], y∈[0,0.5]): uz = 0.1m
k = nz - 1
uz_prescribed = 0.1  # meters
prescribed_count = 0
for j in range(ny):
    for i in range(nx):
        if x[i] <= 0.5 and y[j] <= 0.5:
            idx_ux, idx_uy, idx_uz = dof_indices(i, j, k)
            prescribed_dofs.append((idx_uz, uz_prescribed))
            prescribed_count += 1

print(f"Prescribed DOFs (z=1, quarter area): {prescribed_count}")

# Apply essential boundary conditions
print("Modifying system matrices...")
bc_start = time.time()

# Fixed DOFs
for dof in fixed_dofs:
    F -= K[:, dof].toarray().flatten() * 0.0
    K[dof, :] = 0
    K[:, dof] = 0
    K[dof, dof] = 1.0
    F[dof] = 0.0

# Prescribed DOFs
for dof, value in prescribed_dofs:
    F -= K[:, dof].toarray().flatten() * value
    K[dof, :] = 0
    K[:, dof] = 0
    K[dof, dof] = 1.0
    F[dof] = value

bc_time = time.time() - bc_start
print(f"BC application time: {bc_time:.2f} seconds")

# Solve the system
print("\n" + "="*60)
print("SOLVING LINEAR SYSTEM...")
print("="*60)
print(f"System size: {n_dof} × {n_dof}")
print(f"Non-zero entries: {K.nnz}")
print(f"Sparsity: {100*(1-K.nnz/(n_dof**2)):.4f}%")

solve_start = time.time()
U = spsolve(K, F)
solve_time = time.time() - solve_start

print(f"Solution time: {solve_time:.2f} seconds")
print(f"Total time: {time.time() - start_time:.2f} seconds")

# Extract displacement fields
ux = U[0::3].reshape((nx, ny, nz))
uy = U[1::3].reshape((nx, ny, nz))
uz = U[2::3].reshape((nx, ny, nz))

print("\n" + "="*60)
print("DISPLACEMENT RESULTS")
print("="*60)
print(f"ux: min={np.min(ux):.6f}m, max={np.max(ux):.6f}m")
print(f"uy: min={np.min(uy):.6f}m, max={np.max(uy):.6f}m")
print(f"uz: min={np.min(uz):.6f}m, max={np.max(uz):.6f}m")

# Calculate strains
print("\n" + "="*60)
print("CALCULATING STRAINS...")
print("="*60)

exx = np.zeros((nx, ny, nz))
eyy = np.zeros((nx, ny, nz))
ezz = np.zeros((nx, ny, nz))
exy = np.zeros((nx, ny, nz))
exz = np.zeros((nx, ny, nz))
eyz = np.zeros((nx, ny, nz))

for k in range(1, nz-1):
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            exx[i,j,k] = (ux[i+1,j,k] - ux[i-1,j,k]) / (2*dx)
            eyy[i,j,k] = (uy[i,j+1,k] - uy[i,j-1,k]) / (2*dy)
            ezz[i,j,k] = (uz[i,j,k+1] - uz[i,j,k-1]) / (2*dz)
            
            exy[i,j,k] = 0.5 * ((ux[i,j+1,k] - ux[i,j-1,k]) / (2*dy) + 
                                (uy[i+1,j,k] - uy[i-1,j,k]) / (2*dx))
            exz[i,j,k] = 0.5 * ((ux[i,j,k+1] - ux[i,j,k-1]) / (2*dz) + 
                                (uz[i+1,j,k] - uz[i-1,j,k]) / (2*dx))
            eyz[i,j,k] = 0.5 * ((uy[i,j,k+1] - uy[i,j,k-1]) / (2*dz) + 
                                (uz[i,j+1,k] - uz[i,j-1,k]) / (2*dy))

# Calculate stresses
print("CALCULATING STRESSES...")

sxx = np.zeros((nx, ny, nz))
syy = np.zeros((nx, ny, nz))
szz = np.zeros((nx, ny, nz))
sxy = np.zeros((nx, ny, nz))
sxz = np.zeros((nx, ny, nz))
syz = np.zeros((nx, ny, nz))

for k in range(nx):
    for j in range(ny):
        for i in range(nx):
            trace = exx[i,j,k] + eyy[i,j,k] + ezz[i,j,k]
            sxx[i,j,k] = lam * trace + 2 * mu * exx[i,j,k]
            syy[i,j,k] = lam * trace + 2 * mu * eyy[i,j,k]
            szz[i,j,k] = lam * trace + 2 * mu * ezz[i,j,k]
            sxy[i,j,k] = 2 * mu * exy[i,j,k]
            sxz[i,j,k] = 2 * mu * exz[i,j,k]
            syz[i,j,k] = 2 * mu * eyz[i,j,k]

von_mises = np.sqrt(0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2 + 
                           6 * (sxy**2 + sxz**2 + syz**2)))

print("\n" + "="*60)
print("STRESS RESULTS (MPa)")
print("="*60)
print(f"σxx: min={np.min(sxx)/1e6:.3f}, max={np.max(sxx)/1e6:.3f}")
print(f"σyy: min={np.min(syy)/1e6:.3f}, max={np.max(syy)/1e6:.3f}")
print(f"σzz: min={np.min(szz)/1e6:.3f}, max={np.max(szz)/1e6:.3f}")
print(f"von Mises: min={np.min(von_mises)/1e6:.3f}, max={np.max(von_mises)/1e6:.3f}")

# Visualization
print("\n" + "="*60)
print("GENERATING VISUALIZATIONS...")
print("="*60)

X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

fig = plt.figure(figsize=(18, 12))

# 1. uz displacement
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
sc1 = ax1.scatter(X.flatten(), Y.flatten(), Z.flatten(), 
                  c=uz.flatten(), cmap='coolwarm', s=20, alpha=0.6)
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_zlabel('Z (m)')
ax1.set_title('uz Displacement (m)')
plt.colorbar(sc1, ax=ax1, shrink=0.5)

# 2. Displacement magnitude
ax2 = fig.add_subplot(2, 3, 2, projection='3d')
u_mag = np.sqrt(ux**2 + uy**2 + uz**2)
sc2 = ax2.scatter(X.flatten(), Y.flatten(), Z.flatten(), 
                  c=u_mag.flatten(), cmap='viridis', s=20, alpha=0.6)
ax2.set_xlabel('X (m)')
ax2.set_ylabel('Y (m)')
ax2.set_zlabel('Z (m)')
ax2.set_title('Displacement Magnitude (m)')
plt.colorbar(sc2, ax=ax2, shrink=0.5)

# 3. εzz strain
ax3 = fig.add_subplot(2, 3, 3, projection='3d')
sc3 = ax3.scatter(X.flatten(), Y.flatten(), Z.flatten(), 
                  c=ezz.flatten(), cmap='RdBu_r', s=20, alpha=0.6)
ax3.set_xlabel('X (m)')
ax3.set_ylabel('Y (m)')
ax3.set_zlabel('Z (m)')
ax3.set_title('εzz Strain')
plt.colorbar(sc3, ax=ax3, shrink=0.5)

# 4. σzz stress
ax4 = fig.add_subplot(2, 3, 4, projection='3d')
sc4 = ax4.scatter(X.flatten(), Y.flatten(), Z.flatten(), 
                  c=szz.flatten()/1e6, cmap='RdBu_r', s=20, alpha=0.6)
ax4.set_xlabel('X (m)')
ax4.set_ylabel('Y (m)')
ax4.set_zlabel('Z (m)')
ax4.set_title('σzz Stress (MPa)')
plt.colorbar(sc4, ax=ax4, shrink=0.5)

# 5. Von Mises stress
ax5 = fig.add_subplot(2, 3, 5, projection='3d')
sc5 = ax5.scatter(X.flatten(), Y.flatten(), Z.flatten(), 
                  c=von_mises.flatten()/1e6, cmap='hot', s=20, alpha=0.6)
ax5.set_xlabel('X (m)')
ax5.set_ylabel('Y (m)')
ax5.set_zlabel('Z (m)')
ax5.set_title('Von Mises Stress (MPa)')
plt.colorbar(sc5, ax=ax5, shrink=0.5)

# 6. Deformed shape
ax6 = fig.add_subplot(2, 3, 6, projection='3d')
scale = 2.0
X_def = X + scale * ux
Y_def = Y + scale * uy
Z_def = Z + scale * uz
sc6 = ax6.scatter(X_def.flatten(), Y_def.flatten(), Z_def.flatten(), 
                  c=u_mag.flatten(), cmap='viridis', s=20, alpha=0.6)
ax6.set_xlabel('X (m)')
ax6.set_ylabel('Y (m)')
ax6.set_zlabel('Z (m)')
ax6.set_title(f'Deformed Shape (×{scale})')
plt.colorbar(sc6, ax=ax6, shrink=0.5)

plt.tight_layout()
plt.savefig('3d_elasticity_results.png', dpi=150, bbox_inches='tight')
print("✓ Results saved to '3d_elasticity_results.png'")
plt.show()

print("\n" + "="*60)
print("SOLUTION COMPLETE!")
print("="*60)
