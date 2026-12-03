import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Material properties
E = 3e6  # Pa (3 MPa)
nu = 0.4
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))

# Domain
L = 1.0
nx = 11
ny = 11
nz = 11
h = L / (nx - 1)
x = np.linspace(0, L, nx)
y = np.linspace(0, L, ny)
z = np.linspace(0, L, nz)

# Total degrees of freedom
ndof = 3 * nx * ny * nz

# Function to get global dof index
def get_global(comp, i, j, k, nx, ny):
    return ((k * ny + j) * nx + i) * 3 + comp

# Finite difference coefficient functions (raw values, divide by h^2 or 2h later)
def get_second_coeffs(pos, n):
    if pos == 0:
        return {0: 2, 1: -5, 2: 4, 3: -1}
    elif pos == n - 1:
        return {0: 2, -1: -5, -2: 4, -3: -1}
    else:
        return {-1: 1, 0: -2, 1: 1}

def get_first_coeffs(pos, n):
    if pos == 0:
        return {0: -3, 1: 4, 2: -1}
    elif pos == n - 1:
        return {0: 3, -1: -4, -2: 1}
    else:
        return {-1: -1, 1: 1}

# Function to get momentum coefficients for a given component at (i,j,k)
def get_momentum_coeffs(comp, i, j, k, nx, ny, nz, h):
    h2 = h * h
    coeffs = {}
    lmu = lambda_ + mu

    # Nabla^2 part for the component field (comp)
    c = comp
    nabla2_raw = {}

    # Second deriv in x
    off_dict = get_second_coeffs(i, nx)
    for off, raw in off_dict.items():
        ip = i + off
        if 0 <= ip < nx:
            col = get_global(c, ip, j, k, nx, ny)
            nabla2_raw[col] = nabla2_raw.get(col, 0.0) + raw

    # Second deriv in y
    off_dict = get_second_coeffs(j, ny)
    for off, raw in off_dict.items():
        jp = j + off
        if 0 <= jp < ny:
            col = get_global(c, i, jp, k, nx, ny)
            nabla2_raw[col] = nabla2_raw.get(col, 0.0) + raw

    # Second deriv in z
    off_dict = get_second_coeffs(k, nz)
    for off, raw in off_dict.items():
        kp = k + off
        if 0 <= kp < nz:
            col = get_global(c, i, j, kp, nx, ny)
            nabla2_raw[col] = nabla2_raw.get(col, 0.0) + raw

    # Apply mu / h^2 to nabla2
    for col, raw in nabla2_raw.items():
        coeffs[col] = mu / h2 * raw

    # Grad div part: (lambda + mu) * d_long (div u)
    grad_div_raw = {}

    if comp == 0:  # x-momentum, long dir x
        off_long = get_first_coeffs(i, nx)
        for off, raw_long in off_long.items():
            i_s = i + off
            j_s = j
            k_s = k
            if not (0 <= i_s < nx):
                continue  # Should not happen
            # ux contrib to div: d_x ux at i_s
            off_sub = get_first_coeffs(i_s, nx)
            for off_sub, raw_sub in off_sub.items():
                ip = i_s + off_sub
                if 0 <= ip < nx:
                    col = get_global(0, ip, j_s, k_s, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub
            # uy contrib: d_y uy at j_s
            off_sub = get_first_coeffs(j_s, ny)
            for off_sub, raw_sub in off_sub.items():
                jp = j_s + off_sub
                if 0 <= jp < ny:
                    col = get_global(1, i_s, jp, k_s, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub
            # uz contrib: d_z uz at k_s
            off_sub = get_first_coeffs(k_s, nz)
            for off_sub, raw_sub in off_sub.items():
                kp = k_s + off_sub
                if 0 <= kp < nz:
                    col = get_global(2, i_s, j_s, kp, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub

    elif comp == 1:  # y-momentum, long dir y
        off_long = get_first_coeffs(j, ny)
        for off, raw_long in off_long.items():
            i_s = i
            j_s = j + off
            k_s = k
            if not (0 <= j_s < ny):
                continue
            # ux contrib: d_x ux at i_s
            off_sub = get_first_coeffs(i_s, nx)
            for off_sub, raw_sub in off_sub.items():
                ip = i_s + off_sub
                if 0 <= ip < nx:
                    col = get_global(0, ip, j_s, k_s, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub
            # uy contrib: d_y uy at j_s
            off_sub = get_first_coeffs(j_s, ny)
            for off_sub, raw_sub in off_sub.items():
                jp = j_s + off_sub
                if 0 <= jp < ny:
                    col = get_global(1, i_s, jp, k_s, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub
            # uz contrib: d_z uz at k_s
            off_sub = get_first_coeffs(k_s, nz)
            for off_sub, raw_sub in off_sub.items():
                kp = k_s + off_sub
                if 0 <= kp < nz:
                    col = get_global(2, i_s, j_s, kp, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub

    elif comp == 2:  # z-momentum, long dir z
        off_long = get_first_coeffs(k, nz)
        for off, raw_long in off_long.items():
            i_s = i
            j_s = j
            k_s = k + off
            if not (0 <= k_s < nz):
                continue
            # ux contrib: d_x ux at i_s
            off_sub = get_first_coeffs(i_s, nx)
            for off_sub, raw_sub in off_sub.items():
                ip = i_s + off_sub
                if 0 <= ip < nx:
                    col = get_global(0, ip, j_s, k_s, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub
            # uy contrib: d_y uy at j_s
            off_sub = get_first_coeffs(j_s, ny)
            for off_sub, raw_sub in off_sub.items():
                jp = j_s + off_sub
                if 0 <= jp < ny:
                    col = get_global(1, i_s, jp, k_s, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub
            # uz contrib: d_z uz at k_s
            off_sub = get_first_coeffs(k_s, nz)
            for off_sub, raw_sub in off_sub.items():
                kp = k_s + off_sub
                if 0 <= kp < nz:
                    col = get_global(2, i_s, j_s, kp, nx, ny)
                    grad_div_raw[col] = grad_div_raw.get(col, 0.0) + raw_long * raw_sub

    # Apply lmu / (4 * h^2) to grad_div
    for col, raw in grad_div_raw.items():
        coeffs[col] = coeffs.get(col, 0.0) + lmu / (4 * h2) * raw

    return coeffs

# Assemble the system A u = b
A = lil_matrix((ndof, ndof))
b = np.zeros(ndof)

half_idx = int((nx - 1) / 2)  # i <= 5 for x <= 0.5 since linspace 0 to 1 with 11 points

for k in range(nz):
    for j in range(ny):
        for i in range(nx):
            for comp in range(3):
                row = get_global(comp, i, j, k, nx, ny)
                # Check Dirichlet BC
                is_dirichlet = False
                val = 0.0
                if k == 0:
                    is_dirichlet = True
                    val = 0.0
                elif k == nz - 1 and comp == 2 and i <= half_idx and j <= half_idx:
                    is_dirichlet = True
                    val = 0.1
                if is_dirichlet:
                    A[row, row] = 1.0
                    b[row] = val
                else:
                    mom_coeffs = get_momentum_coeffs(comp, i, j, k, nx, ny, nz, h)
                    for col, coef in mom_coeffs.items():
                        A[row, col] += coef
                    # b[row] = 0 already

# Solve the system
A = A.tocsr()
u_vec = spsolve(A, b)

# Reshape to grids: shape (nz, ny, nx)
ux = u_vec[0::3].reshape((nz, ny, nx))
uy = u_vec[1::3].reshape((nz, ny, nx))
uz = u_vec[2::3].reshape((nz, ny, nx))

# Function to compute strain components (example: full strains at nodes using central FD where possible, one-sided at boundaries)
# For brevity, compute epsilon_xx, epsilon_yy, epsilon_zz, and von Mises stress for visualization
def compute_strains(ux, uy, uz, x, y, z, h, nx, ny, nz):
    eps_xx = np.zeros((nz, ny, nx))
    eps_yy = np.zeros((nz, ny, nx))
    eps_zz = np.zeros((nz, ny, nx))
    eps_xy = np.zeros((nz, ny, nx))
    eps_xz = np.zeros((nz, ny, nx))
    eps_yz = np.zeros((nz, ny, nx))

    # Use central differences for interior, one-sided for boundaries (simplified, using first-order near boundaries for speed)
    # Note: For full second-order, similar to above but omitted for brevity
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                # eps_xx = du_x / dx
                if i == 0:
                    eps_xx[k, j, i] = (ux[k, j, i+1] - ux[k, j, i]) / h
                elif i == nx-1:
                    eps_xx[k, j, i] = (ux[k, j, i] - ux[k, j, i-1]) / h
                else:
                    eps_xx[k, j, i] = (ux[k, j, i+1] - ux[k, j, i-1]) / (2 * h)

                # eps_yy = du_y / dy
                if j == 0:
                    eps_yy[k, j, i] = (uy[k, j+1, i] - uy[k, j, i]) / h
                elif j == ny-1:
                    eps_yy[k, j, i] = (uy[k, j, i] - uy[k, j-1, i]) / h
                else:
                    eps_yy[k, j, i] = (uy[k, j+1, i] - uy[k, j-1, i]) / (2 * h)

                # eps_zz = du_z / dz
                if k == 0:
                    eps_zz[k, j, i] = (uz[k+1, j, i] - uz[k, j, i]) / h
                elif k == nz-1:
                    eps_zz[k, j, i] = (uz[k, j, i] - uz[k-1, j, i]) / h
                else:
                    eps_zz[k, j, i] = (uz[k+1, j, i] - uz[k-1, j, i]) / (2 * h)

                # eps_xy = 0.5 * (du_x/dy + du_y/dx)
                dux_dy = (ux[k, j+1 if j < ny-1 else j, i] - ux[k, j-1 if j > 0 else j, i]) / (2 * h) if 0 < j < ny-1 else (ux[k, j, i] - ux[k, j, i]) / h  # approx
                duy_dx = (uy[k, j, i+1 if i < nx-1 else i] - uy[k, j, i-1 if i > 0 else i]) / (2 * h) if 0 < i < nx-1 else (uy[k, j, i] - uy[k, j, i]) / h
                eps_xy[k, j, i] = 0.5 * (dux_dy + duy_dx)

                # Similar for eps_xz, eps_yz (simplified)
                dux_dz = (ux[k+1 if k < nz-1 else k, j, i] - ux[k-1 if k > 0 else k, j, i]) / (2 * h) if 0 < k < nz-1 else (ux[k, j, i] - ux[k, j, i]) / h
                duz_dx = (uz[k, j, i+1 if i < nx-1 else i] - uz[k, j, i-1 if i > 0 else i]) / (2 * h) if 0 < i < nx-1 else (uz[k, j, i] - uz[k, j, i]) / h
                eps_xz[k, j, i] = 0.5 * (dux_dz + duz_dx)

                duy_dz = (uy[k+1 if k < nz-1 else k, j, i] - uy[k-1 if k > 0 else k, j, i]) / (2 * h) if 0 < k < nz-1 else (uy[k, j, i] - uy[k, j, i]) / h
                duz_dy = (uz[k, j+1 if j < ny-1 else j, i] - uz[k, j-1 if j > 0 else j, i]) / (2 * h) if 0 < j < ny-1 else (uz[k, j, i] - uz[k, j, i]) / h
                eps_yz[k, j, i] = 0.5 * (duy_dz + duz_dy)

    # Trace
    trace = eps_xx + eps_yy + eps_zz

    # Stresses
    sigma_xx = lambda_ * trace + 2 * mu * eps_xx
    sigma_yy = lambda_ * trace + 2 * mu * eps_yy
    sigma_zz = lambda_ * trace + 2 * mu * eps_zz
    sigma_xy = 2 * mu * eps_xy
    sigma_xz = 2 * mu * eps_xz
    sigma_yz = 2 * mu * eps_yz

    # Von Mises for visualization
    vm = np.sqrt(0.5 * ((sigma_xx - sigma_yy)**2 + (sigma_yy - sigma_zz)**2 + (sigma_zz - sigma_xx)**2 +
                        6 * (sigma_xy**2 + sigma_xz**2 + sigma_yz**2)))

    return eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz, sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_xz, sigma_yz, vm

# Compute strains and stresses
eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz, sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_xz, sigma_yz, vm = compute_strains(
    ux, uy, uz, x, y, z, h, nx, ny, nz
)

# Print some sample values (e.g., displacements at center top)
center_i = nx // 2
center_j = ny // 2
center_k = nz - 1
print(f"Displacement at center top (x=0.5, y=0.5, z=1): ux={ux[center_k, center_j, center_i]:.4f}, uy={uy[center_k, center_j, center_i]:.4f}, uz={uz[center_k, center_j, center_i]:.4f}")
print(f"Strain at center top: eps_xx={eps_xx[center_k, center_j, center_i]:.4f}, eps_yy={eps_yy[center_k, center_j, center_i]:.4f}, eps_zz={eps_zz[center_k, center_j, center_i]:.4f}")
print(f"Von Mises stress at center top: {vm[center_k, center_j, center_i]:.2f} Pa")

# 3D Visualization
fig = plt.figure(figsize=(15, 5))

# Plot 1: 3D quiver for displacements (subsampled)
ax1 = fig.add_subplot(131, projection='3d')
step = 3  # Subsample for visibility
ii = np.arange(0, nx, step)
jj = np.arange(0, ny, step)
kk = np.arange(0, nz, step)
xi, yi, zi = np.meshgrid(x[ii], y[jj], z[kk], indexing='ij')  # Shape (len(ii), len(jj), len(kk))

# Extract vectors, adjust order to match meshgrid
ux_q = ux[np.ix_(kk, jj, ii)].transpose(2, 1, 0)  # Now shape (len(ii), len(jj), len(kk))
uy_q = uy[np.ix_(kk, jj, ii)].transpose(2, 1, 0)
uz_q = uz[np.ix_(kk, jj, ii)].transpose(2, 1, 0)

# Scale arrows for visibility
scale = 0.5
ax1.quiver(xi.flatten(), yi.flatten(), zi.flatten(),
           ux_q.flatten() * scale, uy_q.flatten() * scale, uz_q.flatten() * scale,
           length=0.05, normalize=False)
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_zlabel('Z (m)')
ax1.set_title('Displacement Field (Quiver)')

# Plot 2: uz displacement on mid-plane slice (k = nz//2)
ax2 = fig.add_subplot(132)
mid_k = nz // 2
im2 = ax2.contourf(x, y, uz[mid_k, :, :].T, levels=20, cmap='viridis')  # Transpose for contourf
ax2.set_xlabel('X (m)')
ax2.set_ylabel('Y (m)')
ax2.set_title(f'Uz at z={z[mid_k]:.1f}m')
plt.colorbar(im2, ax=ax2)

# Plot 3: Von Mises stress on mid-plane slice
ax3 = fig.add_subplot(133)
im3 = ax3.contourf(x, y, vm[mid_k, :, :].T, levels=20, cmap='plasma')
ax3.set_xlabel('X (m)')
ax3.set_ylabel('Y (m)')
ax3.set_title(f'Von Mises Stress at z={z[mid_k]:.1f}m')
plt.colorbar(im3, ax=ax3)

plt.tight_layout()
plt.show()

# Additional 3D surface plot for uz at top (z=1)
fig2 = plt.figure()
ax = fig2.add_subplot(111, projection='3d')
top_k = nz - 1
X_top, Y_top = np.meshgrid(x, y)
surf = ax.plot_surface(X_top, Y_top, uz[top_k, :, :], cmap='viridis', edgecolor='none')
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Uz (m)')
ax.set_title('Uz Displacement at Top Surface (z=1m)')
fig2.colorbar(surf, shrink=0.5, aspect=20)
plt.show()
