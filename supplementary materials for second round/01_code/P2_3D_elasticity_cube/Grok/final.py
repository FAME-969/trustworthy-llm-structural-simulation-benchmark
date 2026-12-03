import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Parameters
N = 21  # Number of grid points per direction (odd for better centering)
L = 1.0
h = L / (N - 1)
E = 3e6  # Pa
nu = 0.4
lamb = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))
M = N * N * N
dof = 3 * M
rows = []
cols = []
vals = []
b = np.zeros(dof)

def get_index(i, j, k):
    return i + j * N + k * N * N

def get_mirrored_pos(i, j, k, di, dj, dk):
    ni = i + di
    if ni < 0:
        ni = -ni
    elif ni >= N:
        ni = 2 * (N - 1) - ni
    nj = j + dj
    if nj < 0:
        nj = -nj
    elif nj >= N:
        nj = 2 * (N - 1) - nj
    nk = k + dk
    if nk < 0:
        nk = -nk
    elif nk >= N:
        nk = 2 * (N - 1) - nk
    return ni, nj, nk

def add_dirichlet(m, d, value):
    dd = 3 * m + d
    rows.append(dd)
    cols.append(dd)
    vals.append(1.0)
    b[dd] = value

def add_momentum_eq(i, j, k, comp):
    m = get_index(i, j, k)
    dd_row = 3 * m + comp
    # Lap self term: mu * (-6 / h^2)
    rows.append(dd_row)
    cols.append(dd_row)
    vals.append(mu * (-6.0 / h**2))
    # Lap neighbor terms
    for dir_idx in range(3):
        if dir_idx == 0:
            base_var = i
            fixed1, fixed2 = j, k
            delta_pos = 1
            delta_neg = -1
        elif dir_idx == 1:
            base_var = j
            fixed1, fixed2 = i, k
            delta_pos = 1
            delta_neg = -1
        else:
            base_var = k
            fixed1, fixed2 = i, j
            delta_pos = 1
            delta_neg = -1
        has_m = base_var > 0
        has_p = base_var < N - 1
        coeff_nb = mu / h**2
        # Positive neighbor
        if has_p:
            if dir_idx == 0:
                m_p = get_index(i + 1, fixed1, fixed2)
            elif dir_idx == 1:
                m_p = get_index(fixed1, j + 1, fixed2)
            else:
                m_p = get_index(fixed1, fixed2, k + 1)
            rows.append(dd_row)
            cols.append(3 * m_p + comp)
            vals.append(coeff_nb)
            if not has_m:
                rows.append(dd_row)
                cols.append(3 * m_p + comp)
                vals.append(coeff_nb)
        # Negative neighbor
        if has_m:
            if dir_idx == 0:
                m_m = get_index(i - 1, fixed1, fixed2)
            elif dir_idx == 1:
                m_m = get_index(fixed1, j - 1, fixed2)
            else:
                m_m = get_index(fixed1, fixed2, k - 1)
            rows.append(dd_row)
            cols.append(3 * m_m + comp)
            vals.append(coeff_nb)
            if not has_p:
                rows.append(dd_row)
                cols.append(3 * m_m + comp)
                vals.append(coeff_nb)
    # Grad div term: (lamb + mu) * partial_comp (div u)
    lm = lamb + mu
    h1 = 2 * h
    coeff_p_div = lm / h1
    coeff_m_div = -lm / h1
    # Plus position for div
    di_p = 1 if comp == 0 else 0
    dj_p = 1 if comp == 1 else 0
    dk_p = 1 if comp == 2 else 0
    i_p, j_p, k_p = get_mirrored_pos(i, j, k, di_p, dj_p, dk_p)
    # Minus position for div
    di_m = -1 if comp == 0 else 0
    dj_m = -1 if comp == 1 else 0
    dk_m = -1 if comp == 2 else 0
    i_m, j_m, k_m = get_mirrored_pos(i, j, k, di_m, dj_m, dk_m)
    # For each div position, add its contributions
    for div_i, div_j, div_k, div_coeff in [(i_p, j_p, k_p, coeff_p_div), (i_m, j_m, k_m, coeff_m_div)]:
        # ux contribution (d/dx)
        c_plus_u = div_coeff / h1 * 1.0  # Wait, no: the inner first der is already / (2h), but wait, in code above I set c_plus_u = div_coeff / h1, but div_coeff = lm / (2h), wait no.
        # Correction: the partial_comp div = (div_p - div_m) / (2 h)
        # div = sum (u_{comp+1} - u_{comp-1}) / (2 h)
        # So overall / (2h) for partial_comp, / (2h) for each partial in div.
        # But in my code, coeff_p_div = lm / (2 h)
        # Then for the inner, c_plus_u = div_coeff * (1 / (2 h) )
        # Wait, yes, I have c_plus_u = div_coeff / h1 , but h1=2*h, so / (2 h)
        # Yes, div_coeff / (2 h) * 1 for the + in inner der.
        # Wait, the inner der coeff for + is +1/(2h), so total for that u: lm / (2h) * 1/(2h) = lm / (4 h^2)
        # But that's correct for the discretization.
        # Yes, the code has c_plus_u = div_coeff / h1 , but h1=2*h, div_coeff = lm/(2h), so lm/(2h) / (2h) = lm / (4 h^2)
        # Yes, and for second order central, the term is correct.
        # Now, implement as is.
        # ux d/dx
        iu_p, ju_p, ku_p = get_mirrored_pos(div_i, div_j, div_k, 1, 0, 0)
        m_ux_p = get_index(iu_p, ju_p, ku_p)
        rows.append(dd_row)
        cols.append(3 * m_ux_p + 0)
        vals.append(div_coeff * (1 / h1))  # +1/(2h) * div_coeff
        iu_m, ju_m, ku_m = get_mirrored_pos(div_i, div_j, div_k, -1, 0, 0)
        m_ux_m = get_index(iu_m, ju_m, ku_m)
        rows.append(dd_row)
        cols.append(3 * m_ux_m + 0)
        vals.append(div_coeff * (-1 / h1))  # -1/(2h)
        # uy d/dy
        iuy_p, juy_p, kuy_p = get_mirrored_pos(div_i, div_j, div_k, 0, 1, 0)
        m_uy_p = get_index(iuy_p, juy_p, kuy_p)
        rows.append(dd_row)
        cols.append(3 * m_uy_p + 1)
        vals.append(div_coeff * (1 / h1))
        iuy_m, juy_m, kuy_m = get_mirrored_pos(div_i, div_j, div_k, 0, -1, 0)
        m_uy_m = get_index(iuy_m, juy_m, kuy_m)
        rows.append(dd_row)
        cols.append(3 * m_uy_m + 1)
        vals.append(div_coeff * (-1 / h1))
        # uz d/dz
        iuz_p, juz_p, kuz_p = get_mirrored_pos(div_i, div_j, div_k, 0, 0, 1)
        m_uz_p = get_index(iuz_p, juz_p, kuz_p)
        rows.append(dd_row)
        cols.append(3 * m_uz_p + 2)
        vals.append(div_coeff * (1 / h1))
        iuz_m, juz_m, kuz_m = get_mirrored_pos(div_i, div_j, div_k, 0, 0, -1)
        m_uz_m = get_index(iuz_m, juz_m, kuz_m)
        rows.append(dd_row)
        cols.append(3 * m_uz_m + 2)
        vals.append(div_coeff * (-1 / h1))

# Main assembly loop
half = (N - 1) // 2
for k in range(N):
    for j in range(N):
        for i in range(N):
            m = get_index(i, j, k)
            on_bottom = (k == 0)
            on_top = (k == N - 1)
            loaded = on_top and (i <= half) and (j <= half)
            prescribed = [False, False, False]
            values = [0.0, 0.0, 0.0]
            if on_bottom:
                prescribed = [True, True, True]
                values = [0.0, 0.0, 0.0]
            if on_top and loaded:
                prescribed[2] = True
                values[2] = 0.1
            # Add Dirichlet
            for d in range(3):
                if prescribed[d]:
                    add_dirichlet(m, d, values[d])
            # Add momentum for non-prescribed dofs
            for d in range(3):
                if not prescribed[d]:
                    add_momentum_eq(i, j, k, d)

# Build and solve system
A = coo_matrix((vals, (rows, cols)), shape=(dof, dof)).tocsr()
U = spsolve(A, b)

# Reshape to fields (note: shape (Nx, Ny, Nz) for i=x, j=y, k=z
ux = np.zeros((N, N, N))
uy = np.zeros((N, N, N))
uz = np.zeros((N, N, N))
for k in range(N):
    for j in range(N):
        for i in range(N):
            m = get_index(i, j, k)
            ux[i, j, k] = U[3 * m]
            uy[i, j, k] = U[3 * m + 1]
            uz[i, j, k] = U[3 * m + 2]

# Compute strains using np.gradient (central diff interior, one-sided boundaries)
dudx, dudy, dudz = np.gradient(ux, h, axis=(0, 1, 2))
dvdx, dvdy, dvdz = np.gradient(uy, h, axis=(0, 1, 2))
dwdx, dwdy, dwdz = np.gradient(uz, h, axis=(0, 1, 2))

exx = dudx
eyy = dvdy
ezz = dwdz
exy = 0.5 * (dudy + dvdx)
exz = 0.5 * (dudz + dwdx)
eyz = 0.5 * (dvdz + dwdy)

# Compute stresses
trace = exx + eyy + ezz
sxx = lamb * trace + 2 * mu * exx
syy = lamb * trace + 2 * mu * eyy
szz = lamb * trace + 2 * mu * ezz
sxy = 2 * mu * exy
sxz = 2 * mu * exz
syz = 2 * mu * eyz

# 3D Visualizations
X, Y, Z = np.meshgrid(np.linspace(0, L, N), np.linspace(0, L, N), np.linspace(0, L, N), indexing='ij')

# 1. Displacement field: 3D quiver plot (subsampled)
fig1 = plt.figure(figsize=(10, 8))
ax1 = fig1.add_subplot(111, projection='3d')
step = max(1, N // 6)
idx = slice(None, None, step)
ax1.quiver(X[idx, idx, idx], Y[idx, idx, idx], Z[idx, idx, idx],
           ux[idx, idx, idx], uy[idx, idx, idx], uz[idx, idx, idx],
           length=0.05, arrow_length_ratio=0.1, normalize=False)
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_zlabel('Z (m)')
ax1.set_title('Displacement Field (Quiver Plot)')
plt.show()

# 2. uz displacement slice at mid-height
fig2, ax2 = plt.subplots(figsize=(8, 6))
mid = N // 2
im2 = ax2.contourf(X[mid, :, :], Y[mid, :, :], uz[mid, :, :], levels=20, cmap='Blues')
plt.colorbar(im2, ax=ax2, label='uz (m)')
ax2.set_xlabel('X (m)')
ax2.set_ylabel('Y (m)')
ax2.set_title('uz Displacement at Mid-Height (z=0.5 m)')
plt.show()

# 3. Strain field example: von Mises strain (simplified visualization via ezz slice)
fig3, ax3 = plt.subplots(figsize=(8, 6))
von_mises_strain = np.sqrt(2 * (exx**2 + eyy**2 + ezz**2 - exx*eyy - exx*ezz - eyy*ezz) + 12 * (exy**2 + exz**2 + eyz**2))
im3 = ax3.contourf(X[mid, :, :], Y[mid, :, :], von_mises_strain[mid, :, :], levels=20, cmap='Reds')
plt.colorbar(im3, ax=ax3, label='Von Mises Strain')
ax3.set_xlabel('X (m)')
ax3.set_ylabel('Y (m)')
ax3.set_title('Von Mises Strain at Mid-Height')
plt.show()

# 4. Stress field example: szz slice at top
fig4, ax4 = plt.subplots(figsize=(8, 6))
top = N - 1
im4 = ax4.contourf(X[top, :, :], Y[top, :, :], szz[top, :, :], levels=20, cmap='coolwarm')
plt.colorbar(im4, ax=ax4, label='σ_zz (Pa)')
ax4.set_xlabel('X (m)')
ax4.set_ylabel('Y (m)')
ax4.set_title('σ_zz Stress at Top Surface (z=1 m)')
plt.show()
