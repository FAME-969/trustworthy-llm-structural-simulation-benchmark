
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D)
import jax
import jax.numpy as jnp

# Enable float64 for stability
jax.config.update("jax_enable_x64", True)

def lame_parameters(E, nu):
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return lam, mu

def build_grid(Nx=25, Ny=25, Nz=25):
    # Unit cube [0,1]^3
    x = np.linspace(0.0, 1.0, Nx)
    y = np.linspace(0.0, 1.0, Ny)
    z = np.linspace(0.0, 1.0, Nz)
    hx = x[1] - x[0]
    hy = y[1] - y[0]
    hz = z[1] - z[0]
    return x, y, z, hx, hy, hz

def setup_dirichlet_masks(x, y, z, uz_top=0.1):
    Nx, Ny, Nz = len(x), len(y), len(z)

    fixed = np.zeros((Nx, Ny, Nz, 3), dtype=bool)
    fixed_val = np.zeros((Nx, Ny, Nz, 3), dtype=np.float64)

    # z = 0 fully fixed
    k0 = 0
    fixed[:, :, k0, :] = True
    fixed_val[:, :, k0, :] = 0.0

    # z = 1 patch: uz = 0.1 on x in [0,0.5], y in [0,0.5]
    k1 = Nz - 1
    X, Y = np.meshgrid(x, y, indexing="ij")
    patch = (X <= 0.5 + 1e-12) & (Y <= 0.5 + 1e-12)
    fixed[:, :, k1, 2] |= patch  # only z-component fixed on the patch
    fixed_val[:, :, k1, 2] = np.where(patch, uz_top, fixed_val[:, :, k1, 2])

    return fixed, fixed_val

def energy_elastic(u, lam, mu, hx, hy, hz):
    # u: (Nx, Ny, Nz, 3), jnp array
    # Forward differences on edges
    dudx = (u[1:, :, :, :] - u[:-1, :, :, :]) / hx  # (Nx-1,Ny,Nz,3)
    dudy = (u[:, 1:, :, :] - u[:, :-1, :, :]) / hy  # (Nx,Ny-1,Nz,3)
    dudz = (u[:, :, 1:, :] - u[:, :, :-1, :]) / hz  # (Nx,Ny,Nz-1,3)

    # Strain at cell centers (voxels) with shape (Nx-1,Ny-1,Nz-1)
    # Components: ε_xx, ε_yy, ε_zz, ε_xy, ε_xz, ε_yz
    # Diagonal strains
    Exx = dudx[:, :-1, :-1, 0]     # d(u_x)/dx
    Eyy = dudy[:-1, :, :-1, 1]     # d(u_y)/dy
    Ezz = dudz[:-1, :-1, :, 2]     # d(u_z)/dz

    # Off-diagonal strains: 0.5*(du_i/dj + du_j/di)
    Exy = 0.5 * (dudy[:-1, :, :-1, 0] + dudx[:, :-1, :-1, 1])  # d(ux)/dy + d(uy)/dx
    Exz = 0.5 * (dudz[:-1, :-1, :, 0] + dudx[:, :-1, :-1, 2])  # d(ux)/dz + d(uz)/dx
    Eyz = 0.5 * (dudz[:-1, :-1, :, 1] + dudy[:-1, :, :-1, 2])  # d(uy)/dz + d(uz)/dy

    tr = Exx + Eyy + Ezz
    # epsilon:e: Exx^2 + Eyy^2 + Ezz^2 + 2*(Exy^2 + Exz^2 + Eyz^2)
    eps_sq = Exx**2 + Eyy**2 + Ezz**2 + 2.0 * (Exy**2 + Exz**2 + Eyz**2)

    vol = hx * hy * hz
    W = 0.5 * lam * (tr**2) + mu * eps_sq
    return jnp.sum(W) * vol

def assemble_free_full_maps(fixed, fixed_val):
    # Build mapping from free dofs to full vector indices
    fixed_flat = fixed.reshape(-1)
    fixed_val_flat = fixed_val.reshape(-1)

    free_flat_mask = ~fixed_flat
    free_idx = np.nonzero(free_flat_mask)[0]  # numpy idx
    free_idx_jnp = jnp.array(free_idx, dtype=jnp.int64)

    # u0 is the full vector with fixed values (and zeros elsewhere)
    u0_full_flat = jnp.array(fixed_val_flat)  # already includes prescribed values at fixed dofs
    return free_idx, free_idx_jnp, u0_full_flat

def inject_full_from_free(u_free_flat, free_idx_jnp, u0_full_flat, shape_full):
    # Create full vector with prescribed values at fixed dofs and u_free at free dofs
    full_flat = u0_full_flat.at[free_idx_jnp].set(u_free_flat)
    return full_flat.reshape(shape_full)

def cg_solve(hvp, b, tol=1e-8, maxiter=500, verbose=True):
    # Conjugate gradient for SPD systems with operator hvp: R^n -> R^n
    x = jnp.zeros_like(b)
    r = b - hvp(x)
    p = r
    rsold = jnp.dot(r, r)

    k = 0
    for k in range(maxiter):
        Ap = hvp(p)
        alpha = rsold / jnp.dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = jnp.dot(r, r)
        if verbose and (k % 10 == 0 or k == maxiter - 1):
            print(f"CG iter {k}, rel_res = {jnp.sqrt(rsnew) / jnp.sqrt(jnp.dot(b, b) + 1e-30):.3e}")
        if jnp.sqrt(rsnew) < tol * jnp.sqrt(jnp.dot(b, b) + 1e-30):
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    if verbose:
        print(f"CG finished in {k+1} iterations, final rel_res = {jnp.sqrt(rsnew) / jnp.sqrt(jnp.dot(b, b) + 1e-30):.3e}")

    return x

def compute_strain_stress(u_np, lam, mu, hx, hy, hz):
    # u_np: numpy array (Nx,Ny,Nz,3)
    Nx, Ny, Nz, _ = u_np.shape
    dudx = (u_np[1:, :, :, :] - u_np[:-1, :, :, :]) / hx  # (Nx-1,Ny,Nz,3)
    dudy = (u_np[:, 1:, :, :] - u_np[:, :-1, :, :]) / hy  # (Nx,Ny-1,Nz,3)
    dudz = (u_np[:, :, 1:, :] - u_np[:, :, :-1, :]) / hz  # (Nx,Ny,Nz-1,3)

    # Cell-centered strain components
    Exx = dudx[:, :-1, :-1, 0]
    Eyy = dudy[:-1, :, :-1, 1]
    Ezz = dudz[:-1, :-1, :, 2]
    Exy = 0.5 * (dudy[:-1, :, :-1, 0] + dudx[:, :-1, :-1, 1])
    Exz = 0.5 * (dudz[:-1, :-1, :, 0] + dudx[:, :-1, :-1, 2])
    Eyz = 0.5 * (dudz[:-1, :-1, :, 1] + dudy[:-1, :, :-1, 2])

    # Stress via Hooke's law: sigma = lam tr(ε) I + 2 mu ε
    tr = Exx + Eyy + Ezz
    Sxx = lam * tr + 2.0 * mu * Exx
    Syy = lam * tr + 2.0 * mu * Eyy
    Szz = lam * tr + 2.0 * mu * Ezz
    Sxy = 2.0 * mu * Exy
    Sxz = 2.0 * mu * Exz
    Syz = 2.0 * mu * Eyz

    # Von Mises (cell-centered)
    # deviatoric components
    p = (Sxx + Syy + Szz) / 3.0
    Sxx_d = Sxx - p
    Syy_d = Syy - p
    Szz_d = Szz - p
    vm = np.sqrt(1.5 * (Sxx_d**2 + Syy_d**2 + Szz_d**2 + 2.0 * (Sxy**2 + Sxz**2 + Syz**2)))

    return (Exx, Eyy, Ezz, Exy, Exz, Eyz), (Sxx, Syy, Szz, Sxy, Sxz, Syz), vm

def visualize_results(x, y, z, u_np, vm_cells):
    Nx, Ny, Nz = len(x), len(y), len(z)
    # Basic displacement magnitude at nodes
    u_mag = np.linalg.norm(u_np, axis=3)

    # Plot displacement magnitude slice at mid z
    kmid = Nz // 2
    plt.figure(figsize=(6, 5))
    plt.title("Displacement magnitude |u| at z mid-plane")
    plt.imshow(u_mag[:, :, kmid].T, origin="lower",
               extent=(x.min(), x.max(), y.min(), y.max()),
               aspect="equal", cmap="viridis")
    plt.xlabel("x")
    plt.ylabel("y")
    cbar = plt.colorbar()
    cbar.set_label("|u| [m]")

    # Quiver on top surface (subsampled)
    plt.figure(figsize=(6, 5))
    plt.title("Top surface displacement (quiver, subsampled)")
    ktop = Nz - 1
    step = max(1, max(Nx, Ny) // 15)
    Xi, Yi = np.meshgrid(x, y, indexing="ij")
    plt.quiver(Xi[::step, ::step], Yi[::step, ::step],
               u_np[::step, ::step, ktop, 0], u_np[::step, ::step, ktop, 1],
               angles='xy', scale_units='xy', scale=1.0, color='k')
    plt.xlabel("x")
    plt.ylabel("y")

    # uz on a mid-plane
    plt.figure(figsize=(6, 5))
    plt.title("uz at z mid-plane")
    plt.imshow(u_np[:, :, kmid, 2].T, origin="lower",
               extent=(x.min(), x.max(), y.min(), y.max()),
               aspect="equal", cmap="coolwarm")
    plt.xlabel("x")
    plt.ylabel("y")
    cbar = plt.colorbar()
    cbar.set_label("uz [m]")

    # Von Mises stress slice: cells live between nodes -> pick corresponding cell mid-plane
    # Map cell-centered VM to a slice at kcell ~ mid
    vm = vm_cells  # shape (Nx-1,Ny-1,Nz-1)
    kcell = (Nz - 1) // 2
    plt.figure(figsize=(6, 5))
    plt.title("Von Mises stress at cell mid-plane")
    # Cell centers extents slightly inside: use extents of nodes minus half-step
    extent = (x[0], x[-2], y[0], y[-2]) if len(x) > 1 else (0, 1, 0, 1)
    plt.imshow(vm[:, :, kcell].T, origin="lower",
               extent=(x.min(), x.max(), y.min(), y.max()),
               aspect="equal", cmap="magma")
    plt.xlabel("x")
    plt.ylabel("y")
    cbar = plt.colorbar()
    cbar.set_label("σ_vM [Pa]")

    # 3D quiver of a coarse subsampled grid to visualize deformation
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("3D quiver (coarse) of displacement")
    step3 = max(1, max(Nx, Ny, Nz) // 10)
    Xi, Yi, Zi = np.meshgrid(x, y, z, indexing="ij")
    ax.quiver(Xi[::step3, ::step3, ::step3],
              Yi[::step3, ::step3, ::step3],
              Zi[::step3, ::step3, ::step3],
              u_np[::step3, ::step3, ::step3, 0],
              u_np[::step3, ::step3, ::step3, 1],
              u_np[::step3, ::step3, ::step3, 2],
              length=0.1, normalize=False, color='b', linewidth=0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    plt.tight_layout()
    plt.show()

def main():
    # Material
    E = 3.0e6       # Pa
    nu = 0.4
    lam, mu = lame_parameters(E, nu)

    # Grid
    Nx, Ny, Nz = 26, 26, 26  # Adjust as desired (memory/time increase ~ N^3)
    x, y, z, hx, hy, hz = build_grid(Nx, Ny, Nz)

    # Dirichlet BCs
    fixed, fixed_val = setup_dirichlet_masks(x, y, z, uz_top=0.1)

    # Build mappings
    free_idx_np, free_idx_jnp, u0_full_flat = assemble_free_full_maps(fixed, fixed_val)
    shape_full = (Nx, Ny, Nz, 3)

    # JAX functions
    energy_fn = lambda u: energy_elastic(u, lam, mu, hx, hy, hz)
    grad_energy_fn = jax.grad(energy_fn)

    # Base configuration u0 with Dirichlet values (free dofs zero)
    u0_full = u0_full_flat.reshape(shape_full)

    # Right-hand side b = -grad(u0) on free DOFs
    g0_full = grad_energy_fn(u0_full)
    g0_flat = g0_full.reshape(-1)
    b = -g0_flat[free_idx_np]  # numpy view; convert to jnp
    b = jnp.array(b)

    # Hessian-vector product on free DOFs via JVP
    @jax.jit
    def hvp_free(v_free):
        # Build full tangent vector with zeros at fixed DOFs, v at free DOFs
        v_full_flat = jnp.zeros_like(u0_full_flat)
        v_full_flat = v_full_flat.at[free_idx_jnp].set(v_free)
        v_full = v_full_flat.reshape(shape_full)
        # JVP of grad at base point u0 in direction v -> K v
        hv_full = jax.jvp(grad_energy_fn, (u0_full,), (v_full,))[1]
        hv_flat = hv_full.reshape(-1)
        return hv_flat[free_idx_jnp]

    # Solve K_ff u_free = b
    print("Solving linear system with CG...")
    u_free = cg_solve(hvp_free, b, tol=1e-8, maxiter=500, verbose=True)

    # Assemble full displacement field
    u_full_flat = inject_full_from_free(u_free, free_idx_jnp, u0_full_flat, shape_full).reshape(-1)
    u_full = np.array(u_full_flat.reshape(shape_full))  # convert to numpy

    # Post-process: strains, stresses, von Mises (cell-centered)
    (Exx, Eyy, Ezz, Exy, Exz, Eyz), (Sxx, Syy, Szz, Sxy, Sxz, Syz), vm = compute_strain_stress(
        u_full, lam, mu, hx, hy, hz
    )



    # Simple reporting
    print(f"Displacement stats: |u| min={np.linalg.norm(u_full, axis=3).min():.6e} m, "
          f"max={np.linalg.norm(u_full, axis=3).max():.6e} m")
    print(f"uz on loaded patch (mean) = {u_full[:, :, -1, 2][(x[:,None]<=0.5) & (y[None,:]<=0.5)].mean():.6e} m")

    # Visualizations
    visualize_results(x, y, z, u_full, vm)

if __name__ == "__main__":
    main()
