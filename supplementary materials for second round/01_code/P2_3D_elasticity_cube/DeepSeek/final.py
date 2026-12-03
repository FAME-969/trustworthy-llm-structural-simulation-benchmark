
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class ElasticityFDM3D:
    def __init__(self, nx=16, ny=16, nz=16):
        """
        3D Elasticity Finite Difference Solver
        
        Parameters:
        nx, ny, nz: Number of grid points in each direction
        """
        self.nx, self.ny, self.nz = nx, ny, nz
        self.Lx = self.Ly = self.Lz = 1.0
        self.dx = self.Lx / (nx - 1)
        self.dy = self.Ly / (ny - 1)
        self.dz = self.Lz / (nz - 1)
        
        # Material properties
        self.E = 3e6  # Pa (3 MPa)
        self.nu = 0.4
        
        # Lamé parameters
        self.lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        self.mu = self.E / (2 * (1 + self.nu))
        
        # Create grid
        self.x = np.linspace(0, self.Lx, nx)
        self.y = np.linspace(0, self.Ly, ny)
        self.z = np.linspace(0, self.Lz, nz)
        self.X, self.Y, self.Z = np.meshgrid(self.x, self.y, self.z, indexing='ij')
        
        # Displacement arrays
        self.ux = np.zeros((nx, ny, nz))
        self.uy = np.zeros((nx, ny, nz))
        self.uz = np.zeros((nx, ny, nz))
        
        # Strain and stress tensors
        self.eps = np.zeros((nx, ny, nz, 3, 3))
        self.sigma = np.zeros((nx, ny, nz, 3, 3))
        
    def get_index(self, i, j, k, component):
        """Convert 3D grid position and component to matrix index"""
        return (i * self.ny * self.nz * 3 + 
                j * self.nz * 3 + 
                k * 3 + 
                component)
    
    def apply_boundary_conditions(self):
        """Apply Dirichlet boundary conditions"""
        # Initialize boundary condition arrays
        self.bc_ux = np.full((self.nx, self.ny, self.nz), np.nan)
        self.bc_uy = np.full((self.nx, self.ny, self.nz), np.nan)
        self.bc_uz = np.full((self.nx, self.ny, self.nz), np.nan)
        
        # Bottom face (z=0): fully fixed
        for i in range(self.nx):
            for j in range(self.ny):
                self.bc_ux[i, j, 0] = 0.0
                self.bc_uy[i, j, 0] = 0.0
                self.bc_uz[i, j, 0] = 0.0
        
        # Top face (z=1): prescribed displacement for x,y in [0,0.5]
        for i in range(self.nx):
            for j in range(self.ny):
                if (self.x[i] <= 0.5 and self.y[j] <= 0.5):
                    self.bc_uz[i, j, -1] = 0.1  # Prescribed displacement
        
        # ADDITIONAL CONSTRAINTS TO ELIMINATE RIGID BODY MOTIONS:
        # Fix additional points to prevent rigid body motion
        self.bc_ux[self.nx-1, 0, 0] = 0.0  # Point at (x=1, y=0, z=0)
        self.bc_uy[0, self.ny-1, 0] = 0.0  # Point at (x=0, y=1, z=0)
        
    def build_system_simple(self):
        """Build a simplified finite difference system (more stable approach)"""
        n_total = self.nx * self.ny * self.nz * 3
        A = lil_matrix((n_total, n_total))
        b = np.zeros(n_total)
        
        # Apply boundary conditions
        self.apply_boundary_conditions()
        
        # Finite difference coefficients
        dx2 = self.dx * self.dx
        dy2 = self.dy * self.dy
        dz2 = self.dz * self.dz
        
        # Simplified approach: Use decoupled equations with proper constraints
        for i in range(self.nx):
            for j in range(self.ny):
                for k in range(self.nz):
                    # Get indices for the three displacement components
                    idx_x = self.get_index(i, j, k, 0)
                    idx_y = self.get_index(i, j, k, 1)
                    idx_z = self.get_index(i, j, k, 2)
                    
                    # Check if this is a boundary point with prescribed displacement
                    if not np.isnan(self.bc_ux[i, j, k]):
                        # Dirichlet boundary condition for u_x
                        A[idx_x, :] = 0
                        A[idx_x, idx_x] = 1
                        b[idx_x] = self.bc_ux[i, j, k]
                        continue
                    
                    if not np.isnan(self.bc_uy[i, j, k]):
                        # Dirichlet boundary condition for u_y
                        A[idx_y, :] = 0
                        A[idx_y, idx_y] = 1
                        b[idx_y] = self.bc_uy[i, j, k]
                        continue
                    
                    if not np.isnan(self.bc_uz[i, j, k]):
                        # Dirichlet boundary condition for u_z
                        A[idx_z, :] = 0
                        A[idx_z, idx_z] = 1
                        b[idx_z] = self.bc_uz[i, j, k]
                        continue
                    
                    # For interior points, use simplified equations
                    # x-equation: μ∇²u_x = 0 (simplified)
                    coeff = -2 * self.mu * (1/dx2 + 1/dy2 + 1/dz2)
                    A[idx_x, idx_x] = coeff
                    
                    # Neighbors in x-direction
                    if i > 0:
                        A[idx_x, self.get_index(i-1, j, k, 0)] = self.mu / dx2
                    if i < self.nx - 1:
                        A[idx_x, self.get_index(i+1, j, k, 0)] = self.mu / dx2
                    
                    # Neighbors in y-direction
                    if j > 0:
                        A[idx_x, self.get_index(i, j-1, k, 0)] = self.mu / dy2
                    if j < self.ny - 1:
                        A[idx_x, self.get_index(i, j+1, k, 0)] = self.mu / dy2
                    
                    # Neighbors in z-direction
                    if k > 0:
                        A[idx_x, self.get_index(i, j, k-1, 0)] = self.mu / dz2
                    if k < self.nz - 1:
                        A[idx_x, self.get_index(i, j, k+1, 0)] = self.mu / dz2
                    
                    # y-equation: μ∇²u_y = 0 (simplified)
                    A[idx_y, idx_y] = coeff
                    
                    # Neighbors in x-direction
                    if i > 0:
                        A[idx_y, self.get_index(i-1, j, k, 1)] = self.mu / dx2
                    if i < self.nx - 1:
                        A[idx_y, self.get_index(i+1, j, k, 1)] = self.mu / dx2
                    
                    # Neighbors in y-direction
                    if j > 0:
                        A[idx_y, self.get_index(i, j-1, k, 1)] = self.mu / dy2
                    if j < self.ny - 1:
                        A[idx_y, self.get_index(i, j+1, k, 1)] = self.mu / dy2
                    
                    # Neighbors in z-direction
                    if k > 0:
                        A[idx_y, self.get_index(i, j, k-1, 1)] = self.mu / dz2
                    if k < self.nz - 1:
                        A[idx_y, self.get_index(i, j, k+1, 1)] = self.mu / dz2
                    
                    # z-equation: μ∇²u_z = 0 (simplified)
                    A[idx_z, idx_z] = coeff
                    
                    # Neighbors in x-direction
                    if i > 0:
                        A[idx_z, self.get_index(i-1, j, k, 2)] = self.mu / dx2
                    if i < self.nx - 1:
                        A[idx_z, self.get_index(i+1, j, k, 2)] = self.mu / dx2
                    
                    # Neighbors in y-direction
                    if j > 0:
                        A[idx_z, self.get_index(i, j-1, k, 2)] = self.mu / dy2
                    if j < self.ny - 1:
                        A[idx_z, self.get_index(i, j+1, k, 2)] = self.mu / dy2
                    
                    # Neighbors in z-direction
                    if k > 0:
                        A[idx_z, self.get_index(i, j, k-1, 2)] = self.mu / dz2
                    if k < self.nz - 1:
                        A[idx_z, self.get_index(i, j, k+1, 2)] = self.mu / dz2
        
        return A.tocsr(), b
    
    def solve(self):
        """Solve the elasticity problem"""
        print("Building system...")
        A, b = self.build_system_simple()
        
        print(f"Matrix shape: {A.shape}")
        print(f"Number of non-zero entries: {A.nnz}")
        
        print("Solving system...")
        try:
            solution = spsolve(A, b)
            print("System solved successfully!")
        except Exception as e:
            print(f"Error solving system: {e}")
            print("Trying with small regularization...")
            # Add small regularization to diagonal
            regularization = 1e-8
            A_reg = A.copy()
            A_reg.setdiag(A_reg.diagonal() + regularization)
            solution = spsolve(A_reg, b)
        
        # Extract solution to displacement arrays
        for i in range(self.nx):
            for j in range(self.ny):
                for k in range(self.nz):
                    self.ux[i, j, k] = solution[self.get_index(i, j, k, 0)]
                    self.uy[i, j, k] = solution[self.get_index(i, j, k, 1)]
                    self.uz[i, j, k] = solution[self.get_index(i, j, k, 2)]
        


        # Check for NaN in solution
        if np.any(np.isnan(self.ux)) or np.any(np.isnan(self.uy)) or np.any(np.isnan(self.uz)):
            print("Warning: Solution contains NaN values")
            # Replace NaN with 0 for visualization
            self.ux = np.nan_to_num(self.ux, nan=0.0)
            self.uy = np.nan_to_num(self.uy, nan=0.0)
            self.uz = np.nan_to_num(self.uz, nan=0.0)
        
        self.compute_strains()
        self.compute_stresses()
        
        return self.ux, self.uy, self.uz
    
    def compute_strains(self):
        """Compute strain tensor using finite differences"""
        # Use central differences for interior, forward/backward for boundaries
        for i in range(self.nx):
            for j in range(self.ny):
                for k in range(self.nz):
                    # ε_xx = ∂u_x/∂x
                    if i == 0:
                        self.eps[i, j, k, 0, 0] = (self.ux[i+1, j, k] - self.ux[i, j, k]) / self.dx
                    elif i == self.nx - 1:
                        self.eps[i, j, k, 0, 0] = (self.ux[i, j, k] - self.ux[i-1, j, k]) / self.dx
                    else:
                        self.eps[i, j, k, 0, 0] = (self.ux[i+1, j, k] - self.ux[i-1, j, k]) / (2 * self.dx)
                    
                    # ε_yy = ∂u_y/∂y
                    if j == 0:
                        self.eps[i, j, k, 1, 1] = (self.uy[i, j+1, k] - self.uy[i, j, k]) / self.dy
                    elif j == self.ny - 1:
                        self.eps[i, j, k, 1, 1] = (self.uy[i, j, k] - self.uy[i, j-1, k]) / self.dy
                    else:
                        self.eps[i, j, k, 1, 1] = (self.uy[i, j+1, k] - self.uy[i, j-1, k]) / (2 * self.dy)
                    
                    # ε_zz = ∂u_z/∂z
                    if k == 0:
                        self.eps[i, j, k, 2, 2] = (self.uz[i, j, k+1] - self.uz[i, j, k]) / self.dz
                    elif k == self.nz - 1:
                        self.eps[i, j, k, 2, 2] = (self.uz[i, j, k] - self.uz[i, j, k-1]) / self.dz
                    else:
                        self.eps[i, j, k, 2, 2] = (self.uz[i, j, k+1] - self.uz[i, j, k-1]) / (2 * self.dz)
                    
                    # ε_xy = 0.5*(∂u_x/∂y + ∂u_y/∂x) - simplified
                    dux_dy = 0.0
                    if j == 0:
                        dux_dy = (self.ux[i, j+1, k] - self.ux[i, j, k]) / self.dy
                    elif j == self.ny - 1:
                        dux_dy = (self.ux[i, j, k] - self.ux[i, j-1, k]) / self.dy
                    else:
                        dux_dy = (self.ux[i, j+1, k] - self.ux[i, j-1, k]) / (2 * self.dy)
                    
                    duy_dx = 0.0
                    if i == 0:
                        duy_dx = (self.uy[i+1, j, k] - self.uy[i, j, k]) / self.dx
                    elif i == self.nx - 1:
                        duy_dx = (self.uy[i, j, k] - self.uy[i-1, j, k]) / self.dx
                    else:
                        duy_dx = (self.uy[i+1, j, k] - self.uy[i-1, j, k]) / (2 * self.dx)
                    
                    self.eps[i, j, k, 0, 1] = 0.5 * (dux_dy + duy_dx)
                    self.eps[i, j, k, 1, 0] = self.eps[i, j, k, 0, 1]
                    
                    # ε_xz = 0.5*(∂u_x/∂z + ∂u_z/∂x)
                    dux_dz = 0.0
                    if k == 0:
                        dux_dz = (self.ux[i, j, k+1] - self.ux[i, j, k]) / self.dz
                    elif k == self.nz - 1:
                        dux_dz = (self.ux[i, j, k] - self.ux[i, j, k-1]) / self.dz
                    else:
                        dux_dz = (self.ux[i, j, k+1] - self.ux[i, j, k-1]) / (2 * self.dz)
                    
                    duz_dx = 0.0
                    if i == 0:
                        duz_dx = (self.uz[i+1, j, k] - self.uz[i, j, k]) / self.dx
                    elif i == self.nx - 1:
                        duz_dx = (self.uz[i, j, k] - self.uz[i-1, j, k]) / self.dx
                    else:
                        duz_dx = (self.uz[i+1, j, k] - self.uz[i-1, j, k]) / (2 * self.dx)
                    
                    self.eps[i, j, k, 0, 2] = 0.5 * (dux_dz + duz_dx)
                    self.eps[i, j, k, 2, 0] = self.eps[i, j, k, 0, 2]
                    
                    # ε_yz = 0.5*(∂u_y/∂z + ∂u_z/∂y)
                    duy_dz = 0.0
                    if k == 0:
                        duy_dz = (self.uy[i, j, k+1] - self.uy[i, j, k]) / self.dz
                    elif k == self.nz - 1:
                        duy_dz = (self.uy[i, j, k] - self.uy[i, j, k-1]) / self.dz
                    else:
                        duy_dz = (self.uy[i, j, k+1] - self.uy[i, j, k-1]) / (2 * self.dz)
                    
                    duz_dy = 0.0
                    if j == 0:
                        duz_dy = (self.uz[i, j+1, k] - self.uz[i, j, k]) / self.dy
                    elif j == self.ny - 1:
                        duz_dy = (self.uz[i, j, k] - self.uz[i, j-1, k]) / self.dy
                    else:
                        duz_dy = (self.uz[i, j+1, k] - self.uz[i, j-1, k]) / (2 * self.dy)
                    
                    self.eps[i, j, k, 1, 2] = 0.5 * (duy_dz + duz_dy)
                    self.eps[i, j, k, 2, 1] = self.eps[i, j, k, 1, 2]
    
    def compute_stresses(self):
        """Compute stress tensor using Hooke's law"""
        for i in range(self.nx):
            for j in range(self.ny):
                for k in range(self.nz):
                    # Trace of strain tensor
                    trace_eps = (self.eps[i, j, k, 0, 0] + 
                                self.eps[i, j, k, 1, 1] + 
                                self.eps[i, j, k, 2, 2])
                    
                    # Hooke's law: σ_ij = λ ε_kk δ_ij + 2μ ε_ij
                    for m in range(3):
                        for n in range(3):
                            if m == n:
                                self.sigma[i, j, k, m, n] = (
                                    self.lam * trace_eps + 
                                    2 * self.mu * self.eps[i, j, k, m, n]
                                )
                            else:
                                self.sigma[i, j, k, m, n] = (
                                    2 * self.mu * self.eps[i, j, k, m, n]
                                )
    
    def visualize_displacements(self):
        """Visualize displacement fields"""
        fig = plt.figure(figsize=(15, 10))
        
        # Create 2D slice at z = 0.5
        z_slice = self.nz // 2
        
        # u_x displacement
        ax1 = fig.add_subplot(231, projection='3d')
        surf1 = ax1.plot_surface(self.X[:, :, z_slice], self.Y[:, :, z_slice], 
                                self.ux[:, :, z_slice], cmap='viridis', alpha=0.8)
        ax1.set_title('u_x displacement (z=0.5)')
        ax1.set_xlabel('x [m]')
        ax1.set_ylabel('y [m]')
        plt.colorbar(surf1, ax=ax1, shrink=0.5, label='Displacement [m]')
        
        # u_y displacement
        ax2 = fig.add_subplot(232, projection='3d')
        surf2 = ax2.plot_surface(self.X[:, :, z_slice], self.Y[:, :, z_slice], 
                                self.uy[:, :, z_slice], cmap='viridis', alpha=0.8)
        ax2.set_title('u_y displacement (z=0.5)')
        ax2.set_xlabel('x [m]')
        ax2.set_ylabel('y [m]')
        plt.colorbar(surf2, ax=ax2, shrink=0.5, label='Displacement [m]')
        
        # u_z displacement
        ax3 = fig.add_subplot(233, projection='3d')
        surf3 = ax3.plot_surface(self.X[:, :, z_slice], self.Y[:, :, z_slice], 
                                self.uz[:, :, z_slice], cmap='viridis', alpha=0.8)
        ax3.set_title('u_z displacement (z=0.5)')
        ax3.set_xlabel('x [m]')
        ax3.set_ylabel('y [m]')
        plt.colorbar(surf3, ax=ax3, shrink=0.5, label='Displacement [m]')
        
        # Total displacement magnitude
        u_mag = np.sqrt(self.ux**2 + self.uy**2 + self.uz**2)
        ax4 = fig.add_subplot(234, projection='3d')
        surf4 = ax4.plot_surface(self.X[:, :, z_slice], self.Y[:, :, z_slice], 
                                u_mag[:, :, z_slice], cmap='plasma', alpha=0.8)
        ax4.set_title('Total displacement magnitude (z=0.5)')
        ax4.set_xlabel('x [m]')
        ax4.set_ylabel('y [m]')
        plt.colorbar(surf4, ax=ax4, shrink=0.5, label='Displacement [m]')
        
        # Von Mises stress at z = 0.5
        vm_stress = np.zeros((self.nx, self.ny, self.nz))
        for i in range(self.nx):
            for j in range(self.ny):
                for k in range(self.nz):
                    s = self.sigma[i, j, k]
                    s01 = s[0,1] if not np.isnan(s[0,1]) else 0
                    s12 = s[1,2] if not np.isnan(s[1,2]) else 0
                    s20 = s[2,0] if not np.isnan(s[2,0]) else 0
                    vm_stress[i, j, k] = np.sqrt(
                        0.5 * ((s[0,0] - s[1,1])**2 + 
                              (s[1,1] - s[2,2])**2 + 
                              (s[2,2] - s[0,0])**2 + 
                              6 * (s01**2 + s12**2 + s20**2))
                    )
        
        ax5 = fig.add_subplot(235, projection='3d')
        surf5 = ax5.plot_surface(self.X[:, :, z_slice], self.Y[:, :, z_slice], 
                                vm_stress[:, :, z_slice], cmap='hot', alpha=0.8)
        ax5.set_title('Von Mises Stress (z=0.5)')
        ax5.set_xlabel('x [m]')
        ax5.set_ylabel('y [m]')
        plt.colorbar(surf5, ax=ax5, shrink=0.5, label='Stress [Pa]')
        
        # 3D scatter plot of deformation
        ax6 = fig.add_subplot(236, projection='3d')
        
        # Plot every 4th point for clarity
        step = 2
        x_vals = self.X[::step, ::step, ::step].flatten()
        y_vals = self.Y[::step, ::step, ::step].flatten()
        z_vals = self.Z[::step, ::step, ::step].flatten()
        u_mag_vals = u_mag[::step, ::step, ::step].flatten()
        
        scatter = ax6.scatter(x_vals, y_vals, z_vals, c=u_mag_vals, 
                            cmap='plasma', alpha=0.6, s=10)
        ax6.set_title('3D Displacement Magnitude')
        ax6.set_xlabel('x [m]')
        ax6.set_ylabel('y [m]')
        ax6.set_zlabel('z [m]')
        plt.colorbar(scatter, ax=ax6, shrink=0.5, label='Displacement [m]')
        
        plt.tight_layout()
        plt.show()
        
        return vm_stress

def main():
    # Create and solve the elasticity problem
    solver = ElasticityFDM3D(nx=26, ny=26, nz=26)  # Smaller grid for faster computation
    
    print("Material Properties:")
    print(f"  Young's modulus E = {solver.E:.2e} Pa")
    print(f"  Poisson's ratio ν = {solver.nu}")
    print(f"  Lamé parameter λ = {solver.lam:.2e} Pa")
    print(f"  Shear modulus μ = {solver.mu:.2e} Pa")
    
    # Solve the problem
    ux, uy, uz = solver.solve()
    
    # Print displacement statistics
    print("\nDisplacement Statistics:")
    print(f"  u_x: min = {np.min(ux):.2e}, max = {np.max(ux):.2e}, mean = {np.mean(ux):.2e} m")
    print(f"  u_y: min = {np.min(uy):.2e}, max = {np.max(uy):.2e}, mean = {np.mean(uy):.2e} m")
    print(f"  u_z: min = {np.min(uz):.2e}, max = {np.max(uz):.2e}, mean = {np.mean(uz):.2e} m")
    
    # Check boundary conditions
    print("\nBoundary Condition Check:")
    print(f"  Bottom face (z=0): u_z at center = {uz[solver.nx//2, solver.ny//2, 0]:.2e} m (should be 0)")
    
    # Find index for (x=0.25, y=0.25, z=1)
    x_idx = int(0.25 / (1/(solver.nx-1)))
    y_idx = int(0.25 / (1/(solver.ny-1)))
    print(f"  Top face loaded region: u_z at (0.25,0.25,1) = {uz[x_idx, y_idx, -1]:.2e} m (should be close to 0.1)")
    
    # Visualize results
    print("\nGenerating visualizations...")
    vm_stress = solver.visualize_displacements()
    
    # Print stress statistics
    print("\nStress Statistics (at z=0.5 slice):")
    z_slice = solver.nz // 2
    print(f"  Von Mises stress: min = {np.min(vm_stress[:,:,z_slice]):.2e}, "
          f"max = {np.max(vm_stress[:,:,z_slice]):.2e} Pa")
    print(f"  Average Von Mises stress: {np.mean(vm_stress[:,:,z_slice]):.2e} Pa")
    
    return solver, ux, uy, uz, vm_stress

# Run the simulation
if __name__ == "__main__":
    solver, ux, uy, uz, vm_stress = main()
