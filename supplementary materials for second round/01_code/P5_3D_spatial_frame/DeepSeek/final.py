import numpy as np
from scipy.linalg import solve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class SpatialFrame3D:
    def __init__(self):
        # Material properties
        self.E = 2.06e5  # N/mm² (Q355 steel)
        self.nu = 0.3
        self.G = self.E / (2 * (1 + self.nu))
        
        # Section properties
        self.b_col = 300  # mm
        self.h_col = 300  # mm
        self.b_beam_x = 300  # mm
        self.h_beam_x = 300  # mm
        self.b_beam_y = 300  # mm
        self.h_beam_y = 300  # mm
        
        # Calculate cross-sectional properties
        self.A_col = self.b_col * self.h_col
        self.Iy_col = (1/12) * self.b_col * self.h_col**3
        self.Iz_col = (1/12) * self.h_col * self.b_col**3
        self.J_col = self.calculate_torsional_constant(self.b_col, self.h_col)
        
        self.A_beam_x = self.b_beam_x * self.h_beam_x
        self.Iy_beam_x = (1/12) * self.b_beam_x * self.h_beam_x**3
        self.Iz_beam_x = (1/12) * self.h_beam_x * self.b_beam_x**3
        self.J_beam_x = self.calculate_torsional_constant(self.b_beam_x, self.h_beam_x)
        
        self.A_beam_y = self.b_beam_y * self.h_beam_y
        self.Iy_beam_y = (1/12) * self.b_beam_y * self.h_beam_y**3
        self.Iz_beam_y = (1/12) * self.h_beam_y * self.b_beam_y**3
        self.J_beam_y = self.calculate_torsional_constant(self.b_beam_y, self.h_beam_y)
        
        # Initialize data structures
        self.nodes = []
        self.elements = []
        self.nodal_displacements = None
        self.internal_forces = []
        
    def calculate_torsional_constant(self, b, h):
        """Calculate torsional constant for rectangular section"""
        if b == h:  # Square section
            return 0.1406 * b * h**3
        else:
            return (1/3) * b * h**3 * (1 - 0.63 * (h/b) + 0.052 * (h/b)**5)
    
    def generate_structure(self):
        """Generate nodes and elements based on problem geometry"""
        # Node coordinates
        X_pos = [0, 5000, 10000, 15000]  # mm
        Y_pos = [0, 6000, 12000]         # mm
        Z_pos = [0, 3000, 6000, 9000]    # mm
        
        # Generate nodes
        self.nodes = []
        node_dict = {}  # Dictionary for easy node lookup
        node_id = 0
        
        for i, x in enumerate(X_pos):
            for j, y in enumerate(Y_pos):
                for k, z in enumerate(Z_pos):
                    self.nodes.append([x, y, z])
                    node_dict[(i, j, k)] = node_id
                    node_id += 1
        
        self.nodes = np.array(self.nodes)
        
        # Generate elements
        self.elements = []
        element_id = 0
        
        # Columns (vertical elements)
        for i in range(4):  # X positions
            for j in range(3):  # Y positions
                for k in range(3):  # Z intervals (k=0→1, 1→2, 2→3)
                    node_A = node_dict[(i, j, k)]
                    node_B = node_dict[(i, j, k+1)]
                    L = np.linalg.norm(self.nodes[node_B] - self.nodes[node_A])
                    
                    self.elements.append({
                        'id': element_id,
                        'type': 'column',
                        'nodes': [node_A, node_B],
                        'length': L,
                        'section': 'column',
                        'i': i, 'j': j, 'k': k  # Position indices
                    })
                    element_id += 1
        
        # X-direction beams
        for i in range(3):  # X intervals
            for j in range(3):  # Y positions
                for k in range(1, 4):  # Floors (k=1,2,3)
                    node_A = node_dict[(i, j, k)]
                    node_B = node_dict[(i+1, j, k)]
                    L = np.linalg.norm(self.nodes[node_B] - self.nodes[node_A])
                    
                    self.elements.append({
                        'id': element_id,
                        'type': 'x_beam',
                        'nodes': [node_A, node_B],
                        'length': L,
                        'section': 'beam_x',
                        'i': i, 'j': j, 'k': k
                    })
                    element_id += 1
        
        # Y-direction beams
        for i in range(4):  # X positions
            for j in range(2):  # Y intervals
                for k in range(1, 4):  # Floors (k=1,2,3)
                    node_A = node_dict[(i, j, k)]
                    node_B = node_dict[(i, j+1, k)]
                    L = np.linalg.norm(self.nodes[node_B] - self.nodes[node_A])
                    
                    self.elements.append({
                        'id': element_id,
                        'type': 'y_beam',
                        'nodes': [node_A, node_B],
                        'length': L,
                        'section': 'beam_y',
                        'i': i, 'j': j, 'k': k
                    })
                    element_id += 1
    
    def get_section_properties(self, section_type):
        """Get section properties based on element type"""
        if section_type == 'column':
            return self.A_col, self.Iy_col, self.Iz_col, self.J_col
        elif section_type == 'beam_x':
            return self.A_beam_x, self.Iy_beam_x, self.Iz_beam_x, self.J_beam_x
        elif section_type == 'beam_y':
            return self.A_beam_y, self.Iy_beam_y, self.Iz_beam_y, self.J_beam_y
        else:
            raise ValueError(f"Unknown section type: {section_type}")
    
    def local_stiffness_matrix(self, L, section_type):
        """Compute local stiffness matrix for 3D beam element"""
        A, Iy, Iz, J = self.get_section_properties(section_type)
        E, G = self.E, self.G
        
        K = np.zeros((12, 12))
        
        # Axial stiffness
        EA_L = E * A / L
        K[0, 0] = EA_L
        K[0, 6] = -EA_L
        K[6, 0] = -EA_L
        K[6, 6] = EA_L
        
        # Torsional stiffness
        GJ_L = G * J / L
        K[3, 3] = GJ_L
        K[3, 9] = -GJ_L
        K[9, 3] = -GJ_L
        K[9, 9] = GJ_L
        
        # Bending about local y-axis (z-displacement and y-rotation)
        coeff_y = E * Iy / L**3
        K[2, 2] = 12 * coeff_y
        K[2, 4] = 6 * L * coeff_y
        K[2, 8] = -12 * coeff_y
        K[2, 10] = 6 * L * coeff_y
        K[4, 2] = 6 * L * coeff_y
        K[4, 4] = 4 * L**2 * coeff_y
        K[4, 8] = -6 * L * coeff_y
        K[4, 10] = 2 * L**2 * coeff_y
        K[8, 2] = -12 * coeff_y
        K[8, 4] = -6 * L * coeff_y
        K[8, 8] = 12 * coeff_y
        K[8, 10] = -6 * L * coeff_y
        K[10, 2] = 6 * L * coeff_y
        K[10, 4] = 2 * L**2 * coeff_y
        K[10, 8] = -6 * L * coeff_y
        K[10, 10] = 4 * L**2 * coeff_y
        
        # Bending about local z-axis (y-displacement and z-rotation)
        coeff_z = E * Iz / L**3
        K[1, 1] = 12 * coeff_z
        K[1, 5] = -6 * L * coeff_z
        K[1, 7] = -12 * coeff_z
        K[1, 11] = -6 * L * coeff_z
        K[5, 1] = -6 * L * coeff_z
        K[5, 5] = 4 * L**2 * coeff_z
        K[5, 7] = 6 * L * coeff_z
        K[5, 11] = 2 * L**2 * coeff_z
        K[7, 1] = -12 * coeff_z
        K[7, 5] = 6 * L * coeff_z
        K[7, 7] = 12 * coeff_z
        K[7, 11] = 6 * L * coeff_z
        K[11, 1] = -6 * L * coeff_z
        K[11, 5] = 2 * L**2 * coeff_z
        K[11, 7] = 6 * L * coeff_z
        K[11, 11] = 4 * L**2 * coeff_z
        
        return K
    
    def transformation_matrix(self, elem):
        """Compute transformation matrix from local to global coordinates"""
        node_A, node_B = elem['nodes']
        coords_A = self.nodes[node_A]
        coords_B = self.nodes[node_B]
        
        # Local x-axis (along element)
        Vx = coords_B - coords_A
        L = np.linalg.norm(Vx)
        Vx = Vx / L
        
        # Reference vector for local y-axis (typically global Y for vertical elements)
        if elem['type'] == 'column':
            Vy_ref = np.array([0, 1, 0])  # Global Y
        elif elem['type'] == 'x_beam':
            Vy_ref = np.array([0, 0, 1])  # Global Z
        elif elem['type'] == 'y_beam':
            Vy_ref = np.array([0, 0, 1])  # Global Z
        else:
            Vy_ref = np.array([0, 1, 0])
        
        # Local z-axis
        Vz = np.cross(Vx, Vy_ref)
        if np.linalg.norm(Vz) < 1e-10:  # Handle collinear case
            Vy_ref = np.array([0, 0, 1])
            Vz = np.cross(Vx, Vy_ref)
        Vz = Vz / np.linalg.norm(Vz)
        
        # Local y-axis
        Vy = np.cross(Vz, Vx)
        Vy = Vy / np.linalg.norm(Vy)
        
        # Transformation matrix for 3D vector
        R = np.column_stack([Vx, Vy, Vz])
        
        # Transformation matrix for 12 DOFs (2 nodes × 6 DOFs)
        T = np.zeros((12, 12))
        for i in range(4):  # 2 nodes × 2 (translation + rotation blocks)
            start = i * 3
            end = (i + 1) * 3
            T[start:end, start:end] = R
        
        return T
    
    def equivalent_nodal_forces(self, elem):
        """Calculate equivalent nodal forces for distributed loads"""
        F_local = np.zeros(12)
        L = elem['length']
        
        # Beam loads (negative Z-direction, p = 10 N/mm)
        if elem['type'] in ['x_beam', 'y_beam']:
            p = -10  # N/mm (negative Z)
            # Fixed-end forces in local coordinates
            F_local[2] = p * L / 2    # Fz at node A
            F_local[8] = p * L / 2    # Fz at node B
            F_local[4] = -p * L**2 / 12  # My at node A
            F_local[10] = p * L**2 / 12  # My at node B
        
        # Column loads (X-direction, w = 100 N/mm on X=0 columns)
        if elem['type'] == 'column' and elem['i'] == 0:
            w = 100  # N/mm
            # Fixed-end forces in local coordinates
            F_local[1] = w * L / 2    # Fy at node A
            F_local[7] = w * L / 2    # Fy at node B
            F_local[5] = -w * L**2 / 12  # Mz at node A
            F_local[11] = w * L**2 / 12  # Mz at node B
        
        return F_local
    
    def solve(self):
        """Solve the finite element system"""
        n_nodes = len(self.nodes)
        n_dofs = n_nodes * 6
        K_global = np.zeros((n_dofs, n_dofs))
        F_global = np.zeros(n_dofs)
        
        print("Assembling global stiffness matrix and load vector...")
        
        # Assembly
        for elem in self.elements:
            # Local stiffness matrix
            K_local = self.local_stiffness_matrix(elem['length'], elem['section'])
            
            # Transformation matrix
            T = self.transformation_matrix(elem)
            
            # Transform to global coordinates
            K_global_elem = T.T @ K_local @ T
            
            # Equivalent nodal forces
            F_local = self.equivalent_nodal_forces(elem)
            F_global_elem = T.T @ F_local
            
            # Assembly
            node_A, node_B = elem['nodes']
            dof_indices = []
            for node in [node_A, node_B]:
                dof_indices.extend(range(node * 6, (node + 1) * 6))
            
            for i, dof_i in enumerate(dof_indices):
                for j, dof_j in enumerate(dof_indices):
                    K_global[dof_i, dof_j] += K_global_elem[i, j]
                F_global[dof_i] += F_global_elem[i]
        
        print("Applying boundary conditions...")
        
        # Boundary conditions (fixed at bottom nodes)
        fixed_dofs = []
        for i, node in enumerate(self.nodes):
            if node[2] == 0:  # Z = 0 (ground level)
                fixed_dofs.extend(range(i * 6, (i + 1) * 6))
        
        free_dofs = list(set(range(n_dofs)) - set(fixed_dofs))
        free_dofs.sort()
        
        # Solve system
        print("Solving system of equations...")
        K_free = K_global[np.ix_(free_dofs, free_dofs)]
        F_free = F_global[free_dofs]
        U_free = solve(K_free, F_free, assume_a='sym')
        
        # Reconstruct full displacement vector
        U_global = np.zeros(n_dofs)
        U_global[free_dofs] = U_free
        self.nodal_displacements = U_global.reshape(-1, 6)
        
        print("Computing internal forces...")
        self.compute_internal_forces()
        
        return self.nodal_displacements
    
    def compute_internal_forces(self):
        """Compute internal forces for all elements"""
        self.internal_forces = []
        
        for elem in self.elements:
            # Get element displacements in global coordinates
            node_A, node_B = elem['nodes']
            dof_A = range(node_A * 6, (node_A + 1) * 6)
            dof_B = range(node_B * 6, (node_B + 1) * 6)
            U_global_elem = np.concatenate([self.nodal_displacements[node_A], 
                                          self.nodal_displacements[node_B]])
            
            # Transform to local coordinates
            T = self.transformation_matrix(elem)
            U_local = T @ U_global_elem
            
            # Compute local forces
            K_local = self.local_stiffness_matrix(elem['length'], elem['section'])
            F_local = K_local @ U_local
            
            # Fixed-end forces from distributed loads
            F_fixed = self.equivalent_nodal_forces(elem)
            
            # True internal forces (subtract fixed-end forces)
            F_internal = F_local - F_fixed
            
            # Store results
            internal_force_data = {
                'element_id': elem['id'],
                'type': elem['type'],
                'nodes': elem['nodes'],
                'axial_force': [F_internal[0], -F_internal[6]],  # N
                'shear_force_y': [F_internal[1], -F_internal[7]],  # V_y
                'shear_force_z': [F_internal[2], -F_internal[8]],  # V_z
                'torsional_moment': [F_internal[3], -F_internal[9]],  # M_x
                'bending_moment_y': [F_internal[4], -F_internal[10]],  # M_y
                'bending_moment_z': [F_internal[5], -F_internal[11]],  # M_z
                'length': elem['length']
            }
            
            self.internal_forces.append(internal_force_data)
    
    def plot_structure(self, deformed=True, scale=100):
        """Plot the structure (undeformed and deformed)"""
        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot undeformed structure
        for elem in self.elements:
            node_A, node_B = elem['nodes']
            xA, yA, zA = self.nodes[node_A]
            xB, yB, zB = self.nodes[node_B]
            
            # Plot element
            color = 'blue' if elem['type'] == 'column' else ('red' if elem['type'] == 'x_beam' else 'green')
            ax.plot([xA, xB], [yA, yB], [zA, zB], color=color, linewidth=2, alpha=0.7)
        
        if deformed and self.nodal_displacements is not None:
            # Plot deformed structure
            for elem in self.elements:
                node_A, node_B = elem['nodes']
                xA, yA, zA = self.nodes[node_A]
                xB, yB, zB = self.nodes[node_B]
                
                # Add displacements
                uxA, uyA, uzA = self.nodal_displacements[node_A, :3]
                uxB, uyB, uzB = self.nodal_displacements[node_B, :3]
                
                xA_def = xA + uxA * scale
                yA_def = yA + uyA * scale
                zA_def = zA + uzA * scale
                xB_def = xB + uxB * scale
                yB_def = yB + uyB * scale
                zB_def = zB + uzB * scale
                
                ax.plot([xA_def, xB_def], [yA_def, yB_def], [zA_def, zB_def], 
                       color='black', linewidth=1, linestyle='--', alpha=0.8)
        
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title('3D Spatial Frame Structure\nBlue: Columns, Red: X-beams, Green: Y-beams\nBlack dashed: Deformed shape')
        plt.tight_layout()
        plt.show()
    
    def plot_internal_forces(self, element_ids=None):
        """Plot internal force diagrams for specified elements"""
        if element_ids is None:
            # Plot first few elements of each type
            element_ids = []
            types_seen = set()
            for elem in self.elements:
                if elem['type'] not in types_seen:
                    element_ids.append(elem['id'])
                    types_seen.add(elem['type'])
                if len(element_ids) >= 6:  # Plot 2 of each type
                    break
        
        n_plots = len(element_ids)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx, elem_id in enumerate(element_ids):
            if idx >= len(axes):
                break
                
            force_data = self.internal_forces[elem_id]
            L = force_data['length']
            x = np.linspace(0, L, 100)
            
            ax = axes[idx]
            
            # Axial force (constant)
            N_A, N_B = force_data['axial_force']
            axial_force = np.full_like(x, N_A)
            ax.plot(x, axial_force, 'r-', linewidth=2, label='Axial Force (N)')
            
            # Shear force (linear interpolation)
            Vz_A, Vz_B = force_data['shear_force_z']
            shear_force = Vz_A + (Vz_B - Vz_A) * x / L
            ax.plot(x, shear_force, 'g-', linewidth=2, label='Shear Force (V_z)')
            
            # Bending moment (quadratic interpolation)
            My_A, My_B = force_data['bending_moment_y']
            # For distributed load, moment is quadratic
            bending_moment = My_A + Vz_A * x  # Simplified linear approximation
            ax.plot(x, bending_moment, 'b-', linewidth=2, label='Bending Moment (M_y)')
            
            ax.set_xlabel('Position along element (mm)')
            ax.set_ylabel('Force/Moment')
            ax.set_title(f'Element {elem_id} ({force_data["type"]})')
            ax.legend()
            ax.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def print_results(self, max_nodes=10, max_elements=5):
        """Print key results"""
        print("\n" + "="*80)
        print("FINITE ELEMENT ANALYSIS RESULTS - 3D SPATIAL FRAME")
        print("="*80)
        
        print(f"\nSTRUCTURE INFORMATION:")
        print(f"Total nodes: {len(self.nodes)}")
        print(f"Total elements: {len(self.elements)}")
        print(f"Columns: {sum(1 for e in self.elements if e['type'] == 'column')}")
        print(f"X-beams: {sum(1 for e in self.elements if e['type'] == 'x_beam')}")
        print(f"Y-beams: {sum(1 for e in self.elements if e['type'] == 'y_beam')}")
        
        print(f"\nNODAL DISPLACEMENTS (first {max_nodes} nodes):")
        print("Node\tux (mm)\t\tuy (mm)\t\tuz (mm)")
        print("-" * 50)
        for i in range(min(max_nodes, len(self.nodes))):
            ux, uy, uz = self.nodal_displacements[i, :3]
            print(f"{i}\t{ux:.6f}\t{uy:.6f}\t{uz:.6f}")
        
        print(f"\nINTERNAL FORCES (first {max_elements} elements):")
        print("Elem\tType\t\tN (N)\t\tV_z (N)\t\tM_y (N·mm)")
        print("-" * 65)
        for i in range(min(max_elements, len(self.internal_forces))):
            force_data = self.internal_forces[i]
            N_avg = np.mean(force_data['axial_force'])
            Vz_avg = np.mean(force_data['shear_force_z'])
            My_avg = np.mean(force_data['bending_moment_y'])
            print(f"{force_data['element_id']}\t{force_data['type']:10}\t{N_avg:.2f}\t{Vz_avg:.2f}\t{My_avg:.2f}")
        
        # Find maximum displacements
        max_ux = np.max(np.abs(self.nodal_displacements[:, 0]))
        max_uy = np.max(np.abs(self.nodal_displacements[:, 1]))
        max_uz = np.max(np.abs(self.nodal_displacements[:, 2]))
        
        print(f"\nMAXIMUM DISPLACEMENTS:")
        print(f"Max |ux|: {max_ux:.6f} mm")
        print(f"Max |uy|: {max_uy:.6f} mm")
        print(f"Max |uz|: {max_uz:.6f} mm")

def main():
    """Main analysis function"""
    print("3D Spatial Frame Analysis using Finite Element Method")
    print("=" * 60)
    
    # Create and analyze structure
    frame = SpatialFrame3D()
    
    print("Generating structure geometry...")
    frame.generate_structure()
    
    print("Solving finite element system...")
    displacements = frame.solve()
    
    # Display results
    frame.print_results()
    
    # Create visualizations
    print("\nGenerating visualizations...")
    frame.plot_structure(deformed=True, scale=50)
    frame.plot_internal_forces()
    
    print("\nAnalysis completed successfully!")

if __name__ == "__main__":
    main()
