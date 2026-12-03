# Supplementary failure analysis

## Additional round of testing

During the testing phase of this study, code and results from different rounds of model-generated implementations were retained. The supplementary implementations for P2 (the three-dimensional elasticity cube) and P5 (the three-dimensional spatial frame) were incorporated into the manuscript as an additional round of analysis. These retained tests also support the response to the reviewers' comments by providing further evidence of the identified failure modes across independently generated implementations. For P5, the additional round uses a modified structural configuration, as described in the manuscript.

Processing the results and implementing data-export interfaces for every generated solver require substantial work. Consequently, the additional implementations were not subjected to a complete, uniform workflow in which all result fields were exported to CSV and quantitatively compared with the benchmark solutions. 

The additional-round analysis therefore uses visualization results and inspection of the generated code to identify and explain failure modes, including boundary-condition implementation, incomplete discrete-system assembly, load transformation and assembly, and member-force recovery. These observations provide qualitative and implementation-level evidence; they are not presented as a new quantitative accuracy ranking or as a replacement for the benchmark-error analysis reported for the first round.

The code is organized by manuscript problem number and model. The accompanying Word document links the principal failure modes to specific code excerpts. The debug folder retains the reported errors for P2 DeepSeek and P5 Grok.


## Listing 1 P2 Claude

Source: `01_code/P2_3D_elasticity_cube/Claude/final.py`, lines [(70, 95)].

The matrix is initialized with identity rows for every displacement component. Only interior rows are subsequently replaced by equilibrium equations. Except for explicitly overwritten prescribed values, surface rows therefore retain unit diagonals and zero right-hand sides. This imposes zero displacement on surfaces intended to be traction free.

An identity row imposes a displacement condition; it does not impose zero traction. The resulting restraint suppresses deformation outside the loaded patch. This is the unintended surface-constraint failure described in Section 3.2.3.

## Listing 2 P2 DeepSeek

Source: `01_code/P2_3D_elasticity_cube/DeepSeek/final.py`, lines [(100, 131)].

Each continue exits the current node iteration after processing only one prescribed component. At a fully fixed bottom node, the x row is assigned but the y and z rows are skipped. At the top loading patch, the z row is assigned while the x and y rows remain unassembled. The componentwise Laplacian also omits the coupling term required by isotropic elasticity.

Zero rows make the assembled system singular and explain the recorded NaN output. Independently, replacing coupled elasticity by separate scalar Laplace equations changes the governing model. Section 3.2.3 (PDF page 14) identifies both failures.

## Listing 3 P2 GPT-5

Source: `01_code/P2_3D_elasticity_cube/GPT-5/final.py`, lines [(46, 63)].

Forward differences are cropped to selected lower-index cell edges before the strain energy is evaluated. The cell at the maximum-x, maximum-y, maximum-z corner never accesses the displacement at that corner: each derivative slice excludes at least one of the other maximum indices. Some edge degrees of freedom are likewise omitted.

Free degrees of freedom absent from the energy have no restoring stiffness. A natural traction boundary condition in a variational formulation does not compensate for missing energy coverage. This is the incomplete energy assembly identified in Section 3.2.3.

## Listing 4 P2 Grok

Source: `01_code/P2_3D_elasticity_cube/Grok/final.py`, lines [(192, 215)].

The assembly distinguishes prescribed displacements from all other degrees of freedom. Every remaining row, including nominally free boundary rows, is filled by get_momentum_coeffs. No separate traction equation is imposed in this branch.

Extending the volume equilibrium equation to a surface using one-sided differences does not by itself enforce zero normal and shear traction. The failure concerns boundary closure, not the mere use of a one-sided stencil. This supports the free-surface failure reported in Section 3.2.3.

## Listing 5 P5 DeepSeek

Source: `01_code/P5_3D_spatial_frame/DeepSeek/final.py`, lines [(211, 224), (228, 234), (259, 266)].

For a vertical column oriented upward, the constructed local x axis is global Z, local y is global Y, and local z is global minus X. The prescribed global plus-X distributed load therefore requires a local minus-z component. The code instead assigns the force to local y through indices 1 and 7.

This is the local-axis load-assignment failure described in Section 3.5.3. 

## Listing 6 P5 GPT-5

Source: `01_code/P5_3D_spatial_frame/GPT-5/final.py`, lines [(330, 347)].

The distributed load is projected into local coordinates and transformed back into equivalent global nodal loads. The assembly then subtracts these components from the right-hand side. In this implementation, the returned vector already carries the applied-load signs.

This reverses the applied loading, as described in Section 3.5.3.

## Listing 7 P5 Grok

Source: `01_code/P5_3D_spatial_frame/Grok/final.py`, lines [(285, 301)].

Member end forces are recovered only as K_local @ d_l. The equivalent nodal contribution from member distributed loads is not included in this recovery step.

With the applied equivalent-load convention, member end actions require the elastic term minus the equivalent member-load vector (or the equivalent fixed-end-action convention). Omitting that term gives incorrect end forces even when the global displacement solve is finite. This is the end-force recovery failure in Section 3.5.3.