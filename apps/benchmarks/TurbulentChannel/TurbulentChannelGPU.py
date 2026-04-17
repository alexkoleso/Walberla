import sympy as sp
import numpy as np
import pystencils as ps

from dataclasses import replace
from pystencils.typing import TypedSymbol

from lbmpy.enums import SubgridScaleModel
from lbmpy import LBMConfig, LBMOptimisation, LBStencil, Method, Stencil, ForceModel
from lbmpy.creationfunctions import create_lb_collision_rule
from lbmpy.macroscopic_value_kernels import macroscopic_values_setter
from lbmpy.flow_statistics import welford_assignments
from lbmpy.relaxationrates import lattice_viscosity_from_relaxation_rate

from lbmpy.boundaries import NoSlip, FreeSlip, WallFunctionBounce
from lbmpy.boundaries.wall_function_models import MoninObukhovSimilarityTheory
from lbmpy.utils import frobenius_norm, second_order_moment_tensor

from pystencils_walberla import CodeGeneration, generate_info_header, generate_sweep
from lbmpy_walberla import generate_lbm_package, lbm_boundary_generator
from lbmpy_walberla.additional_data_handler import WFBAdditionalDataHandler


def check_axis(flow_axis, wall_axis):
    assert flow_axis != wall_axis
    assert flow_axis < 3
    assert wall_axis < 3


info_header = r"""
#ifndef TURBULENTCHANNEL_GPU_INFO_HEADER
#define TURBULENTCHANNEL_GPU_INFO_HEADER

const char * infoStencil = "{stencil}";
const char * infoWeights = "{weights}";
const char * infoVelocityRef = "{velocity_ref}";
const char * infoSGS = "{sgs}";
const bool infoCseGlobal = {cse_global};
const bool infoCsePdfs = {cse_pdfs};

#if {run_with_sgs}
#define RUN_WITH_SGS 1
#endif

#if {filtered_velocity}
#define FILTERED_VELOCITY 1
#endif

namespace walberla {{
namespace codegen {{
    static constexpr uint_t flowAxis = {flow_axis};
    static constexpr uint_t wallAxis = {wall_axis};
}}
}}

#endif
"""

omega = sp.Symbol("omega")
rho0 = sp.Symbol("rho_0")
z0 = sp.Symbol("z0")
filter_width = sp.Symbol("filter_width")
target_u_tau = sp.Symbol("target_u_tau")
sampling_shift = TypedSymbol("sampling_shift", np.int32)

compile_time_block_size = False
max_threads = 256

if compile_time_block_size:
    sweep_block_size = (128, 1, 1)
else:
    sweep_block_size = (
        TypedSymbol("cudaBlockSize0", np.int32),
        TypedSymbol("cudaBlockSize1", np.int32),
        TypedSymbol("cudaBlockSize2", np.int32),
    )

gpu_indexing_params = {'block_size': sweep_block_size}

with CodeGeneration() as ctx:
    ctx.optimize_for_localhost = False

    flow_axis = 0
    wall_axis = 1
    check_axis(flow_axis, wall_axis)
    F_flow = sp.Symbol("F_flow")
    F_rem  = sp.Symbol("F_rem")

    force_vector = [0, 0, 0]
    force_vector[flow_axis] = F_flow
    force_vector[3 - flow_axis - wall_axis] = F_rem
    config_tokens = ctx.config.split('_')
    assert len(config_tokens) >= 4

    stencil_str = config_tokens[0]
    wfb_weights_str = config_tokens[1]
    velocity_str = config_tokens[2]
    sgs_str = config_tokens[3]

    data_type = "float64" if ctx.double_accuracy else "float32"

    if stencil_str == 'd3q19':
        stencil = LBStencil(Stencil.D3Q19)
    elif stencil_str == 'd3q27':
        stencil = LBStencil(Stencil.D3Q27)
    else:
        raise ValueError("Only D3Q19 and D3Q27 are supported")

    layout = 'fzyx'

    pdfs, pdfs_tmp = ps.fields(
        f'pdfs({stencil.Q}), pdfs_tmp({stencil.Q}): {data_type}[3D]',
        layout=layout
    )

    velocity = ps.fields(f"velocity(3): {data_type}[3D]", layout=layout)
    density = ps.fields(f"density: {data_type}[3D]", layout=layout)

    omega_field = ps.fields(f"omega_out: {data_type}[3D]", layout=layout)
    sgs_tke = ps.fields(f"sgs_tke: {data_type}[3D]", layout=layout)

    mean_velocity = ps.fields(f"mean_velocity(3): {data_type}[3D]", layout=layout)
    mean_sgs_tke = ps.fields(f"mean_sgs_tke: {data_type}[3D]", layout=layout)
    sum_of_squares_field = ps.fields(f"sum_of_squares_field(9): {data_type}[3D]", layout=layout)

    macroscopic_fields = {
        'density': density,
        'velocity': velocity
    }

    lbm_config = LBMConfig(
        stencil=stencil,
        field_name=pdfs.name,
        method=Method.CUMULANT,
        force_model=ForceModel.GUO,
        force=tuple(force_vector),
        relaxation_rate=omega,
        compressible=True,
        output={'velocity': velocity}
    )

    if stencil_str == 'd3q27':
        lbm_config.galilean_correction = True
        lbm_config.fourth_order_correction = True

    if sgs_str == 'smago':
        lbm_config.subgrid_scale_model = SubgridScaleModel.SMAGORINSKY
    elif sgs_str == 'qr':
        lbm_config.subgrid_scale_model = SubgridScaleModel.QR

    if sgs_str != 'none':
        lbm_config.omega_output_field = omega_field

    lbm_opt = LBMOptimisation(
        cse_global=True,
        cse_pdfs=False,
        symbolic_field=pdfs,
        symbolic_temporary_field=pdfs_tmp,
        field_layout=layout
    )

    collision_rule = create_lb_collision_rule(lbm_config=lbm_config, lbm_optimisation=lbm_opt)
    lb_method = collision_rule.method

    # -----------------------------
    # GPU package for main LB core
    # -----------------------------
    no_slip = lbm_boundary_generator(
        class_name='TurbulentChannelGPU_NoSlip',        flag_uid='NoSlip',
        boundary_object=NoSlip(),
        field_data_type=data_type
    )

    free_slip_top = lbm_boundary_generator(
        class_name='TurbulentChannelGPU_FreeSlip_top',
        flag_uid='FreeSlip',
        boundary_object=FreeSlip(stencil, normal_direction=(0, -1, 0)),
        field_data_type=data_type
    )

    boundaries = [no_slip, free_slip_top]

    generate_lbm_package(
        ctx,
        name="TurbulentChannelGPU",
        collision_rule=collision_rule,
        lbm_config=lbm_config,
        lbm_optimisation=lbm_opt,
        nonuniform=False,
        boundaries=boundaries,
        macroscopic_fields=macroscopic_fields,
        target=ps.Target.GPU,
        gpu_indexing_params=gpu_indexing_params,
        data_type=data_type,
        pdfs_data_type=data_type,
        max_threads=max_threads
    )

    # -----------------------------
    # GPU setter for PDF init
    # -----------------------------
    pdfs_setter = macroscopic_values_setter(
        lb_method,
        rho0,
        velocity.center_vector,
        pdfs.center_vector
    )
    generate_sweep(
        ctx,
        "TurbulentChannelGPU_Setter",
        pdfs_setter,
        target=ps.Target.GPU,
        gpu_indexing_params=gpu_indexing_params,
        ghost_layers_to_include=1,
        max_threads=max_threads
    )

    # -----------------------------
    # Welford kernels on GPU
    # -----------------------------
    welford_update = welford_assignments(
        field=velocity,
        mean_field=mean_velocity,
        sum_of_squares_field=sum_of_squares_field
    )
    generate_sweep(
        ctx,
        "TurbulentChannelGPU_Welford",
        welford_update,
        target=ps.Target.GPU,
        gpu_indexing_params=gpu_indexing_params,
        max_threads=max_threads
    )

    tke_welford_update = welford_assignments(field=sgs_tke, mean_field=mean_sgs_tke)
    generate_sweep(
        ctx,
        "TurbulentChannelGPU_Welford_TKE_SGS",
        tke_welford_update,
        target=ps.Target.GPU,
        gpu_indexing_params=gpu_indexing_params,
        max_threads=max_threads
    )

    @ps.kernel
    def tke_sgs_writer():
        f_neq = sp.Matrix(pdfs.center_vector) - lb_method.get_equilibrium_terms()
        rho = lb_method.conserved_quantity_computation.density_symbol
        strain_rate = frobenius_norm(
            -3 * omega_field.center / (2 * rho) * second_order_moment_tensor(f_neq, lb_method.stencil)
        )
        eddy_viscosity = (
            lattice_viscosity_from_relaxation_rate(omega_field.center)
            - lattice_viscosity_from_relaxation_rate(omega)
        )
        sgs_tke.center @= (eddy_viscosity * strain_rate**2) ** (sp.Rational(2, 3))

    tke_sgs_ac = ps.AssignmentCollection(
        [lb_method.conserved_quantity_computation.equilibrium_input_equations_from_pdfs(pdfs.center_vector),
         *tke_sgs_writer]
    )
    generate_sweep(
        ctx,
        "TurbulentChannelGPU_TKE_SGS_Writer",
        tke_sgs_ac,
        target=ps.Target.GPU,
        gpu_indexing_params=gpu_indexing_params,
        max_threads=max_threads
    )

    # -----------------------------
    # Experimental WFB GPU boundary generation
    # -----------------------------
    #
    # Keep this section, but expect this to be the most fragile part.
    #
    wall_function_model = MoninObukhovSimilarityTheory(z0=z0, kappa=0.41)

    wfb_common_params = {
        'lb_method': lb_method,
        'velocity_field': velocity,
        'wall_function_model': wall_function_model,
        'use_maronga_correction': False,
        'sampling_shift': sampling_shift,
        'filter_width': filter_width,
        'data_type': data_type,
        'target_friction_velocity': target_u_tau
    }

    if wfb_weights_str == 'lattice':
        wfb_common_params['weight_method'] = WallFunctionBounce.WeightMethod.LATTICE_WEIGHT
    elif wfb_weights_str == 'geometric':
        wfb_common_params['weight_method'] = WallFunctionBounce.WeightMethod.GEOMETRIC_WEIGHT
    elif wfb_weights_str == 'none':
        pass
    else:
        raise ValueError("Invalid WFB weight method")

    if velocity_str == 'mean':
        wfb_common_params['reference_velocity'] = WallFunctionBounce.ReferenceVelocity.MEAN_VELOCITY
    elif velocity_str == 'filtered':
        wfb_common_params['reference_velocity'] = WallFunctionBounce.ReferenceVelocity.FILTERED_VELOCITY
    else:
        raise ValueError("Invalid reference velocity")

    wfb_top = WallFunctionBounce(**wfb_common_params, normal_direction=(0, -1, 0))
    wfb_bottom = WallFunctionBounce(**wfb_common_params, normal_direction=(0, 1, 0))

    additional_data_handler_top = WFBAdditionalDataHandler(stencil, wfb_top, velocity, target=ps.Target.GPU)
    additional_data_handler_bottom = WFBAdditionalDataHandler(stencil, wfb_bottom, velocity, target=ps.Target.GPU)

    # These are generated separately for now, not packaged into the main boundary collection
    from lbmpy_walberla import generate_boundary

    generate_boundary(
        ctx, "TurbulentChannelGPU_WFB_bottom", wfb_bottom, lb_method,
        target=ps.Target.GPU,
        additional_data_handler=additional_data_handler_bottom
    )
    generate_boundary(
        ctx, "TurbulentChannelGPU_WFB_top", wfb_top, lb_method,
        target=ps.Target.GPU,
        additional_data_handler=additional_data_handler_top
    )

    field_typedefs = {
        'VelocityField_T': velocity,
        'ScalarField_T': density
    }

    generate_info_header(
    ctx,
    "TurbulentChannelGPU_InfoHeader",
    field_typedefs=field_typedefs,
    additional_code=info_header.format(
        stencil=stencil_str,
        weights=wfb_weights_str,
        velocity_ref=velocity_str,
        sgs=sgs_str,
        cse_global=int(lbm_opt.cse_global),
        cse_pdfs=int(lbm_opt.cse_pdfs),
        flow_axis=flow_axis,
        wall_axis=wall_axis,
        run_with_sgs=int(sgs_str != "none"),
        filtered_velocity=int(velocity_str == "filtered"),
    )
)