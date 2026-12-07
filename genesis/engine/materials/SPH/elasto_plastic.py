import math
from typing import Annotated, Any, Literal

import quadrants as qd
from pydantic import Field

import genesis as gs
from genesis.typing import NonNegativeFloat, ValidFloat

from .elastic import Elastic


@qd.data_oriented
class DruckerPrager(Elastic):
    """
    The Drucker-Prager elasto-plastic material class for SPH.

    The material is ideal plastic (no hardening or softening) and follows the Drucker-Prager cone, with cohesion and
    friction carried by the yield function `sqrt(J2) + alpha_phi * I1 - k_c`. The cone approximates the Mohr-Coulomb
    strength of the friction angle and the cohesion, and `cone` sets the stress path where the two match and the sign of
    the error on the other paths. The return mapping scales the deviatoric stress onto the surface, and a stress state
    past the apex is projected onto it, which caps the mean stress of a cohesionless material at zero.

    Parameters
    ----------
    friction_angle : float, optional
        Internal friction angle in degrees, strictly between 0 and 90. Higher values make the material carry steeper
        slopes and spread less, and they tighten the apex condition under which the material loses all tensile
        strength. Default is 30.0.
    cohesion : float, optional
        Cohesion (Pa). Higher values give the material a tensile strength proportional to the cohesion, which lets
        it hold a slope or an unsupported face that dry sand would let go. Default is 0.0.
    dilation_angle : float, optional
        Dilation angle in degrees, from 0 to 90. A positive value makes the material expand while it yields, which
        raises the pressure of a confined material, and it commonly destabilizes a long-running flow. Zero keeps the
        volume constant during plastic flow. Default is 0.0.
    cone : str, optional
        Stress path on which the strength matches the Mohr-Coulomb strength of the friction angle and the cohesion
        ('plane_strain', 'triaxial_compression', 'triaxial_extension'). On other stress paths the strength differs from
        the Mohr-Coulomb one, so pick the path that dominates the failure: 'plane_strain' for long slopes and retaining
        walls, 'triaxial_compression' for heaps and footings, and 'triaxial_extension' for uplift. A flow that mixes
        stress paths, such as a column collapse, has no single matching cone: 'plane_strain' gives the longest runout
        and 'triaxial_compression' the shortest. 'plane_strain' is the inscribed cone: its strength is at or below the
        Mohr-Coulomb one on every stress path, and it equals the Mohr-Coulomb one in plane strain only when the dilation
        angle equals the friction angle. 'triaxial_compression' is the circumscribed cone: its strength is at or above
        the Mohr-Coulomb one on every stress path. 'triaxial_extension' is close to the Mohr-Coulomb strength in
        extension and below it in compression. At a friction angle of 30 degrees, the deviatoric strength at a given
        mean stress departs from the Mohr-Coulomb one by -31% to 0% on 'plane_strain', 0% to +44% on
        'triaxial_compression', and -29% to +3% on 'triaxial_extension'. On 'triaxial_compression', a cohesionless
        material with a friction angle above 36.87 degrees can carry tension along one axis while the two others stay
        compressive. Default is 'plane_strain'.
    """

    friction_angle: Annotated[ValidFloat, Field(gt=0.0, lt=90.0)] = 30.0
    cohesion: NonNegativeFloat = 0.0
    dilation_angle: Annotated[ValidFloat, Field(ge=0.0, lt=90.0)] = 0.0
    cone: Literal["plane_strain", "triaxial_compression", "triaxial_extension"] = "plane_strain"

    # Derived yield-surface parameters, set in model_post_init.
    alpha_phi: ValidFloat = Field(default=0.0, exclude=True)
    alpha_psi: ValidFloat = Field(default=0.0, exclude=True)
    k_c: ValidFloat = Field(default=0.0, exclude=True)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        friction_angle = math.radians(self.friction_angle)
        dilation_angle = math.radians(self.dilation_angle)
        # alpha_psi applies the cone match of alpha_phi to the dilation angle, so plastic flow along the stress path of
        # the cone has the Mohr-Coulomb dilatancy
        if self.cone == "plane_strain":
            tan_phi = math.tan(friction_angle)
            cone_denominator = math.sqrt(9.0 + 12.0 * tan_phi**2)
            self.alpha_phi = tan_phi / cone_denominator
            self.k_c = 3.0 * self.cohesion / cone_denominator
            tan_psi = math.tan(dilation_angle)
            self.alpha_psi = tan_psi / math.sqrt(9.0 + 12.0 * tan_psi**2)
        else:
            # The cone passes through the compression meridian (3 - sin) or the extension meridian (3 + sin) of the
            # Mohr-Coulomb pyramid
            meridian_sign = -1.0 if self.cone == "triaxial_compression" else 1.0
            sin_phi = math.sin(friction_angle)
            cone_denominator = math.sqrt(3.0) * (3.0 + meridian_sign * sin_phi)
            self.alpha_phi = 2.0 * sin_phi / cone_denominator
            self.k_c = 6.0 * self.cohesion * math.cos(friction_angle) / cone_denominator
            sin_psi = math.sin(dilation_angle)
            self.alpha_psi = 2.0 * sin_psi / (math.sqrt(3.0) * (3.0 + meridian_sign * sin_psi))
        # Lateral stress coefficient of the stress-diffusion gravity correction, from the Jaky relation
        self.K0 = 1.0 - math.sin(friction_angle)
        self.update_stress = self._update_stress_drucker_prager

    @qd.func
    def _update_stress_drucker_prager(
        self,
        dt: float,
        support_radius: float,
        sigma: qd.types.matrix(3, 3),
        L: qd.types.matrix(3, 3),
        stress_diffusion_sum: qd.types.matrix(3, 3),
        eps_p: float,
    ):
        eye = qd.Matrix.identity(gs.qd_float, 3)
        sigma_trial = self._elastic_trial(dt, support_radius, sigma, L, stress_diffusion_sum)

        mean_stress = sigma_trial.trace() / 3.0
        deviator = sigma_trial - mean_stress * eye
        sqrt_j2 = deviator.norm() / qd.sqrt(2.0)
        yield_function = sqrt_j2 + 3.0 * self.alpha_phi * mean_stress - self.k_c

        sigma_new = sigma_trial
        if yield_function > 0.0:
            if yield_function >= sqrt_j2:
                # Apex branch: the mean stress drops to the cone apex and the deviatoric part is dropped, which is
                # the no-tension condition of a cohesionless material
                if self.alpha_phi > 0.0:
                    sigma_new = (self.k_c / (3.0 * self.alpha_phi)) * eye
                else:
                    sigma_new = mean_stress * eye
            else:
                if sqrt_j2 > 1e-8:
                    # Plastic flow: the consistency parameter carries the dilation, and its denominator follows from
                    # the unit trace potential. A zero dilation angle reduces the projection to a radial scaling of
                    # the deviator, the mean stress staying untouched.
                    consistency = yield_function / (self.G + 9.0 * self.K * self.alpha_phi * self.alpha_psi)
                    radius = qd.max(1.0 - consistency * self.G / sqrt_j2, 0.0)
                    sigma_new = radius * deviator + (mean_stress - 3.0 * self.K * self.alpha_psi * consistency) * eye
                else:
                    sigma_new = mean_stress * eye

        # Accumulated equivalent plastic strain, from the deviatoric stress drop over the elastic shear stiffness
        plastic_stress = sigma_trial - sigma_new
        plastic_deviator = plastic_stress - plastic_stress.trace() / 3.0 * eye
        eps_p_new = eps_p + qd.sqrt(2.0 / 3.0 * (plastic_deviator * plastic_deviator).sum()) / (2.0 * self.G)
        return sigma_new, eps_p_new
